"""P3 现有预测流程封装的测试：真实编排逻辑 + 假 nnU-Net 子进程后端（不依赖 GPU/权重）。

覆盖：确定性组合规则、COARSE/FINE 两阶段调用、canonical36 落盘/几何回读、
CaseModel/pipeline 对齐、进度、空牙复核提示、异常/取消/保护已有输出。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from oral_segmentation import nifti, pipeline
from oral_segmentation.case_model import LABEL_SCHEME
from oral_segmentation.inference import (
    InferenceConfig,
    InferenceError,
    InferenceOutputExists,
    InferenceUnavailable,
    Unified36Predictor,
    _read_label_volume,
    compose_unified36,
)
from oral_segmentation.synthetic import make_synthetic_case

SHAPE = (12, 20, 24)
AFFINE = nifti.affine_from_geometry(
    (0.3, 0.35, 0.4), (1.25, -2.5, 3.75), (1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0)
)


def sample_predictions():
    """小体数据上的标签分离/清理/覆盖/弃用边界；阈值用 3 体素。"""
    coarse = np.zeros(SHAPE, dtype=np.uint8)
    coarse[0:2, 0:2, 0:4] = 1          # coarse merged teeth: discarded, not covered by fine
    coarse[2:5, 2:5, 2:5] = 2          # maxilla; partly overridden by fine tooth11
    coarse[6:9, 6:9, 6:9] = 3          # mandible; partly overridden by fine tooth12 (overlap 2x2x2=8)
    coarse[9:10, 10:12, 10:13] = 4     # left canal
    coarse[10:11, 14:16, 14:16] = 5    # right canal
    fine = np.zeros(SHAPE, dtype=np.uint8)
    fine[2:4, 2:4, 2:5] = 1            # tooth11: 12 vox, overrides maxilla overlap
    fine[7:10, 7:10, 7:10] = 2         # tooth12: 27 vox, overrides mandible overlap
    fine[5:7, 5:7, 5:7] = 3            # tooth13 main component 8 vox ...
    fine[0, 19, 0] = 3                 # ... plus detached island 1 vox -> removed
    fine[0:3, 4:6, 4:6] = 32           # tooth48: 12 vox
    fine[11, 19, 23] = 7               # tiny-only label -> cleared entirely
    return coarse, fine


def expected_unified():
    coarse, fine = sample_predictions()
    unified = np.zeros(SHAPE, dtype=np.uint8)
    for source, target in ((2, 33), (3, 34), (4, 35), (5, 36)):
        unified[coarse == source] = target
    # cleaned fine teeth; values are canonical FDI codes already; last write wins on conflict
    teeth = np.zeros(SHAPE, dtype=np.uint8)
    teeth[2:4, 2:4, 2:5] = 1
    teeth[7:10, 7:10, 7:10] = 2
    teeth[5:7, 5:7, 5:7] = 3
    teeth[0:3, 4:6, 4:6] = 32
    unified[teeth != 0] = teeth[teeth != 0]
    return unified


def write_input_image(case_tmp, name="case001_0000.nii.gz", shape=SHAPE, dtype=np.int16):
    image = np.zeros(shape, dtype=dtype)
    image[1:4, 3:8, 4:12] = 42
    path = case_tmp / name
    nifti.write_volume(str(path), image, affine=AFFINE, dtype=dtype)
    return path


def make_fake_config(case_tmp, **overrides):
    root = case_tmp / "fake_nnunet"
    results = root / "results"
    for path in (root / "raw", root / "pre", results):
        path.mkdir(parents=True, exist_ok=True)
    cfg = InferenceConfig(
        nnunet_python=sys.executable,
        nnunet_results=str(results),
        nnunet_raw=str(root / "raw"),
        nnunet_preprocessed=str(root / "pre"),
        device="cpu", min_component_voxels=3,
        maxilla_min_voxels=1, canal_left_min_voxels=1,  # tiny synthetic arrays: keep non-tooth rules testable separately
        **overrides,
    )
    # Only these weight files need to exist for config validation; fake backend never loads them.
    (results / "Dataset113_ToothFairy2_coarse" / f"{cfg.coarse_trainer}__{cfg.coarse_plans}__{cfg.coarse_config}" / "fold_0").mkdir(parents=True)
    (results / "Dataset113_ToothFairy2_coarse" / f"{cfg.coarse_trainer}__{cfg.coarse_plans}__{cfg.coarse_config}" / "fold_0" / cfg.coarse_checkpoint).write_bytes(b"fake-coarse")
    fine_dir = results / "Dataset115_ToothFairy2TeethOnly" / f"{cfg.fine_trainer}__{cfg.fine_plans}__{cfg.fine_config}" / "fold_0"
    fine_dir.mkdir(parents=True)
    (fine_dir / cfg.fine_checkpoint).write_bytes(b"fake-fine")
    return cfg


def install_fake_backend(monkeypatch, predictor, coarse, fine, *, fine_affine=None, fail_stage=None, calls=None):
    """替代真实 nnU-Net 子进程：仍经过 ASCII 暂存、写 NIfTI、读回与组合全路径。"""
    coarse = np.asarray(coarse, dtype=np.uint8)
    fine = np.asarray(fine, dtype=np.uint8)
    calls = calls if calls is not None else []

    def fake_run(self, stage, input_dir, output_dir, log_path, progress):
        calls.append(stage)
        assert str(input_dir).isascii(), "nnU-Net 暂存输入必须在 ASCII 路径"
        assert str(output_dir).isascii(), "nnU-Net 暂存输出必须在 ASCII 路径"
        assert (self.config.ext_trainer_dir() / "nnUNetTrainer_ClassBalancedTooth.py").is_file()
        staged = list(input_dir.glob("*_0000.nii.gz"))
        assert len(staged) == 1
        stem = staged[0].name[: -len("_0000.nii.gz")]
        if fail_stage == stage:
            log_path.write_text("simulated backend failure\n", encoding="utf-8")
            raise InferenceError(f"{stage} 模型推理失败（模拟）")
        output_dir.mkdir(parents=True, exist_ok=True)
        if stage == "coarse":
            nifti.write_volume(str(output_dir / f"{stem}.nii.gz"), coarse, affine=AFFINE, dtype=np.uint8)
        else:
            nifti.write_volume(
                str(output_dir / f"{stem}.nii.gz"), fine,
                affine=AFFINE if fine_affine is None else fine_affine, dtype=np.uint8,
            )

    monkeypatch.setattr(predictor, "_run_nnunet", types.MethodType(fake_run, predictor))
    return calls


# --------------------------------------------------------------------------
# 纯确定性组合规则
# --------------------------------------------------------------------------


def test_route_preserves_public_baseline_fields():
    case = make_synthetic_case(case_id="case001", shape=(40, 80, 80), with_metrics=True)
    assert case.meta["label_scheme"] == LABEL_SCHEME == "canonical36"
    assert not hasattr(case, "prediction")  # 预测元信息只在 meta/paths，不膨胀 CaseModel 公共字段


def test_compose_rules_labels_cleanup_override_and_discard():
    coarse, fine = sample_predictions()
    unified, stats = compose_unified36(
        coarse, fine, min_component_voxels=3, maxilla_min_voxels=1, canal_left_min_voxels=1
    )
    assert unified.dtype == np.uint8
    assert np.array_equal(unified, expected_unified())
    assert set(int(v) for v in np.unique(unified)) == {0, 1, 2, 3, 32, 33, 34, 35, 36}
    # tiny-only label cleared; detached island of label3 removed; largest kept
    assert stats["fine_cleaning"] == {"components_removed": 2, "voxels_removed": 2, "labels_cleared": 1}
    assert stats["raw_fine_predicted_labels"] == [1, 2, 3, 7, 32]
    assert stats["cleaned_fine_predicted_labels"] == [1, 2, 3, 32]
    # coarse label1 completely discarded; stray uncovered region stays background
    assert stats["coarse_merged_teeth_discarded_voxels"] == 16
    assert stats["coarse_merged_teeth_covered_by_cleaned_fine_voxels"] == 0
    assert stats["coarse_merged_teeth_uncovered_mapped_to_background_voxels"] == 16
    assert np.count_nonzero(unified[0:2, 0:2, 0:4]) == 0
    # fine wins on conflict; residual coarse non-teeth remain mapped
    # maxilla: tooth11 overlaps12 + tooth48 corner1 =13; mandible: tooth12 overlaps8 + tooth13 corner1 =9
    assert stats["fine_overrides_coarse_non_tooth_voxels"] == 22
    assert stats["fine_overrides_coarse_non_tooth_by_canonical_label"] == {"33": 13, "34": 9, "35": 0, "36": 0}
    # residual coarse maxilla/mandible remains where fine did not overlap
    assert np.count_nonzero(unified == 33) == 14 and np.count_nonzero(unified == 34) == 18
    assert np.array_equal(unified == 2, fine == 2)
    assert stats["output_present_labels"] == [1, 2, 3, 32, 33, 34, 35, 36]
    # input arrays are not modified
    assert np.count_nonzero(coarse == 1) == 16 and np.count_nonzero(fine == 3) == 9


@pytest.mark.parametrize("bad_coarse,bad_fine", [
    (np.full((2, 2, 2), 6, np.uint8), np.zeros((2, 2, 2), np.uint8)),
    (np.zeros((2, 2, 2), np.uint8), np.full((2, 2, 2), 33, np.uint8)),
    (np.zeros((2, 2, 2), np.float32), np.zeros((2, 2, 2), np.uint8)),
    (np.zeros((2, 2, 2), np.uint8), np.zeros((2, 2, 3), np.uint8)),
])
def test_compose_rejects_wrong_namespace_dtype_or_shape(bad_coarse, bad_fine):
    with pytest.raises(InferenceError):
        compose_unified36(bad_coarse, bad_fine)


# --------------------------------------------------------------------------
# 配置与运行前检查
# --------------------------------------------------------------------------


def test_config_from_env_requires_runtime_when_no_local_config(case_tmp):
    with pytest.raises(InferenceUnavailable, match="nnunet_python"):
        InferenceConfig.from_env(environ={}, project_root=case_tmp)


def test_vendored_fine_trainer_is_present_and_runtime_checks_configurable_external_dir(case_tmp):
    """fine checkpoint的类名来自项目自定义trainer，不是PyPI nnU-Net内置类。"""
    from oral_segmentation.inference import DEFAULT_EXT_TRAINERS_DIR

    trainer = DEFAULT_EXT_TRAINERS_DIR / "nnUNetTrainer_ClassBalancedTooth.py"
    assert trainer.is_file()
    text = trainer.read_text(encoding="utf-8")
    assert "class nnUNetTrainer_ClassBalancedToothExtended" in text
    assert DEFAULT_EXT_TRAINERS_DIR.name == "trainers"
    cfg = make_fake_config(case_tmp)
    cfg.validate_runtime()  # default resolves to bundled trainers and passes
    bad = InferenceConfig(**{**cfg.__dict__, "nnunet_ext_trainer": str(case_tmp / "missing_trainer_dir")})
    with pytest.raises(InferenceUnavailable, match="找不到 nnU-Net 自定义 trainer 目录"):
        bad.validate_runtime()
    empty_trainers = case_tmp / "empty_trainers"
    empty_trainers.mkdir()
    cfg_bad_contents = InferenceConfig(**{**cfg.__dict__, "nnunet_ext_trainer": str(empty_trainers)})
    with pytest.raises(InferenceUnavailable, match="未找到 fine 模型所需的类定义"):
        cfg_bad_contents.validate_runtime()


def test_config_from_env_reads_json_and_env_override(case_tmp):
    local = case_tmp / "logs"
    local.mkdir()
    (local / "inference.local.json").write_text(json.dumps({
        "nnunet_python": "D:/fake/python.exe",
        "nnunet_results": "D:/fake/results",
        "device": "cpu",
        "low_vram": True,
    }), encoding="utf-8")
    config = InferenceConfig.from_env(environ={"ORAL_SEG_DEVICE": "cuda"}, project_root=case_tmp)
    assert config.nnunet_python == "D:/fake/python.exe"
    assert config.nnunet_results == "D:/fake/results"
    assert config.device == "cuda" and config.low_vram is True
    assert config.min_component_voxels == 500  # evaluated rule kept
    assert config.maxilla_min_voxels == 10000 and config.canal_left_min_voxels == 1000
    assert config.coarse_checkpoint == "checkpoint_best.pth"
    assert config.fine_checkpoint == "checkpoint_final.pth"


def test_validate_runtime_reports_missing_weights_or_python(case_tmp):
    cfg = make_fake_config(case_tmp)
    Unified36Predictor(cfg).config.validate_runtime()
    fine_ckpt = Path(cfg.nnunet_results) / "Dataset115_ToothFairy2TeethOnly"
    weights = next(fine_ckpt.rglob(cfg.fine_checkpoint))
    weights.unlink()
    with pytest.raises(InferenceUnavailable, match="权重文件不存在"):
        cfg.validate_runtime()
    cfg2 = make_fake_config(case_tmp / "second")
    cfg2_python_missing = InferenceConfig(**{**cfg2.__dict__, "nnunet_python": str(case_tmp / "nope.exe")})
    with pytest.raises(InferenceUnavailable, match="找不到 nnU-Net"):
        cfg2_python_missing.validate_runtime()


# --------------------------------------------------------------------------
# 两阶段编排（假后端，真实落盘/读回/组合/报告）
# --------------------------------------------------------------------------


def test_predictor_orchestrates_both_models_composes_and_reports(case_tmp, monkeypatch):
    cfg = make_fake_config(case_tmp)
    predictor = Unified36Predictor(cfg)
    coarse, fine = sample_predictions()
    calls = install_fake_backend(monkeypatch, predictor, coarse, fine)
    image_path = write_input_image(case_tmp)
    output_dir = case_tmp / "predictions" / "case001"
    progress_events = []

    def progress(percent, message):
        progress_events.append((percent, message))

    result = predictor.predict(str(image_path), str(output_dir), progress=progress)
    assert calls == ["coarse", "fine"]
    assert result.case_id == "case001" and result.output_dir == str(output_dir)
    assert all(os.path.isfile(p) for p in (
        result.image_path, result.seg_path, result.coarse_raw_path,
        result.fine_raw_path, result.report_path,
    ))
    assert os.path.basename(result.image_path) == "case001_0000.nii.gz"
    assert os.path.basename(result.seg_path) == "case001_seg.nii.gz"
    assert hashlib.sha256(open(result.image_path, "rb").read()).hexdigest() == hashlib.sha256(open(image_path, "rb").read()).hexdigest()
    # output is canonical36 uint8 with input geometry preserved exactly
    info = nifti.read_nifti(result.seg_path)
    assert info["spacing"] == pytest.approx((0.3, 0.35, 0.4), abs=1e-5)
    assert np.allclose(info["origin"], (1.25, -2.5, 3.75), atol=1e-5)
    label_volume, label_affine = _read_label_volume(result.seg_path)
    assert label_volume.dtype == np.uint8 and label_volume.shape == SHAPE
    assert np.array_equal(label_volume, expected_unified())
    assert np.allclose(label_affine, AFFINE, rtol=1e-4, atol=1e-4)
    # raw predictions were persisted separately for traceability
    raw_coarse, _ = _read_label_volume(result.coarse_raw_path)
    raw_fine, _ = _read_label_volume(result.fine_raw_path)
    assert np.array_equal(raw_coarse, coarse) and np.array_equal(raw_fine, fine)
    report = json.loads(open(result.report_path, encoding="utf-8").read())
    assert report["schema"] == "oral-unified36-prediction-v1"
    assert report["status"] == "completed" and report["case_id"] == "case001"
    assert report["quality"]["flags"] == []
    assert report["composition"]["coarse_merged_teeth_discarded_voxels"] == 16
    assert report["output"]["present_labels"] == [1, 2, 3, 32, 33, 34, 35, 36]
    assert report["output"]["sha256"] == hashlib.sha256(open(result.seg_path, "rb").read()).hexdigest()
    assert report["input"]["shape_zyx"] == list(SHAPE)
    assert report["models"]["composition"]["min_component_voxels"] == 3
    assert report["models"]["composition"]["maxilla_min_voxels"] == 1
    assert report["models"]["composition"]["canal_left_min_voxels"] == 1
    assert report["models"]["composition"]["non_tooth_cleaning"]["33"]["rule"] == "largest_component_if_at_least_min_voxels"
    assert len(report["models"]["composition"]["rule_fingerprint"]) == 16
    assert report["composition"]["non_tooth_cleaning"]["34"]["rule"] == "keep_largest_component"
    assert "non_tooth_fragment_voxels_removed" in report["composition"]
    assert "coarse" in report["timings_seconds"] and "fine" in report["timings_seconds"]
    # progress monotonic and includes stage milestones; GUI callback may repeat heartbeats
    percents = [percent for percent, _ in progress_events]
    assert percents == sorted(percents)
    assert percents[0] <= 0 and percents[-1] == 100
    assert {3, 40, 87, 92} <= set(percents)


def test_predictor_never_overwrites_existing_output_unless_requested(case_tmp, monkeypatch):
    cfg = make_fake_config(case_tmp)
    predictor = Unified36Predictor(cfg)
    coarse, fine = sample_predictions()
    install_fake_backend(monkeypatch, predictor, coarse, fine)
    image_path = write_input_image(case_tmp)
    out = case_tmp / "existing"
    out.mkdir()
    (out / "keep.txt").write_text("precious", encoding="utf-8")
    with pytest.raises(InferenceOutputExists, match="已有内容"):
        predictor.predict(str(image_path), str(out))
    assert (out / "keep.txt").read_text(encoding="utf-8") == "precious"
    assert not (out / "case001_seg.nii.gz").exists()
    # explicit overwrite is allowed and does not delete unrelated files
    result = predictor.predict(str(image_path), str(out), overwrite=True)
    assert os.path.isfile(result.seg_path)
    assert (out / "keep.txt").read_text(encoding="utf-8") == "precious"


@pytest.mark.parametrize("kwargs,match", [
    ({"case_id": "非ASCII"}, "case_id 必须"),
    ({"case_id": "-bad"}, "case_id 必须"),
])
def test_predictor_rejects_non_ascii_or_bad_case_id(case_tmp, monkeypatch, kwargs, match):
    cfg = make_fake_config(case_tmp)
    predictor = Unified36Predictor(cfg)
    install_fake_backend(monkeypatch, predictor, *sample_predictions())
    image = write_input_image(case_tmp)
    with pytest.raises(InferenceError, match=match):
        predictor.predict(str(image), str(case_tmp / "out"), **kwargs)
    assert not (case_tmp / "out").exists()


def test_predictor_accepts_chinese_parent_directory_but_case_id_ascii(case_tmp, monkeypatch):
    cfg = make_fake_config(case_tmp)
    predictor = Unified36Predictor(cfg)
    install_fake_backend(monkeypatch, predictor, *sample_predictions())
    image = write_input_image(case_tmp)
    # case_tmp is under GUI_工作区 (non-ASCII): proves end-to-end Unicode-safe output through nibabel.
    result = predictor.predict(str(image), str(case_tmp / "输出目录" / "预测"))
    assert os.path.isfile(result.seg_path)
    assert "输出目录" in result.output_dir


def test_predictor_rejects_non_niigz_input_before_starting(case_tmp, monkeypatch):
    cfg = make_fake_config(case_tmp)
    predictor = Unified36Predictor(cfg)
    calls = install_fake_backend(monkeypatch, predictor, *sample_predictions())
    source = case_tmp / "case001.nii"
    nifti.write_volume(str(source), np.zeros(SHAPE, np.uint8), affine=AFFINE, dtype=np.uint8)
    with pytest.raises(InferenceError, match="仅接受.*\\.nii\\.gz"):
        predictor.predict(str(source), str(case_tmp / "out"))
    assert calls == []


def test_predictor_reports_geometry_mismatch_and_writes_failed_report(case_tmp, monkeypatch):
    cfg = make_fake_config(case_tmp)
    predictor = Unified36Predictor(cfg)
    wrong_affine = AFFINE.copy()
    wrong_affine[:3, 3] += 5.0
    coarse, fine = sample_predictions()
    install_fake_backend(monkeypatch, predictor, coarse, fine, fine_affine=wrong_affine)
    image = write_input_image(case_tmp)
    out = case_tmp / "geom_out"
    with pytest.raises(InferenceError, match="几何/affine"):
        predictor.predict(str(image), str(out))
    assert not (out / "case001_seg.nii.gz").exists()
    report = json.loads((out / "prediction_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed" and "几何" in report["error"]["message"]


def test_predictor_propagates_backend_failure_keeps_coarse_raw_and_failed_report(case_tmp, monkeypatch):
    cfg = make_fake_config(case_tmp)
    predictor = Unified36Predictor(cfg)
    install_fake_backend(monkeypatch, predictor, *sample_predictions(), fail_stage="fine")
    image = write_input_image(case_tmp)
    out = case_tmp / "fine_fail"
    with pytest.raises(InferenceError, match="fine 模型推理失败"):
        predictor.predict(str(image), str(out))
    assert (out / "raw" / "coarse" / "case001.nii.gz").is_file()
    assert not (out / "raw" / "fine" / "case001.nii.gz").exists()
    assert not (out / "case001_seg.nii.gz").exists()
    report = json.loads((out / "prediction_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed" and report["error"]["type"] == "InferenceError"


def test_progress_callback_cancellation_is_propagated_and_marks_report(case_tmp, monkeypatch):
    class WorkerCancelled(RuntimeError):
        pass

    cfg = make_fake_config(case_tmp)
    predictor = Unified36Predictor(cfg)
    calls = install_fake_backend(monkeypatch, predictor, *sample_predictions())
    image = write_input_image(case_tmp)
    out = case_tmp / "cancel_out"

    def progress(percent, _message):
        if percent >= 40:
            raise WorkerCancelled("任务已取消")

    with pytest.raises(WorkerCancelled):
        predictor.predict(str(image), str(out), progress=progress)
    assert calls == ["coarse"]  # cancelled before fine stage started
    assert not (out / "case001_seg.nii.gz").exists()
    report = json.loads((out / "prediction_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "cancelled"


def test_tiny_or_absent_teeth_sets_explicit_review_flag(case_tmp, monkeypatch):
    cfg = make_fake_config(case_tmp)
    predictor = Unified36Predictor(cfg)
    coarse, _fine = sample_predictions()
    fine = np.zeros(SHAPE, dtype=np.uint8)
    fine[11, 19, 23] = 7  # only a single-voxel spurious label -> cleared by min=3
    fine[0, 19, 0] = 1
    install_fake_backend(monkeypatch, predictor, coarse, fine)
    image = write_input_image(case_tmp)
    result = predictor.predict(str(image), str(case_tmp / "no_teeth"))
    assert result.flags == ["NO_TEETH_PREDICTED"]
    assert result.report["quality"]["flag_messages"]
    readback, _ = _read_label_volume(result.seg_path)
    assert not any(np.any(readback == label) for label in range(1, 33))
    assert {33, 35, 36} <= set(int(v) for v in np.unique(readback))


# --------------------------------------------------------------------------
# pipeline.predict_case 与现有 CaseModel/GUI 基线的衔接
# --------------------------------------------------------------------------


def test_pipeline_predict_case_returns_canonical36_casemodel_accepted_by_run(case_tmp, monkeypatch):
    cfg = make_fake_config(case_tmp)
    predictor = Unified36Predictor(cfg)
    install_fake_backend(monkeypatch, predictor, *sample_predictions())
    image = write_input_image(case_tmp)
    out = case_tmp / "predicted_case"
    events = []
    case = pipeline.predict_case(
        str(image), output_dir=str(out), predictor=predictor,
        progress=lambda p, m: events.append((p, m)),
    )
    assert case.case_id == "case001"
    assert case.meta["label_scheme"] == "canonical36"
    assert case.seg.dtype == np.uint8 and case.seg.shape == SHAPE
    assert np.array_equal(case.seg, expected_unified())
    assert case.element_values() == [1, 2, 3, 32, 33, 34, 35, 36]
    assert case.metrics and case.metrics["quality"]["label_scheme"] == "canonical36"
    assert np.allclose(case.image, nifti.read_nifti(str(image))["array"])
    assert case.image.dtype == np.float32  # CaseModel公共约定不因预测入口改变
    assert case.meta["data_origin"] == "model_prediction:existing_coarse+fine_offline"
    pred = case.meta["prediction"]
    assert pred["source"] == "existing_coarse_fine_offline" and pred["status"] == "completed"
    assert pred["flags"] == [] and pred["models"]["composition"]["min_component_voxels"] == 3
    assert case.paths["prediction_seg"] == str(out / "case001_seg.nii.gz")
    assert os.path.isfile(case.paths["prediction_report"])
    assert events[-1][0] == 100
    # Drop-in病例目录：existing run(case_dir) can reopen the standard image/seg names.
    reopened = pipeline.run(str(out))
    assert reopened.case_id == "case001" and reopened.meta["label_scheme"] == "canonical36"
    assert np.array_equal(reopened.seg, expected_unified())
    assert "prediction" not in reopened.meta  # run()只读文件，不凭空重标预测来源


def test_pipeline_predict_case_propagates_review_flags(case_tmp, monkeypatch):
    cfg = make_fake_config(case_tmp)
    predictor = Unified36Predictor(cfg)
    coarse, fine = sample_predictions()
    cleared_fine = np.zeros(SHAPE, np.uint8)
    cleared_fine[11, 19, 23] = 7
    install_fake_backend(monkeypatch, predictor, coarse, cleared_fine)
    image = write_input_image(case_tmp)
    case = pipeline.predict_case(str(image), output_dir=str(case_tmp / "flagged"), predictor=predictor)
    assert case.meta["prediction"]["flags"] == ["NO_TEETH_PREDICTED"]
    assert case.meta["prediction"]["flag_messages"]
    assert case.element_values() == [33, 34, 35, 36]
    assert not any(label <= 32 for label in case.element_values())


def test_pipeline_predict_case_auto_reserves_unique_directories(case_tmp, monkeypatch):
    cfg = make_fake_config(case_tmp)
    predictor = Unified36Predictor(cfg)
    install_fake_backend(monkeypatch, predictor, *sample_predictions())
    image = write_input_image(case_tmp)
    root = case_tmp / "prediction_root"
    case1 = pipeline.predict_case(str(image), output_root=str(root), predictor=predictor)
    case2 = pipeline.predict_case(str(image), output_root=str(root), predictor=predictor)
    dir1, dir2 = case1.paths["prediction_case_dir"], case2.paths["prediction_case_dir"]
    assert dir1 != dir2 and os.path.isdir(dir1) and os.path.isdir(dir2)
    assert os.path.basename(dir1) == "case001_prediction"
    assert os.path.basename(dir2).startswith("case001_prediction_")
    # Existing results are not overwritten by a second run
    assert os.path.isfile(os.path.join(dir1, "case001_seg.nii.gz"))
    assert os.path.isfile(os.path.join(dir2, "case001_seg.nii.gz"))


def test_compose_cleans_non_tooth_fragments_after_teeth_overlay():
    """默认后处理：上颌骨有门槛保留最大块，下颌骨/右牙槽管只留最大块，左牙槽管去小碎片；牙齿不受影响。"""
    shape = (44, 48, 56)
    coarse = np.zeros(shape, dtype=np.uint8)
    fine = np.zeros(shape, dtype=np.uint8)
    # 上颌骨：主块 22x22x22=10648 >= 10000；另有两个小游离块
    coarse[0:22, 0:22, 0:22] = 2
    coarse[32:34, 44:46, 30:32] = 2
    coarse[43, 47, 55] = 2
    # 下颌骨：主块 24x20x30=14400 体素 + 两个较大但仍是碎片的游离块（100、40）
    coarse[0:24, 24:44, 0:30] = 3
    coarse[30:32, 30:35, 30:40] = 3
    coarse[38, 0:40, 40:41] = 3
    # 左牙槽管：两个 ≥1000 的大块（各1200）+ 一个小碎片（810 < 1000），均与骨区域不相交
    coarse[25:37, 0:10, 34:44] = 4
    coarse[25:37, 0:10, 46:56] = 4
    coarse[13:22, 0:10, 36:45] = 4
    assert int(np.count_nonzero(coarse == 4)) == 1200 + 1200 + 810
    # 右牙槽管：主块 5x5x5=125 + 两个散点
    coarse[25:30, 13:18, 46:51] = 5
    coarse[35, 47, 54] = 5
    coarse[36, 46, 0] = 5
    # 牙齿覆盖下颌骨一部分（45 体素）：不应被骨清理影响；孤立牙碎片仍按原规则清理
    fine[2:5, 28:31, 5:10] = 11
    fine[42, 47, 54] = 11  # detached single voxel -> removed
    assert int(np.count_nonzero(fine == 11)) == 46

    unified, stats = compose_unified36(coarse, fine, min_component_voxels=10)
    clean = stats["non_tooth_cleaning"]
    assert clean["33"] == {
        "rule": "keep_largest_component_if_at_least_min_voxels", "min_voxels": 10000,
        "input_components": 3, "kept_components": 1, "removed_components": 2,
        "removed_voxels": 8 + 1, "cleared": False,
    }
    assert np.count_nonzero(unified == 33) == 22 ** 3
    # 下颌骨：保留最大块，但细牙覆盖的 45 体素仍归牙 11；其余游离块被删除
    assert clean["34"]["rule"] == "keep_largest_component" and clean["34"]["min_voxels"] is None
    assert clean["34"]["input_components"] == 3 and clean["34"]["kept_components"] == 1
    assert clean["34"]["removed_components"] == 2 and clean["34"]["removed_voxels"] == 100 + 40
    assert np.count_nonzero(unified == 34) == 24 * 20 * 30 - 45
    assert np.array_equal(unified[2:5, 28:31, 5:10], np.full((3, 3, 5), 11, np.uint8))
    assert np.count_nonzero(unified == 11) == 45  # detached island removed; tooth voxels otherwise untouched
    assert unified[42, 47, 54] == 0
    # 左牙槽管：保留两个大块，去掉 810 体素小碎片
    assert clean["35"] == {
        "rule": "remove_components_smaller_than_min_voxels", "min_voxels": 1000,
        "input_components": 3, "kept_components": 2, "removed_components": 1,
        "removed_voxels": 810, "cleared": False,
    }
    assert np.count_nonzero(unified == 35) == 2400
    # 右牙槽管：只留最大块（碎片治理，不代表精度提升）
    assert clean["36"]["rule"] == "keep_largest_component"
    assert clean["36"]["input_components"] == 3 and clean["36"]["kept_components"] == 1
    assert clean["36"]["removed_voxels"] == 2
    assert np.count_nonzero(unified == 36) == 125
    assert np.array_equal(unified[25:30, 13:18, 46:51], np.full((5, 5, 5), 36, np.uint8))
    assert unified[35, 47, 54] == 0 and unified[36, 46, 0] == 0
    assert stats["non_tooth_fragment_voxels_removed"] == (8 + 1) + (100 + 40) + 810 + 2
    # 原始预测数组未被修改
    assert np.count_nonzero(coarse == 2) == 22 ** 3 + 9
    assert np.count_nonzero(coarse == 3) == 14400 + 100 + 40


def test_compose_clears_maxilla_below_gate_and_handles_empty_non_tooth():
    shape = (20, 20, 22)
    coarse = np.zeros(shape, dtype=np.uint8)
    coarse[0:10, 0:10, 0:10] = 2  # 1000 voxels ...
    coarse[9, 9, 9] = 0  # ... minus one = 999 < 10000 -> cleared entirely
    coarse[15:16, 15:16, 15:19] = 4  # 4 < 1000 -> canal left cleared
    fine = np.zeros(shape, dtype=np.uint8)
    unified, stats = compose_unified36(coarse, fine)
    assert np.count_nonzero(unified == 33) == 0 and stats["non_tooth_cleaning"]["33"]["cleared"] is True
    assert stats["non_tooth_cleaning"]["33"]["removed_voxels"] == 999
    assert np.count_nonzero(unified == 35) == 0 and stats["non_tooth_cleaning"]["35"]["cleared"] is True
    assert stats["non_tooth_cleaning"]["34"] == {
        "rule": "keep_largest_component", "min_voxels": None, "input_components": 0,
        "kept_components": 0, "removed_components": 0, "removed_voxels": 0, "cleared": False,
    }
    assert stats["output_present_labels"] == []
    # gate is >= : exact threshold keeps the component
    unified2, stats2 = compose_unified36(coarse, fine, maxilla_min_voxels=999)
    assert np.count_nonzero(unified2 == 33) == 999 and not stats2["non_tooth_cleaning"]["33"]["cleared"]
    for bad in ({"maxilla_min_voxels": 0}, {"canal_left_min_voxels": 0}, {"maxilla_min_voxels": True}, {"canal_left_min_voxels": 2.5}):
        with pytest.raises(InferenceError):
            compose_unified36(coarse, fine, **bad)


def test_clean_fine_teeth_matches_reference_on_irregular_shapes():
    """包围盒快速路径与原始全量连通域实现逐体素/统计一致。"""
    from oral_segmentation.inference import TOOTH_LABELS, _clean_fine_teeth

    rng = np.random.default_rng(20261218)
    fine = rng.integers(0, 24, size=(24, 26, 28), dtype=np.uint8)
    fine[rng.random(fine.shape) < 0.86] = 0
    for label in (1, 2, 7, 32):
        fine[3:15, 4:16, 5:17][rng.random((12, 12, 12)) < 0.35] = label  # fragmented noisy blobs
    for connectivity in (1, 2, 3):
        got, got_stats = _clean_fine_teeth(fine, 5, connectivity)
        # 原始实现：全量 mark 每个标签，再只保留最大连通域（无包围盒捷径）
        from scipy import ndimage

        structure = ndimage.generate_binary_structure(3, connectivity)
        ref = fine.copy()
        stats = {"components_removed": 0, "voxels_removed": 0, "labels_cleared": 0}
        for label in TOOTH_LABELS:
            mask = fine == label
            if not mask.any():
                continue
            labelled, count = ndimage.label(mask, structure=structure)
            sizes = np.bincount(labelled.ravel(), minlength=count + 1)
            sizes[0] = 0
            largest = int(sizes.argmax())
            keep = np.zeros(count + 1, dtype=bool)
            if sizes[largest] >= 5:
                keep[largest] = True
            else:
                stats["labels_cleared"] += 1
            remove = ~keep
            remove[0] = False
            removed_ids = np.flatnonzero(remove)
            if len(removed_ids) == 0:
                continue
            ref[remove[labelled]] = 0
            stats["components_removed"] += int(len(removed_ids))
            stats["voxels_removed"] += int(sizes[removed_ids].sum())
        assert np.array_equal(got, ref)
        assert got_stats == stats
    assert int(fine.max()) >= 1  # synthetic input non-trivial


def test_compose_default_threshold_matches_evaluated_rule():
    # A component of 499 voxels is cleared; 500 voxels is retained (6-connected, one largest).
    coarse = np.zeros((10, 10, 52), np.uint8)
    # build 499-voxel block: 499 prime -> 1 x 1 x 499 cannot fit; use 499 = 499 only; build shapes exactly via slab + remainder
    fine = np.zeros((10, 10, 52), np.uint8)
    # 500 voxels: 5 x 10 x 10
    fine[0:5, 0:10, 0:10] = 1
    # 499 voxels: 5x10x10 minus one corner in disjoint coordinate range
    fine[0:5, 0:10, 20:30] = 2
    fine[4, 9, 29] = 0
    assert int(np.count_nonzero(fine == 2)) == 499
    unified, stats = compose_unified36(coarse, fine)  # default 500
    assert np.count_nonzero(unified == 1) == 500
    assert np.count_nonzero(unified == 2) == 0
    assert stats["fine_cleaning"]["labels_cleared"] == 1
    assert stats["cleaned_fine_predicted_labels"] == [1]
