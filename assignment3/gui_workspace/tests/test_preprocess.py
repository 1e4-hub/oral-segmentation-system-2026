"""P2 预处理流水线的测试：覆盖率判定、重采样、归一化、可复现、配方解析。

配方断言直接对齐 coarse 权重包 ``plans.json`` 的实测值（写在测试里当"合同"，
若有人改动默认配方，这里会失败，强制走一次有意识的复核）。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from oral_segmentation import nifti, preprocess
from oral_segmentation.case_model import MANDIBLE, TOOTH_LABELS, CaseModel, is_identity_direction
from oral_segmentation.synthetic import make_synthetic_case

SMALL = (48, 96, 96)
AIR = -1000.0
#: v2 规范 36 类：牙齿是逐颗独立标签，这里取第一颗牙（label 1 = FDI 11）
TOOTH = TOOTH_LABELS[0]


def make_hu_case(shape=SMALL, spacing=(0.3, 0.3, 0.3)):
    """HU 量级病例：空气背景 + 中央骨块/牙块（带噪声，std 不为 0）。"""
    image = np.full(shape, AIR, dtype=np.float32)
    seg = np.zeros(shape, dtype=np.uint8)
    nz, ny, nx = shape
    seg[nz // 4 : nz // 2, ny // 4 : ny // 2, nx // 4 : nx // 2] = MANDIBLE
    seg[nz // 2 : nz // 2 + nz // 8, ny // 4 : ny // 2, nx // 4 : nx // 2] = TOOTH
    image[seg == MANDIBLE] = 1200.0
    image[seg == TOOTH] = 2400.0
    image = image + np.random.default_rng(7).normal(0.0, 20.0, size=shape).astype(np.float32)
    return CaseModel(
        case_id="case001",
        image=image,
        spacing=spacing,
        origin=(0.0, 0.0, 0.0),
        direction=tuple(float(v) for v in np.eye(3).ravel()),
        seg=seg,
        meta={"intensity": {"min": float(image.min()), "max": float(image.max())}},
        paths={},
    )


# --------------------------------------------------------------------------
# 配方（与 coarse 权重包 plans.json 一致）
# --------------------------------------------------------------------------


def test_default_recipe_matches_release_plans():
    """默认配方必须等于 coarse 权重包 plans.json 的实测值。"""
    config = preprocess.PreprocessConfig()
    assert tuple(round(v, 6) for v in config.target_spacing) == (0.3, 0.3, 0.3)
    assert config.normalization == "ZScoreNormalization"
    assert config.use_mask_for_norm is False
    assert (config.data_order, config.seg_order, config.order_z) == (3, 1, 0)
    assert config.transpose_forward == (0, 1, 2)
    assert config.hu_reference == (-1000.0, 3071.0)


def test_config_from_plans_reads_recipe(case_tmp):
    plans = {
        "plans_name": "nnUNetPlans",
        "transpose_forward": [0, 1, 2],
        "transpose_backward": [0, 1, 2],
        "foreground_intensity_properties_per_channel": {
            "0": {"min": -1000.0, "max": 3071.0, "mean": 1168.14, "std": 648.91,
                  "percentile_00_5": -39.0, "percentile_99_5": 3071.0}
        },
        "configurations": {
            "3d_fullres": {
                "spacing": [0.3, 0.3, 0.3],
                "normalization_schemes": ["ZScoreNormalization"],
                "use_mask_for_norm": [False],
                "resampling_fn_data_kwargs": {"is_seg": False, "order": 3, "order_z": 0,
                                              "force_separate_z": None},
                "resampling_fn_seg_kwargs": {"is_seg": True, "order": 1, "order_z": 0,
                                             "force_separate_z": None},
            }
        },
    }
    path = case_tmp / "plans.json"
    path.write_text(json.dumps(plans), encoding="utf-8")

    config = preprocess.PreprocessConfig.from_plans(str(path))
    assert tuple(round(v, 6) for v in config.target_spacing) == (0.3, 0.3, 0.3)
    assert config.normalization == "ZScoreNormalization"
    assert config.use_mask_for_norm is False
    assert (config.data_order, config.seg_order) == (3, 1)
    assert config.hu_reference == (-1000.0, 3071.0)

    with pytest.raises(KeyError):
        preprocess.PreprocessConfig.from_plans(str(path), configuration="2d")


def test_shipped_config_file_matches_defaults():
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "preprocess.json"
    )
    assert os.path.isfile(config_path), config_path
    loaded = preprocess.PreprocessConfig.from_json(config_path)
    assert loaded.as_dict() == preprocess.PreprocessConfig().as_dict()


def test_config_json_round_trip_and_fingerprint(case_tmp):
    config = preprocess.PreprocessConfig(coverage_min=0.9)
    path = case_tmp / "cfg.json"
    config.to_json(str(path))
    assert preprocess.PreprocessConfig.from_json(str(path)).as_dict() == config.as_dict()
    assert config.fingerprint() == preprocess.PreprocessConfig(coverage_min=0.9).fingerprint()
    assert config.fingerprint() != preprocess.PreprocessConfig().fingerprint()


def test_config_rejects_unknown_fields(case_tmp):
    path = case_tmp / "bad.json"
    path.write_text(json.dumps({"target_spacing": [0.3, 0.3, 0.3], "typo_field": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="未知字段"):
        preprocess.PreprocessConfig.from_json(str(path))


# --------------------------------------------------------------------------
# 重采样
# --------------------------------------------------------------------------


def test_compute_new_shape_follows_nnunet_rule():
    assert preprocess.compute_new_shape((10, 20, 30), (0.6, 0.6, 0.6), (0.3, 0.3, 0.3)) == (20, 40, 60)
    # round(0.5/0.3*5) = round(8.33) = 8
    assert preprocess.compute_new_shape((5, 5, 5), (0.5, 0.5, 0.5), (0.3, 0.3, 0.3)) == (8, 8, 8)
    assert preprocess.compute_new_shape((7, 7, 7), (0.3, 0.3, 0.3), (0.3, 0.3, 0.3)) == (7, 7, 7)


def test_resample_is_noop_when_shape_unchanged():
    data = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    out, notes = preprocess.resample_array(data, data.shape, order=3)
    assert np.array_equal(out, data)
    assert "skipped" in notes


def test_resample_doubles_shape_and_preserves_labels():
    case = make_hu_case(spacing=(0.6, 0.6, 0.6))
    target = (0.3, 0.3, 0.3)
    new_shape = preprocess.compute_new_shape(case.shape, case.spacing, target)
    assert new_shape == tuple(2 * v for v in case.shape)

    image, notes = preprocess.resample_array(
        case.image, new_shape, order=3, current_spacing=case.spacing, new_spacing=target
    )
    seg, seg_notes = preprocess.resample_array(
        case.seg, new_shape, order=1, is_seg=True, current_spacing=case.spacing, new_spacing=target
    )
    assert image.shape == new_shape and seg.shape == new_shape
    assert seg.dtype == case.seg.dtype
    # 标签不能被"发明"出来，原有标签也不能消失
    assert set(np.unique(seg)) <= set(np.unique(case.seg))
    assert {MANDIBLE, TOOTH} <= set(int(v) for v in np.unique(seg))
    assert "per-label" in seg_notes["method"]
    assert notes["separate_z"] is False


def test_resample_anisotropic_input_is_flagged():
    case = make_hu_case(spacing=(1.5, 0.3, 0.3))
    new_shape = preprocess.compute_new_shape(case.shape, case.spacing, (0.3, 0.3, 0.3))
    _, notes = preprocess.resample_array(
        case.image, new_shape, order=3, current_spacing=case.spacing, new_spacing=(0.3, 0.3, 0.3)
    )
    assert notes["separate_z"] is True
    assert "warning" in notes


# --------------------------------------------------------------------------
# 归一化
# --------------------------------------------------------------------------


def test_normalize_matches_nnunet_zscore_formula():
    data = make_hu_case().image
    out, stats = preprocess.normalize_array(data, preprocess.PreprocessConfig(), mask=None)
    reference = (data - data.mean()) / max(float(data.std()), 1e-8)
    assert np.allclose(out, reference, atol=1e-4)
    assert stats["scheme"] == "ZScoreNormalization"
    assert stats["mean"] == pytest.approx(float(data.mean()), rel=1e-6)
    assert stats["std"] == pytest.approx(float(data.std()), rel=1e-6)
    assert stats["scope"] == "array"


def test_normalize_ct_scheme_clips_then_zscore():
    config = preprocess.PreprocessConfig(normalization="CTNormalization", hu_reference=(-1000.0, 1000.0))
    data = make_hu_case().image
    out, stats = preprocess.normalize_array(data, config, mask=None)
    clipped = np.clip(data, -1000.0, 1000.0)
    reference = (clipped - clipped.mean()) / max(float(clipped.std()), 1e-8)
    assert np.allclose(out, reference, atol=1e-4)
    assert stats["clip"] == (-1000.0, 1000.0)


def test_normalize_no_normalization_scheme():
    config = preprocess.PreprocessConfig(normalization="NoNormalization")
    data = make_hu_case().image
    out, stats = preprocess.normalize_array(data, config, mask=None)
    assert np.array_equal(out, data)
    assert stats["mean"] is None


def test_looks_already_normalized_detects_zscore():
    raw = make_hu_case().image
    assert preprocess.looks_already_normalized(raw) is False
    zscored, _ = preprocess.normalize_array(raw, preprocess.PreprocessConfig(), mask=None)
    assert preprocess.looks_already_normalized(zscored) is True


def test_nonzero_mask_fills_holes():
    data = np.zeros((6, 6, 6), dtype=np.float32)
    data[1:5, 1:5, 1:5] = -1000.0  # 非零外壳
    filled = preprocess.nonzero_mask(data, fill_holes=True)
    hollow = preprocess.nonzero_mask(data, fill_holes=False)
    assert hollow[3, 3, 3] == np.True_  # 外壳内部本来就是非零（值 -1000）
    data[2:4, 2:4, 2:4] = 0.0  # 中间挖空
    filled = preprocess.nonzero_mask(data, fill_holes=True)
    hollow = preprocess.nonzero_mask(data, fill_holes=False)
    assert hollow[3, 3, 3] == np.False_
    assert filled[3, 3, 3] == np.True_


# --------------------------------------------------------------------------
# 覆盖率判定（FU2.1）
# --------------------------------------------------------------------------


def test_coverage_sufficient_for_centered_anatomy():
    case = make_hu_case()
    coverage = preprocess.assess_coverage(case)
    assert coverage["verdict"] == "充分"
    assert coverage["stats"]["coverage"] == pytest.approx(1.0)
    assert coverage["reasons"] == []
    assert coverage["stats"]["anatomy_rule"] == "hu"


def test_coverage_flags_truncation_and_hints_missing_region():
    case = make_hu_case()
    case.image[:1, :, :] = 1500.0  # 解剖结构贴住扫描野下界 → 截断
    coverage = preprocess.assess_coverage(case)
    assert coverage["verdict"] == "不充分"
    codes = {item["code"] for item in coverage["reasons"]}
    assert "TRUNCATION_Z_MIN" in codes
    assert coverage["stats"]["coverage"] < 1.0
    assert any("下颌骨下缘" in item for item in coverage["missing_regions"])
    assert "IF-2" in coverage["retry_policy"]


def test_coverage_flags_empty_scan():
    case = make_hu_case()
    case.image[:, :, :] = AIR
    coverage = preprocess.assess_coverage(case)
    assert coverage["verdict"] == "不充分"
    assert coverage["reasons"][0]["code"] == "SCAN_EMPTY"


def test_coverage_uses_percentile_rule_for_non_hu_data():
    case = make_hu_case()
    case.image = np.clip((case.image - case.image.mean()) / case.image.std(), -3, 3).astype(np.float32)
    coverage = preprocess.assess_coverage(case)
    assert coverage["stats"]["anatomy_rule"] == "percentile_p95"


def test_coverage_thresholds_are_configurable():
    case = make_hu_case()
    strict = preprocess.PreprocessConfig(face_contact_max=0.0)
    coverage = preprocess.assess_coverage(case, strict)
    assert coverage["thresholds"]["face_contact_max"] == 0.0


# --------------------------------------------------------------------------
# 主流程与可复现
# --------------------------------------------------------------------------


def test_preprocess_case_resamples_normalizes_and_writes(case_tmp):
    case = make_hu_case(spacing=(0.6, 0.6, 0.6))
    out_dir = case_tmp / "pre"
    new_case, report = preprocess.preprocess_case(case, write_dir=str(out_dir))

    assert tuple(round(v, 6) for v in new_case.spacing) == (0.3, 0.3, 0.3)
    assert new_case.shape == tuple(2 * v for v in case.shape)
    assert new_case.has_seg
    assert report["pipeline_order"] == list(preprocess.PIPELINE_ORDER)
    assert report["coverage"]["verdict"] == "充分"

    written = {os.path.basename(entry["path"]) for entry in report["written"]}
    assert {"case001_0000.nii.gz", "case001_0000_norm.nii.gz",
            "case001_0000_cropped_norm.nii.gz", "case001_seg.nii.gz"} <= written
    assert os.path.isfile(report["report_path"])

    # 交给 nnU-Net 的必须是原始强度：不能被归一化过（防止双重归一化）
    raw = nifti.read_nifti(str(out_dir / "case001_0000.nii.gz"))
    assert abs(float(raw["array"].mean())) > 100.0
    assert preprocess.looks_already_normalized(raw["array"]) is False

    # 训练口径（裁剪+归一化）的产物：整体均值≈0；标准差在重采样后会略有收缩（样条插值平滑）
    cropped = nifti.read_nifti(str(out_dir / "case001_0000_cropped_norm.nii.gz"))
    assert abs(float(cropped["array"].mean())) < 1e-2
    assert 0.8 <= float(cropped["array"].std()) <= 1.2
    # 归一化公式本身在未重采样时是精确的（另有专项测试），这里只验证"确实是归一化过的数据"
    assert preprocess.looks_already_normalized(cropped["array"]) is True

    with open(report["report_path"], encoding="utf-8") as handle:
        saved = json.load(handle)
    assert saved["recipe_fingerprint"] == report["recipe_fingerprint"]
    assert saved["coverage"]["verdict"] == "充分"
    assert "recipe_config_json" in saved


def test_preprocess_normalized_statistics_come_from_cropped_region():
    case = make_hu_case()
    config = preprocess.PreprocessConfig(normalize_scope="cropped")
    new_case, report = preprocess.preprocess_case(case, config=config, display="normalized")

    mask = preprocess.nonzero_mask(case.image, fill_holes=True)
    bbox = preprocess.crop_bbox(mask)
    cropped = np.asarray(case.image, dtype=np.float32)[
        bbox[0] : bbox[1], bbox[2] : bbox[3], bbox[4] : bbox[5]
    ]
    mean, std = float(cropped.mean()), float(cropped.std())
    assert report["normalization"]["mean"] == pytest.approx(mean, rel=1e-6)
    assert report["normalization"]["std"] == pytest.approx(std, rel=1e-6)
    assert report["normalization"]["scope"] == "array"
    assert "裁剪" in report["normalization"]["applied_to"]


def test_preprocess_is_reproducible(case_tmp):
    case = make_hu_case(spacing=(0.6, 0.6, 0.6))
    first_case, first_report = preprocess.preprocess_case(case, write_dir=str(case_tmp / "a"))
    second_case, second_report = preprocess.preprocess_case(case, write_dir=str(case_tmp / "b"))

    assert preprocess.reproducibility_hash(first_case) == preprocess.reproducibility_hash(second_case)
    assert first_report["recipe_fingerprint"] == second_report["recipe_fingerprint"]
    assert np.array_equal(first_case.image, second_case.image)
    assert np.array_equal(first_case.seg, second_case.seg)

    a = nifti.read_nifti(str(case_tmp / "a" / "case001_0000.nii.gz"))
    b = nifti.read_nifti(str(case_tmp / "b" / "case001_0000.nii.gz"))
    assert np.array_equal(a["array"], b["array"])


def test_preprocess_normalized_hash_differs_from_raw_hash(case_tmp):
    case = make_hu_case()
    raw_case, _ = preprocess.preprocess_case(case, display="raw")
    norm_case, _ = preprocess.preprocess_case(case, display="normalized")
    assert preprocess.reproducibility_hash(raw_case) != preprocess.reproducibility_hash(norm_case)


def test_preprocess_warns_when_input_looks_normalized():
    case = make_hu_case()
    zscored, _ = preprocess.normalize_array(case.image, preprocess.PreprocessConfig(), mask=None)
    case.image = np.asarray(zscored, dtype=np.float32)
    _, report = preprocess.preprocess_case(case)
    assert any("已经归一化" in item for item in report["warnings"])


def test_preprocess_keeps_geometry_center(case_tmp):
    """重采样后物理体积中心应保持（≤ 半个体素）。"""
    case = make_hu_case(spacing=(0.6, 0.6, 0.6))
    new_case, _ = preprocess.preprocess_case(case)
    old_affine = nifti.case_affine(case)
    new_affine = nifti.case_affine(new_case)
    # 仿射矩阵的线性部分已含体素间距；shape 为 ZYX，需反转为 XYZ 索引再取半程
    old_center = _xyz_center(old_affine, case.shape)
    new_center = _xyz_center(new_affine, new_case.shape)
    assert np.allclose(old_center, new_center, atol=0.4)
    assert np.allclose(np.linalg.norm(old_affine[:3, :3], axis=0), [0.6, 0.6, 0.6])
    assert np.allclose(np.linalg.norm(new_affine[:3, :3], axis=0), [0.3, 0.3, 0.3])


def test_preprocess_portfolio_on_synthetic_phantom(case_tmp):
    """整条链路跑通：合成病例（已是 0.3 mm）→ 预处理基本是恒等，且覆盖率判定为充分。"""
    case = make_synthetic_case(case_id="case001", shape=SMALL, with_metrics=False)
    new_case, report = preprocess.preprocess_case(case, write_dir=str(case_tmp / "pre"))
    assert report["resampled"]["spacing_already_target"] is True
    assert new_case.shape == case.shape
    assert report["coverage"]["verdict"] == "充分"
    # 已经是 0.3 mm → 重采样为恒等操作，标签（含背景 0）应原样保留
    assert set(int(v) for v in np.unique(new_case.seg)) == set(range(37))
    assert np.array_equal(new_case.seg, case.seg)


def test_coverage_lines_are_two_column_pairs():
    coverage = preprocess.assess_coverage(make_hu_case())
    rows = preprocess.format_coverage_lines(coverage)
    assert rows and all(len(row) == 2 for row in rows)
    assert rows[0][0] == "数据充分性判定"


def _xyz_center(affine, shape_zyx):
    linear = np.asarray(affine, dtype=float)[:3, :3]
    shape_xyz = np.asarray(shape_zyx[::-1], dtype=float)
    return np.asarray(affine, dtype=float)[:3, 3] + linear @ (shape_xyz / 2.0)


def test_preprocess_anisotropic_writes_unit_direction_and_true_target_spacing(case_tmp):
    """0.6 mm → 0.3 mm：方向必须是单位旋转，仿射列范数与写出的头信息都等于目标间距。"""
    case = make_hu_case(spacing=(0.6, 0.6, 0.6))
    case.origin = (10.0, 20.0, 30.0)
    out_dir = case_tmp / "aniso_geometry"
    new_case, report = preprocess.preprocess_case(case, write_dir=str(out_dir))

    assert new_case.shape == tuple(2 * v for v in case.shape)
    assert new_case.spacing == pytest.approx((0.3, 0.3, 0.3), abs=1e-7)
    assert np.allclose(np.asarray(new_case.direction).reshape(3, 3), np.eye(3), atol=1e-6)
    assert is_identity_direction(new_case.direction)
    assert not any("direction 不是单位阵" in item for item in report["warnings"])

    new_affine = nifti.case_affine(new_case)
    assert np.allclose(new_affine[:3, :3], np.diag([0.3, 0.3, 0.3]), atol=1e-6)
    assert np.allclose(new_affine[:3, 3], new_case.origin, atol=1e-6)
    old_center = _xyz_center(nifti.case_affine(case), case.shape)
    assert np.allclose(_xyz_center(new_affine, new_case.shape), old_center, atol=0.4)

    written = {os.path.basename(entry["path"]): entry["path"] for entry in report["written"]}
    for name in ("case001_0000.nii.gz", "case001_0000_norm.nii.gz",
                 "case001_0000_cropped_norm.nii.gz", "case001_seg.nii.gz"):
        info = nifti.read_nifti(str(out_dir / name))
        assert info["array"].shape == new_case.shape, name
        assert info["spacing"] == pytest.approx((0.3, 0.3, 0.3), abs=1e-4), name
        assert np.allclose(info["affine"], new_affine, atol=1e-4), name
        assert os.path.abspath(written[name]) == os.path.abspath(str(out_dir / name))
    assert np.allclose(report["geometry"]["affine"], new_affine, atol=1e-7)
    assert report["geometry"]["direction"] == list(new_case.direction)


def test_preprocess_preserves_rotation_while_removing_old_voxel_scale(case_tmp):
    """非单位旋转（含负方向分量）应原样保留，不能被旧间距缩放成非正交矩阵。"""
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    case = make_hu_case(shape=(8, 16, 32), spacing=(0.6, 0.4, 0.2))
    case.origin = (5.0, -3.0, 2.0)
    case.direction = tuple(float(v) for v in rotation.ravel())
    out_dir = case_tmp / "rotated"
    new_case, report = preprocess.preprocess_case(case, write_dir=str(out_dir))

    assert new_case.spacing == pytest.approx((0.3, 0.3, 0.3), abs=1e-7)
    assert np.allclose(np.asarray(new_case.direction).reshape(3, 3), rotation, atol=1e-6)
    new_affine = nifti.case_affine(new_case)
    assert np.allclose(new_affine[:3, :3], rotation @ np.diag([0.3, 0.3, 0.3]), atol=1e-6)
    old_center = _xyz_center(nifti.case_affine(case), case.shape)
    assert np.allclose(_xyz_center(new_affine, new_case.shape), old_center, atol=0.4)
    # 非单位阵会触发原型已知的轴对齐渲染限制提示；这里只要求几何字段本身是保旋转的
    assert any("direction 不是单位阵" in item for item in report["warnings"])

    written = nifti.read_nifti(str(out_dir / "case001_0000.nii.gz"))
    assert written["spacing"] == pytest.approx((0.3, 0.3, 0.3), abs=1e-4)
    assert np.allclose(np.asarray(written["direction"]).reshape(3, 3), rotation, atol=1e-4)
    assert np.allclose(written["affine"], new_affine, atol=1e-4)


def test_preprocess_zero_background_with_seg_keeps_full_grid_and_cropped_affine(case_tmp):
    """零背景 + 非整卷标签：不再 shape 不一致；完整产物与裁剪产物各有正确的物理仿射。"""
    shape = (24, 48, 48)
    image = np.zeros(shape, dtype=np.float32)
    image[6:18, 8:40, 10:38] = 1200.0 + np.random.default_rng(7).normal(
        0.0, 20.0, size=(12, 32, 28)
    ).astype(np.float32)
    seg = np.zeros(shape, dtype=np.uint8)
    seg[8:16, 10:20, 12:24] = MANDIBLE
    seg[8:12, 12:18, 14:20] = TOOTH
    case = CaseModel(
        case_id="case_zero_bg",
        image=image,
        spacing=(0.6, 0.6, 0.6),
        origin=(10.0, 20.0, 30.0),
        direction=tuple(float(v) for v in np.eye(3).ravel()),
        seg=seg,
        meta={},
        paths={},
    )
    out_dir = case_tmp / "zero_bg"
    new_case, report = preprocess.preprocess_case(case, write_dir=str(out_dir))

    full_shape = (48, 96, 96)
    cropped_shape = (24, 64, 56)
    assert report["resampled"]["new_shape_zyx"] == list(full_shape)
    assert report["resampled"]["new_shape_cropped_zyx"] == list(cropped_shape)
    assert report["cropped"]["bbox_zyx"] == [6, 18, 8, 40, 10, 38]
    assert new_case.shape == full_shape
    assert new_case.has_seg and new_case.seg.shape == new_case.image.shape
    assert {1, MANDIBLE} <= set(int(v) for v in np.unique(new_case.seg))
    assert set(int(v) for v in np.unique(new_case.seg)) <= {0, TOOTH, MANDIBLE}
    assert is_identity_direction(new_case.direction)

    full_affine = nifti.case_affine(new_case)
    raw = nifti.read_nifti(str(out_dir / "case_zero_bg_0000.nii.gz"))
    norm = nifti.read_nifti(str(out_dir / "case_zero_bg_0000_norm.nii.gz"))
    seg_out = nifti.read_nifti(str(out_dir / "case_zero_bg_seg.nii.gz"))
    for info in (raw, norm, seg_out):
        assert info["array"].shape == full_shape
        assert info["spacing"] == pytest.approx((0.3, 0.3, 0.3), abs=1e-4)
        assert np.allclose(info["affine"], full_affine, atol=1e-4)
    assert new_case.seg.dtype == np.uint8
    assert np.array_equal(seg_out["array"], new_case.seg)

    cropped = nifti.read_nifti(str(out_dir / "case_zero_bg_0000_cropped_norm.nii.gz"))
    cropped_affine = np.asarray(report["geometry"]["cropped_affine"], dtype=float)
    assert cropped["array"].shape == cropped_shape
    assert cropped["spacing"] == pytest.approx((0.3, 0.3, 0.3), abs=1e-4)
    assert np.allclose(cropped["affine"], cropped_affine, atol=1e-4)
    # 裁剪产物必须落在原体积中该包围盒的物理位置，而不是重新以全卷中心为中心
    old_linear = np.diag([0.6, 0.6, 0.6])
    old_center = np.array([10.0, 20.0, 30.0]) + old_linear @ np.array([48.0, 96.0, 96.0]) / 2.0
    lower_xyz = np.array([10.0, 8.0, 6.0])
    source_shape_xyz = np.array([28.0, 32.0, 12.0])
    expected_crop_center = (
        np.array([10.0, 20.0, 30.0]) + old_linear @ (lower_xyz + source_shape_xyz / 2.0)
    )
    actual_crop_center = _xyz_center(cropped_affine, cropped_shape)
    assert np.allclose(actual_crop_center, expected_crop_center, atol=1e-4)
    assert not np.allclose(actual_crop_center, old_center, atol=1.0)
    assert not np.allclose(cropped_affine[:3, 3], full_affine[:3, 3], atol=1.0)


def test_preprocess_image_only_reports_validation_warnings_and_valid_geometry():
    case = make_hu_case(spacing=(0.6, 0.6, 0.6))
    case.seg = None
    new_case, report = preprocess.preprocess_case(case)
    assert not new_case.has_seg
    assert new_case.spacing == pytest.approx((0.3, 0.3, 0.3), abs=1e-7)
    assert is_identity_direction(new_case.direction)
    assert any("没有分割标签" in item for item in report["warnings"])
    assert any("没有分割标签" in item for item in new_case.meta["warnings"])
    assert not any("direction 不是单位阵" in item for item in report["warnings"])
