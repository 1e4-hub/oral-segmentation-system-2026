"""P1 导入与完整性校验的测试（接口文档 §3/§4 的命名与轴序约定）。"""

from __future__ import annotations

import os

import numpy as np
import pytest

from oral_segmentation import loader
from oral_segmentation.synthetic import write_synthetic_case

SMALL = (48, 96, 96)


def test_derive_case_id_strips_channel_suffix():
    assert loader.derive_case_id("case001_0000.nii.gz") == "case001"
    assert loader.derive_case_id("case007_seg.nii.gz") == "case007"
    assert loader.derive_case_id(r"C:\data\case009.nii.gz") == "case009"


def test_derive_case_id_rejects_non_ascii():
    with pytest.raises(ValueError, match="ASCII"):
        loader.derive_case_id("病例001_0000.nii.gz")


def test_read_nifti_rejects_missing_and_empty_files(case_tmp):
    with pytest.raises(FileNotFoundError):
        loader.read_nifti(str(case_tmp / "missing.nii.gz"))
    empty = case_tmp / "empty.nii.gz"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="0 字节"):
        loader.read_nifti(str(empty))


def test_round_trip_keeps_axis_order_spacing_and_labels(case_tmp):
    write_synthetic_case(str(case_tmp), case_id="case001", shape=SMALL)
    case = loader.load_case_dir(str(case_tmp), case_id="case001")

    assert case.case_id == "case001"
    assert case.shape == SMALL
    assert case.spacing == pytest.approx((0.3, 0.3, 0.3), abs=1e-5)
    assert sorted(case.element_values()) == list(range(1, 37))
    assert case.meta["label_scheme"] == "canonical36"
    assert case.meta["axis_order"] == "Z,Y,X"
    assert case.meta["spacing_order"] == "sz,sy,sx"
    assert case.paths["input"].endswith("case001_0000.nii.gz")
    assert case.paths["seg_input"].endswith("case001_seg.nii.gz")
    assert case.meta["labels"] == list(range(0, 37))


def test_find_case_files_uses_documented_names(case_tmp):
    write_synthetic_case(str(case_tmp), case_id="case001", shape=SMALL)
    files = loader.find_case_files(str(case_tmp))
    assert files["image_path"].endswith("case001_0000.nii.gz")
    assert files["seg_path"].endswith("case001_seg.nii.gz")


def test_load_without_seg_only_warns(case_tmp):
    write_synthetic_case(str(case_tmp), case_id="case002", shape=SMALL)
    seg_path = case_tmp / "case002_seg.nii.gz"
    seg_path.unlink()
    with pytest.warns(UserWarning):
        case = loader.load_case_dir(str(case_tmp), case_id="case002")
    assert not case.has_seg
    assert any("没有分割标签" in item for item in case.meta["warnings"])


def test_shape_mismatch_between_image_and_seg_is_rejected(case_tmp):
    write_synthetic_case(str(case_tmp), case_id="case003", shape=(48, 96, 96))
    from oral_segmentation import nifti

    wrong = np.zeros((40, 96, 96), dtype=np.uint8)
    wrong[5:20, 10:40, 10:40] = 3
    affine = nifti.affine_from_geometry((0.3, 0.3, 0.3), (0.0, 0.0, 0.0), None)
    nifti.write_volume(str(case_tmp / "case003_seg.nii.gz"), wrong, affine=affine, dtype=np.uint8)

    with pytest.raises(ValueError, match="shape 不一致"):
        loader.load_case(
            str(case_tmp / "case003_0000.nii.gz"), str(case_tmp / "case003_seg.nii.gz")
        )


def test_describe_labels_lists_elements():
    from oral_segmentation.synthetic import make_synthetic_case

    case = make_synthetic_case(case_id="case004", shape=SMALL, with_metrics=False)
    entries = loader.describe_labels(case.seg)
    assert {entry["label"] for entry in entries} == set(range(1, 37))
    assert all(entry["voxels"] > 0 for entry in entries)
    by_label = {entry["label"]: entry for entry in entries}
    assert by_label[1]["key"] == "tooth_11" and by_label[1]["name"] == "牙 11"
    assert by_label[33]["key"] == "maxilla" and by_label[33]["name"] == "上颌骨"
    assert by_label[34]["key"] == "mandible"
    assert by_label[35]["key"] == "canal_left"
    assert by_label[36]["key"] == "canal_right"
    assert loader.known_label_set() == set(range(37))


# --------------------------------------------------------------------------
# P1 验收：基本信息、目录/单文件、坏文件明确报错、DICOM 序列
# --------------------------------------------------------------------------


def test_find_case_files_reports_kind(case_tmp):
    write_synthetic_case(str(case_tmp), case_id="case001", shape=SMALL)
    files = loader.find_case_files(str(case_tmp))
    assert files["kind"] == "nifti"
    assert files["dicom_files"] == []


def test_case_info_reports_size_spacing_hu_and_elements(case_tmp):
    write_synthetic_case(str(case_tmp), case_id="case001", shape=SMALL)
    case = loader.load_case_dir(str(case_tmp))
    info = loader.case_info(case)

    assert info["case_id"] == "case001"
    assert info["kind"] == "nifti"
    assert info["shape_zyx"] == list(SMALL)
    assert info["spacing_mm"] == pytest.approx([0.3, 0.3, 0.3], abs=1e-5)
    assert info["extent_mm"]["z"] == pytest.approx(SMALL[0] * 0.3, abs=1e-3)
    assert info["hu_range"]["min"] is not None and info["hu_range"]["max"] is not None
    assert info["hu_range"]["looks_like_ct"] is True  # 合成数据是 HU 量级
    assert {item["label"] for item in info["elements"]} == set(range(1, 37))
    assert info["voxels"] == SMALL[0] * SMALL[1] * SMALL[2]

    rows = loader.format_info_lines(info)
    names = [row[0] for row in rows]
    assert "尺寸 (Z,Y,X)" in names and "体素间距 mm" in names and "HU 范围" in names


def test_case_info_on_non_hu_data_does_not_claim_ct():
    from oral_segmentation.synthetic import make_synthetic_case

    case = make_synthetic_case(case_id="case005", shape=SMALL, with_metrics=False)
    case.image = np.clip((case.image - case.image.mean()) / case.image.std(), -3, 3).astype(np.float32)
    case.meta["intensity"] = {
        "min": float(case.image.min()), "max": float(case.image.max()),
        "p01": float(np.percentile(case.image, 1)), "p50": 0.0, "p99": float(np.percentile(case.image, 99)),
    }
    info = loader.case_info(case)
    assert info["hu_range"]["looks_like_ct"] is False


def test_corrupt_nifti_raises_readable_error(case_tmp):
    bad = case_tmp / "case_bad_0000.nii.gz"
    bad.write_bytes(b"this is definitely not a nifti file" * 10)
    with pytest.raises(ValueError, match="无法读取影像文件"):
        loader.read_nifti(str(bad))
    with pytest.raises(ValueError, match="无法读取影像文件"):
        loader.load_case(str(bad), case_id="case_bad")


def test_directory_without_image_gives_actionable_error(case_tmp):
    empty = case_tmp / "empty_case"
    empty.mkdir(parents=True, exist_ok=True)
    with pytest.raises(FileNotFoundError, match="既没有 NIfTI 影像"):
        loader.load_case_dir(str(empty))


def _write_synthetic_dicom_series(directory, array_zyx, spacing):
    """用 pydicom 写一套合法的合成 DICOM 序列（无真实患者信息）。

    为什么不用 SimpleITK 写：本仓库安装的 SimpleITK wheel 不支持
    ``ImageSeriesWriter`` 写 DICOM（实测报 "does not support writing a DICOM series"），
    所以用纯 Python 的 pydicom 生成，才能真实验证 P1 的 DICOM 读取路径。
    """
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    os.makedirs(directory, exist_ok=True)
    study_uid = generate_uid()
    series_uid = generate_uid()
    paths: list[str] = []
    for index in range(array_zyx.shape[0]):
        sop_uid = generate_uid()
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"  # Secondary Capture
        file_meta.MediaStorageSOPInstanceUID = sop_uid
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        path = os.path.join(directory, f"slice_{index:03d}.dcm")
        dataset = FileDataset(path, {}, file_meta=file_meta, preamble=b"\0" * 128)
        dataset.Modality = "CT"
        dataset.PatientName = "SYNTHETIC^PHANTOM"  # 合成数据，非真实患者
        dataset.PatientID = "SYNTH"
        dataset.StudyInstanceUID = study_uid
        dataset.SeriesInstanceUID = series_uid
        dataset.SOPInstanceUID = sop_uid
        dataset.SOPClassUID = file_meta.MediaStorageSOPClassUID
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.Rows = int(array_zyx.shape[1])
        dataset.Columns = int(array_zyx.shape[2])
        dataset.BitsAllocated = 16
        dataset.BitsStored = 16
        dataset.HighBit = 15
        dataset.PixelRepresentation = 1
        dataset.ImagePositionPatient = [0.0, 0.0, float(index * spacing[0])]
        dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        dataset.SliceThickness = float(spacing[0])
        dataset.PixelSpacing = [float(spacing[2]), float(spacing[1])]
        dataset.InstanceNumber = index + 1
        dataset.PixelData = np.asarray(array_zyx[index], dtype=np.int16).tobytes()
        dataset.save_as(path, write_like_original=False)
        paths.append(path)
    return paths


def test_dicom_series_round_trip(case_tmp):
    """DICOM 序列读取（P1 的可选输入）：合成序列 → 读取 → 自动识别。"""
    pytest.importorskip("pydicom")

    array = np.zeros((6, 24, 24), dtype=np.int16)
    array[2:4, 8:16, 8:16] = 1000
    series_dir = case_tmp / "dicom_series"
    paths = _write_synthetic_dicom_series(str(series_dir), array, (0.3, 0.3, 0.3))
    assert len(paths) == array.shape[0]

    files = loader.find_dicom_files(str(series_dir))
    assert len(files) == array.shape[0]
    assert all(loader.is_dicom_file(path) for path in files)

    info = loader.read_dicom_series(str(series_dir))
    assert info["array"].shape == array.shape
    assert info["spacing"] == pytest.approx((0.3, 0.3, 0.3), abs=1e-5)
    assert info["meta"]["kind"] == "dicom"
    # 骨块应在原位置（轴序没有颠倒）
    assert info["array"][2, 12, 12] == pytest.approx(1000.0)

    case = loader.load_dicom_dir(str(series_dir), case_id="case_dicom")
    assert case.case_id == "case_dicom"
    assert case.image.shape == array.shape
    assert not case.has_seg

    # 目录级入口也要能自动识别 DICOM
    files = loader.find_case_files(str(series_dir))
    assert files["kind"] == "dicom"
    auto = loader.load_case_dir(str(series_dir), case_id="case_dicom")
    assert auto.image.shape == array.shape
    info = loader.case_info(auto)
    assert info["kind"] == "dicom"
    assert info["shape_zyx"] == list(array.shape)


def test_dicom_series_flows_through_pipeline_and_preprocess(case_tmp):
    """P1 DICOM → 统一 pipeline → P2：纯影像可进入预处理，写出的 raw 几何为目标间距。"""
    pytest.importorskip("pydicom")
    from oral_segmentation import nifti, pipeline, preprocess

    array = np.zeros((8, 24, 24), dtype=np.int16)
    array[2:6, 8:16, 8:16] = 1000
    series_dir = case_tmp / "dicom_flow"
    _write_synthetic_dicom_series(str(series_dir), array, (0.5, 0.5, 0.5))

    # 默认仍需标签（沿用已有查看/导出的保护语义）
    with pytest.raises(pipeline.PipelineUnavailable, match="还没有分割结果"):
        pipeline.run(str(series_dir), case_id="case_dicom")

    loaded = pipeline.run(
        str(series_dir), case_id="case_dicom", require_seg=False, compute_metrics_now=False
    )
    assert loaded.meta["kind"] == "dicom"
    assert loaded.shape == array.shape
    assert not loaded.has_seg
    assert loaded.spacing == pytest.approx((0.5, 0.5, 0.5), abs=1e-5)

    out_dir = case_tmp / "dicom_preprocessed"
    new_case, report = preprocess.preprocess_case(loaded, write_dir=str(out_dir))
    expected_shape = preprocess.compute_new_shape(
        array.shape, loaded.spacing, (0.3, 0.3, 0.3)
    )
    assert new_case.shape == expected_shape
    assert new_case.spacing == pytest.approx((0.3, 0.3, 0.3), abs=1e-7)
    raw = nifti.read_nifti(str(out_dir / "case_dicom_0000.nii.gz"))
    assert raw["array"].shape == expected_shape
    assert raw["spacing"] == pytest.approx((0.3, 0.3, 0.3), abs=1e-4)
    assert np.allclose(np.linalg.norm(raw["affine"][:3, :3], axis=0), [0.3, 0.3, 0.3], atol=1e-5)
    assert np.allclose(raw["array"], new_case.image)


def test_cli_inspect_and_preprocess_accept_dicom_series(case_tmp):
    """命令行主入口也能直接使用 P1 的 DICOM 序列（无标签）完成检查与 P2。"""
    pytest.importorskip("pydicom")
    import json
    import subprocess
    import sys

    from oral_segmentation import nifti, preprocess

    array = np.zeros((8, 24, 24), dtype=np.int16)
    array[2:6, 8:16, 8:16] = 1000
    series_dir = case_tmp / "dicom_cli"
    _write_synthetic_dicom_series(str(series_dir), array, (0.5, 0.5, 0.5))
    gui_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = os.environ.copy()
    env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"})

    def run(script, *args):
        return subprocess.run(
            [sys.executable, os.path.join(gui_root, "scripts", script), *args],
            cwd=gui_root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )

    inspected = run(
        "inspect_case.py", "--case-dir", str(series_dir), "--case-id", "case_dicom_cli", "--json"
    )
    assert inspected.returncode == 0, inspected.stdout + inspected.stderr
    info = json.loads(inspected.stdout)
    assert info["kind"] == "dicom" and info["has_seg"] is False
    assert info["shape_zyx"] == list(array.shape)

    out_dir = case_tmp / "dicom_cli_preprocessed"
    processed = run(
        "preprocess_case.py",
        "--case-dir", str(series_dir),
        "--case-id", "case_dicom_cli",
        "--out-dir", str(out_dir),
        "--json",
    )
    assert processed.returncode in (0, 3), processed.stdout + processed.stderr
    payload = json.loads(processed.stdout)
    expected_shape = preprocess.compute_new_shape(array.shape, (0.5, 0.5, 0.5), (0.3, 0.3, 0.3))
    assert payload["resampled"]["new_shape_zyx"] == list(expected_shape)
    raw = nifti.read_nifti(str(out_dir / "case_dicom_cli_0000.nii.gz"))
    assert raw["array"].shape == expected_shape
    assert raw["spacing"] == pytest.approx((0.3, 0.3, 0.3), abs=1e-4)
    assert np.allclose(np.linalg.norm(raw["affine"][:3, :3], axis=0), [0.3, 0.3, 0.3], atol=1e-5)
