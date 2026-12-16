"""P1 导入与完整性校验的测试（接口文档 §3/§4 的命名与轴序约定）。"""

from __future__ import annotations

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
