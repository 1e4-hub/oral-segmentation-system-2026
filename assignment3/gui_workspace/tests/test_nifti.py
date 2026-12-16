"""NIfTI 后端测试：ASCII 与中文输入路径、几何往返、后端标注。

背景（实测）：SimpleITK 的 NIfTI 引擎在 Windows 上用窄字符路径打开文件，
**中文路径读写都会失败**。仓库自身已全部改用 ASCII 路径；外部病例仍可能位于
中文目录，所以保留两条路径的测试：nibabel 直接处理 Unicode，SimpleITK 仅在
需要时经 ASCII 临时副本回退。
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from oral_segmentation import nifti


def test_a_backend_is_available():
    assert nifti.available_backend() in {"nibabel", "simpleitk"}


def test_affine_from_geometry_matches_spacing_and_origin():
    affine = nifti.affine_from_geometry((0.5, 0.6, 0.7), (10.0, -4.0, 7.5), None)
    assert affine.shape == (4, 4)
    assert affine[:3, 3] == pytest.approx((10.0, -4.0, 7.5))
    # 对角线顺序为 (sx, sy, sz)
    assert affine[0, 0] == pytest.approx(0.7)
    assert affine[1, 1] == pytest.approx(0.6)
    assert affine[2, 2] == pytest.approx(0.5)


def test_geometry_round_trip_with_identity_direction():
    affine = nifti.affine_from_geometry((0.5, 0.6, 0.7), (10.0, -4.0, 7.5), None)
    zooms = np.linalg.norm(affine[:3, :3], axis=0)
    spacing, origin, direction = nifti.geometry_from_affine(affine, zooms)
    assert spacing == pytest.approx((0.5, 0.6, 0.7))
    assert origin == pytest.approx((10.0, -4.0, 7.5))
    assert direction == pytest.approx(tuple(float(v) for v in np.eye(3).ravel()))


def test_direction_is_preserved_for_permuted_axes():
    direction = (0, 0, 1, 0, 1, 0, 1, 0, 0)  # x 与 z 互换
    affine = nifti.affine_from_geometry((0.3, 0.3, 0.3), (0.0, 0.0, 0.0), direction)
    zooms = np.linalg.norm(affine[:3, :3], axis=0)
    _, _, back = nifti.geometry_from_affine(affine, zooms)
    assert back == pytest.approx(direction)


def test_round_trip_on_ascii_path(case_tmp):
    """在 ASCII 路径上的普通往返。

    仓库及测试夹具应为 ASCII 路径；若仍检出到中文父目录，夹具会落在非 ASCII
    路径下，本项按条件跳过，非 ASCII 输入支持由下一个测试单独覆盖。
    """
    if not str(case_tmp).isascii():
        pytest.skip("测试夹具位于非 ASCII 检出路径下，跳过 ASCII 专项；请将仓库放到全 ASCII 路径")
    target = case_tmp / "plain" / "case001_seg.nii.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    volume = np.zeros((8, 9, 10), dtype=np.uint8)
    volume[2:5, 3:6, 4:8] = 3
    affine = nifti.affine_from_geometry((0.3, 0.3, 0.3), (0.0, 0.0, 0.0), None)
    nifti.write_volume(str(target), volume, affine=affine, dtype=np.uint8)

    info = nifti.read_nifti(str(target))
    assert info["array"].shape == (8, 9, 10)
    assert np.array_equal(info["array"], volume)
    assert info["spacing"] == pytest.approx((0.3, 0.3, 0.3), abs=1e-5)
    assert info["meta"]["path_is_ascii"] is True


def test_round_trip_on_chinese_path(case_tmp):
    """外部中文目录必须能读能写（仓库路径已 ASCII，此测试仍覆盖中文用户输入）。"""
    if nifti.available_backend() != "nibabel" and nifti._ascii_temp_dir() is None:
        pytest.skip("SimpleITK 后端处理中文路径需要一个可写的 ASCII 临时目录")

    target = case_tmp / "中文目录" / "病例_seg.nii.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    volume = np.zeros((8, 9, 10), dtype=np.uint8)
    volume[2:5, 3:6, 4:8] = 3
    affine = nifti.affine_from_geometry((0.3, 0.3, 0.3), (1.0, 2.0, 3.0), None)

    written = nifti.write_volume(str(target), volume, affine=affine, dtype=np.uint8)
    assert written == str(target)
    assert target.is_file()

    info = nifti.read_nifti(str(target))
    assert np.array_equal(info["array"], volume)
    assert info["spacing"] == pytest.approx((0.3, 0.3, 0.3), abs=1e-5)
    assert info["origin"] == pytest.approx((1.0, 2.0, 3.0), abs=1e-5)
    assert info["meta"]["path_is_ascii"] is False


def test_read_errors_are_explicit(case_tmp):
    with pytest.raises(FileNotFoundError):
        nifti.read_nifti(str(case_tmp / "missing.nii.gz"))
    empty = case_tmp / "empty.nii.gz"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="0 字节"):
        nifti.read_nifti(str(empty))


def test_write_rejects_non_3d():
    with pytest.raises(ValueError, match="三维"):
        nifti.write_volume("x.nii.gz", np.zeros((4, 4), dtype=np.uint8), affine=np.eye(4))


def test_simpleitk_backend_keeps_z_y_x_order(case_tmp):
    """SimpleITK 的数组本来就是 (Z,Y,X)，回退分支不能再转置一次（曾出过 Z/X 互换）。"""
    pytest.importorskip("SimpleITK")
    target = case_tmp / "sitk" / "case001_seg.nii.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    volume = np.zeros((5, 6, 7), dtype=np.uint8)
    volume[1, 2, 3] = 42
    affine = nifti.affine_from_geometry((0.3, 0.3, 0.3), (0.0, 0.0, 0.0), None)
    nifti.write_volume(str(target), volume, affine=affine, dtype=np.uint8)

    info = nifti._read_simpleitk(str(target))
    assert info["array"].shape == (5, 6, 7)
    assert int(info["array"][1, 2, 3]) == 42
    assert info["spacing"] == pytest.approx((0.3, 0.3, 0.3), abs=1e-5)
    assert info["dtype"] in ("uint8", "|u1")

    if nifti.available_backend() == "nibabel":
        other = nifti._read_nibabel(str(target))
        assert np.array_equal(info["array"], other["array"])
        assert info["spacing"] == pytest.approx(other["spacing"], abs=1e-5)


def test_ascii_temp_copy_sanitises_file_name(case_tmp, monkeypatch):
    """回退路径的临时文件名必须 ASCII：原文件名可能是中文，照搬过去仍会失败。"""
    root = case_tmp / "asciipath"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ORAL_SEG_ASCII_TMPDIR", str(root))
    source = case_tmp / "中文文件_seg.nii.gz"
    source.write_bytes(b"x")
    staged = nifti._ascii_temp_copy(str(source))
    assert staged is not None
    temp_file, temp_dir = staged
    assert os.path.isabs(temp_file) and os.path.basename(temp_file).isascii()
    assert str(temp_dir).isascii()
    assert os.path.isfile(temp_file)
    import shutil

    shutil.rmtree(temp_dir, ignore_errors=True)
    from oral_segmentation.case_model import CaseModel

    affine = np.arange(16, dtype=float).reshape(4, 4)
    case = CaseModel(
        case_id="case001",
        image=np.zeros((2, 2, 2), dtype=np.float32),
        spacing=(0.3, 0.3, 0.3),
        origin=(1.0, 2.0, 3.0),
        direction=tuple(float(v) for v in np.eye(3).ravel()),
        seg=np.zeros((2, 2, 2), dtype=np.uint8),
        meta={"affine": [[float(v) for v in row] for row in affine]},
    )
    assert nifti.case_affine(case) == pytest.approx(affine)


def test_case_affine_rebuilds_from_geometry_when_absent():
    from oral_segmentation.case_model import CaseModel

    case = CaseModel(
        case_id="case002",
        image=np.zeros((2, 2, 2), dtype=np.float32),
        spacing=(0.5, 0.6, 0.7),
        origin=(0.0, 0.0, 0.0),
        direction=tuple(float(v) for v in np.eye(3).ravel()),
        seg=np.zeros((2, 2, 2), dtype=np.uint8),
    )
    affine = nifti.case_affine(case)
    assert affine[0, 0] == pytest.approx(0.7)
    assert affine[2, 2] == pytest.approx(0.5)
