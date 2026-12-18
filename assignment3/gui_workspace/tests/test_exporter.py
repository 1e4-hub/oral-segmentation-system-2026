"""P6 导出与可打印性校验的测试。

诚实性要求：未实现的检查（自交、最小壁厚）必须显式标为"未验证"，
不能被当作通过。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from oral_segmentation import exporter  # noqa: E402
from oral_segmentation.session import CaseSession  # noqa: E402
from oral_segmentation.synthetic import make_synthetic_case, write_synthetic_case  # noqa: E402
from oral_segmentation.undo import AXIS_Y, AXIS_Z  # noqa: E402

SMALL = (48, 96, 96)


def make_session():
    case = make_synthetic_case(case_id="case001", shape=SMALL, with_metrics=False)
    return CaseSession(case)


def test_check_mesh_reports_watertight_for_closed_sphere():
    sphere = pv.Sphere(radius=5.0, theta_resolution=32, phi_resolution=32)
    report = exporter.check_mesh(sphere)
    assert report["available"] is True
    assert report["watertight"] is True
    assert report["open_edges"] == 0
    assert report["non_manifold_edges"] == 0
    assert report["volume_mm3_from_mesh"] == pytest.approx(4 / 3 * np.pi * 125, rel=0.05)
    assert report["checks"]["unit_mm_1to1"] is True
    assert set(report["unverified"]) == {"self_intersection", "min_wall_thickness"}


def test_check_mesh_flags_open_surface():
    plane = pv.Plane(i_size=10, j_size=10)
    report = exporter.check_mesh(plane)
    assert report["watertight"] is False
    assert report["open_edges"] > 0


def test_check_mesh_handles_missing_mesh():
    report = exporter.check_mesh(None)
    assert report["available"] is False
    assert "未做校验" in report["note"]


def test_export_case_writes_documented_layout(case_tmp):
    session = make_session()
    result = session.export(str(case_tmp))

    case_dir = os.path.join(str(case_tmp), "case001")
    assert os.path.isdir(case_dir)
    fdi_codes = (
        "11", "12", "13", "14", "15", "16", "17", "18",
        "21", "22", "23", "24", "25", "26", "27", "28",
        "31", "32", "33", "34", "35", "36", "37", "38",
        "41", "42", "43", "44", "45", "46", "47", "48",
    )
    expected_keys = {f"tooth_{code}" for code in fdi_codes} | {
        "maxilla", "mandible", "canal_left", "canal_right"
    }
    for name in expected_keys:
        path = os.path.join(case_dir, "mesh", f"{name}.stl")
        assert os.path.isfile(path), path
        assert os.path.getsize(path) > 100
    actual_stls = {p[:-4] for p in os.listdir(os.path.join(case_dir, "mesh")) if p.endswith(".stl")}
    assert actual_stls == expected_keys  # 36 个元素各导出独立 STL，无旧合并类 teeth.stl
    assert not os.path.exists(os.path.join(case_dir, "mesh", "teeth.stl"))

    assert os.path.isfile(os.path.join(case_dir, "metrics.json"))
    assert os.path.isfile(os.path.join(case_dir, "check_report.json"))
    assert os.path.isfile(os.path.join(case_dir, "case001_seg.nii.gz"))
    assert os.path.isfile(os.path.join(case_dir, "mask_patches.json")) is False  # 没有修正就不写

    with open(os.path.join(case_dir, "metrics.json"), encoding="utf-8") as handle:
        metrics = json.load(handle)
    assert metrics["case_id"] == "case001"
    assert "disclaimer" in metrics

    report = result["report"]
    assert "verdict" in report
    assert set(report["unverified"]) == {"self_intersection", "min_wall_thickness"}
    assert set(report["elements"]) == expected_keys
    assert set(metrics["elements"]) == expected_keys
    assert all(report["elements"][name]["watertight"] for name in expected_keys)


def test_exported_stl_bounds_match_mesh_millimetres(case_tmp):
    session = make_session()
    meshes = session.element_meshes([34])
    result = session.export(str(case_tmp), elements=["mandible"])
    path = os.path.join(result["output_dir"], "mesh", "mandible.stl")
    loaded = pv.read(path)
    assert loaded.bounds == pytest.approx(meshes[34].bounds, abs=1e-3)
    # 单位是 mm、比例 1:1：尺寸应与体素几何一致（合成病例 x 方向约 28.5 mm）
    size_x = loaded.bounds[1] - loaded.bounds[0]
    assert 10.0 < size_x < 40.0


def test_export_can_select_individual_tooth(case_tmp):
    """可单独导出指定 FDI 牙位，且不会连带导出合并牙类或其他牙。"""
    session = make_session()
    meshes = session.element_meshes([27, 34])
    result = session.export(str(case_tmp), elements=["tooth_43"])
    mesh_dir = os.path.join(result["output_dir"], "mesh")
    assert sorted(os.listdir(mesh_dir)) == ["tooth_43.stl"]
    loaded = pv.read(os.path.join(mesh_dir, "tooth_43.stl"))
    assert loaded.bounds == pytest.approx(meshes[27].bounds, abs=1e-3)
    assert set(result["report"]["elements"]) == {"tooth_43"}


def test_export_records_patch_manifest_after_manual_correction(case_tmp):
    session = make_session()
    session.editor.paint(AXIS_Z, 20, [(30, 30)], radius=3, label=1)
    result = session.export(str(case_tmp))
    manifest_path = os.path.join(result["output_dir"], "mask_patches.json")
    assert os.path.isfile(manifest_path)
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    assert manifest and manifest[0]["label"] == 1


def test_write_seg_nifti_round_trip(case_tmp):
    """写回的标签必须与内存中的一致，且几何（spacing/origin）原样保留。"""
    from oral_segmentation import nifti

    session = make_session()
    session.editor.paint(AXIS_Y, 30, [(20, 20)], radius=2, label=3)
    path = os.path.join(str(case_tmp), "case001_seg.nii.gz")
    exporter.write_seg_nifti(session.case, path)

    info = nifti.read_nifti(path)
    assert info["array"].shape == session.case.seg.shape
    assert np.array_equal(info["array"], session.case.seg)
    assert info["dtype"] in ("uint8", "|u1")
    assert info["spacing"] == pytest.approx(session.case.spacing, abs=1e-5)
    assert info["origin"] == pytest.approx(session.case.origin or (0.0, 0.0, 0.0), abs=1e-5)


def test_export_from_directory_round_trip(case_tmp):
    """从写出的合成病例目录读回来再导出，验证整条链路。"""
    from oral_segmentation import pipeline

    source = case_tmp / "source"
    write_synthetic_case(str(source), case_id="case001", shape=SMALL)
    case = pipeline.run(str(source))
    session = pipeline.build_session(case)
    result = session.export(str(case_tmp / "out"))
    assert result["report"]["elements"]
    assert os.path.isfile(os.path.join(result["output_dir"], "metrics.json"))


def test_export_progress_is_monotonic_and_covers_extraction_stl_and_validation(case_tmp):
    session = make_session()
    events: list[tuple[int, str]] = []
    session.export(str(case_tmp / "progress_out"), progress=lambda p, m: events.append((int(p), m)))
    percentages = [percent for percent, _ in events]
    assert percentages == sorted(percentages)
    assert percentages[0] >= 0 and percentages[-1] == 100 and max(percentages) <= 100
    texts = [text for _, text in events]
    assert sum("正在提取等值面" in text for text in texts) == 36
    assert sum("正在写出 STL" in text for text in texts) == 36
    assert sum("正在校验网格" in text for text in texts) == 36
    assert any("check_report.json" in text for text in texts)
    assert any("metrics.json" in text for text in texts)


def test_export_progress_error_path_can_cancel_before_writing(case_tmp):
    session = make_session()
    from oral_segmentation.ui.workers import WorkerCancelled

    def cancel(percent, message):
        if percent >= 5:
            raise WorkerCancelled("测试取消")

    with pytest.raises(WorkerCancelled):
        session.export(str(case_tmp / "cancelled_out"), progress=cancel)
    assert not (case_tmp / "cancelled_out" / "case001" / "mesh" / "tooth_11.stl").exists()


def test_export_rejects_unknown_element_with_clear_error(case_tmp):
    session = make_session()
    with pytest.raises(ValueError, match="没有这些元素"):
        session.export(str(case_tmp / "bad_elements"), elements=["tooth_99"])
    with pytest.raises(ValueError, match="没有指定要导出的元素"):
        session.export(str(case_tmp / "empty_elements"), elements=[])
