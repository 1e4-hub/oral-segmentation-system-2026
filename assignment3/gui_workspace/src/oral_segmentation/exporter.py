"""P6-lite：导出 STL / 分元素文件，并做可打印性校验。

对应接口文档 §3 的 ``P6 exporter.py`` / ``mesh_check.py``：按选中标签与几何信息
导出 STL/PLY，单位 mm、比例 1:1；校验失败时明确阻止交付。

输出布局（接口文档 §4）：

.. code-block:: text

    {output}/{case_id}/
       ├─ {case_id}_seg.nii.gz      修正后的规范 36 类标签（V20 掩膜补丁的结果）
       ├─ mesh/tooth_11.stl … tooth_48.stl
       ├─ mesh/{maxilla,mandible,canal_left,canal_right}.stl
       ├─ metrics.json              客观测量
       ├─ check_report.json         网格校验报告
       └─ mask_patches.json         人工修正补丁清单（可追溯）

诚实边界：水密性/非流形边用 VTK 判定；自交、最小壁厚本次**未实现**，
在报告里明确标为"未验证"，不冒充通过。
"""

from __future__ import annotations

import json
import os
from typing import Callable

import numpy as np

try:  # pragma: no cover
    import pyvista as pv
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("导出需要 pyvista：请先 pip install -r requirements.txt") from exc

from vtkmodules.vtkFiltersCore import vtkFeatureEdges, vtkMassProperties

from .case_model import element_key, label_name
from .extract import mesh_stats

ProgressCallback = Callable[[int, str], None]


def _notify(progress: ProgressCallback | None, percent: float, text: str) -> None:
    if progress is not None:
        progress(max(0, min(100, int(round(percent)))), str(text))


# --------------------------------------------------------------------------
# 网格校验
# --------------------------------------------------------------------------


def _edge_counts(mesh: "pv.PolyData") -> dict:
    """开放边与非流形边个数（分成两次过滤，避免混在一起数不清）。"""
    counts: dict[str, int] = {}
    for name, setter in (
        ("open_edges", "BoundaryEdgesOn"),
        ("non_manifold_edges", "NonManifoldEdgesOn"),
    ):
        edges = vtkFeatureEdges()
        edges.SetInputData(mesh)
        edges.BoundaryEdgesOff()
        edges.NonManifoldEdgesOff()
        edges.FeatureEdgesOff()
        edges.ManifoldEdgesOff()
        getattr(edges, setter)()
        edges.Update()
        counts[name] = int(edges.GetOutput().GetNumberOfCells())
    return counts


def check_mesh(mesh: "pv.PolyData | None") -> dict:
    """网格可打印性校验报告。"""
    if mesh is None:
        return {"available": False, "note": "该元素没有网格，未做校验"}
    triangles = mesh.triangulate()
    counts = _edge_counts(triangles)
    watertight = counts["open_edges"] == 0 and counts["non_manifold_edges"] == 0
    volume = None
    if watertight:
        mass = vtkMassProperties()
        mass.SetInputData(triangles)
        mass.Update()
        volume = float(mass.GetVolume())
    return {
        "available": True,
        "triangles": int(triangles.n_cells),
        "points": int(triangles.n_points),
        "open_edges": counts["open_edges"],
        "non_manifold_edges": counts["non_manifold_edges"],
        "watertight": bool(watertight),
        "volume_mm3_from_mesh": round(volume, 3) if volume is not None else None,
        "bounds_mm": [round(float(v), 4) for v in triangles.bounds],
        "size_mm": mesh_stats(triangles)["size_mm"],
        "checks": {
            "watertight": bool(watertight),
            "no_non_manifold_edges": counts["non_manifold_edges"] == 0,
            "unit_mm_1to1": True,
            "self_intersection": None,
            "min_wall_thickness": None,
        },
        "unverified": ["self_intersection", "min_wall_thickness"],
        "note": (
            "水密性与非流形边已由 VTK 判定；自交与最小壁厚本次未实现，"
            "标记为未验证（不得当作通过）"
        ),
    }


def check_report(meshes: dict, progress: ProgressCallback | None = None) -> dict:
    """逐元素校验报告 + 总判定；``progress`` 接收本阶段的 0–100 百分比与提示。"""
    items = list(meshes.items())
    total = max(1, len(items))
    elements: dict[str, dict] = {}
    for index, (value, mesh) in enumerate(items):
        _notify(
            progress,
            100.0 * index / total,
            f"正在校验网格（{index + 1}/{total}）：{label_name(value)}…",
        )
        elements[element_key(value)] = check_mesh(mesh)
    _notify(progress, 100, f"网格校验完成（{len(items)} 个元素）")
    failed = [
        key
        for key, report in elements.items()
        if report.get("available") and not report.get("watertight")
    ]
    return {
        "elements": elements,
        "watertight_all": not failed,
        "failed_elements": failed,
        "verdict": "可交付（水密性通过）" if not failed else "存在非水密元素，请先修正再交付",
        "unverified": ["self_intersection", "min_wall_thickness"],
    }


# --------------------------------------------------------------------------
# 落盘
# --------------------------------------------------------------------------


def write_seg_nifti(case, path: str) -> str:
    """把（可能被医师修正过的）标签写回 NIfTI，保持原几何信息。

    几何按输入病例的仿射矩阵原样写出（不重排、不丢方向），路径含中文也正常
    （后端见 :mod:`oral_segmentation.nifti`）。
    """
    from . import nifti  # 局部导入，避免模块加载顺序问题

    if not case.has_seg:
        raise ValueError("该病例没有标签，无法写出 seg.nii.gz")
    return nifti.write_volume(
        path,
        case.seg,
        affine=nifti.case_affine(case),
        dtype=np.uint8,
    )


def export_element_stl(mesh: "pv.PolyData", path: str) -> dict:
    """导出单个元素的 STL（二进制，单位 mm，1:1）。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    triangles = mesh.triangulate()
    triangles.save(path)
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise IOError(f"STL 写出失败：{path}")
    return {
        "path": os.path.abspath(path),
        "bytes": int(os.path.getsize(path)),
        "triangles": int(triangles.n_cells),
    }


def export_case(
    case,
    meshes: dict,
    out_dir: str,
    metrics: dict | None = None,
    patch_manifest: list | None = None,
    write_seg: bool = True,
    elements: list[str] | None = None,
    progress: ProgressCallback | None = None,
) -> dict:
    """导出病例的全部产物，返回写入清单与校验报告。

    ``progress(percent, message)`` 可选，覆盖本函数导出阶段（0–100）：写出每个
    元素 STL、逐元素水密性校验、写出报告/指标/补丁/标签。可抛异常（如取消任务）。
    """
    _notify(progress, 0, "正在准备导出目录…")
    case_dir = os.path.join(os.path.abspath(out_dir), case.case_id)
    mesh_dir = os.path.join(case_dir, "mesh")
    os.makedirs(mesh_dir, exist_ok=True)

    written: list[dict] = []
    if elements is not None:
        wanted = [str(key) for key in elements]
        wanted_set = set(wanted)
        available = {element_key(value) for value in meshes}
        unknown = [key for key in wanted if key not in available]
        if unknown:
            raise ValueError(
                f"病例 {case.case_id} 没有可导出的元素：{unknown}；可用元素：{sorted(available)}"
            )
        meshes = {
            value: mesh for value, mesh in meshes.items() if element_key(value) in wanted_set
        }

    items = list(meshes.items())
    total = max(1, len(items))
    for index, (value, mesh) in enumerate(items):
        key = element_key(value)
        _notify(
            progress,
            55.0 * index / total,
            f"正在写出 STL（{index + 1}/{total}）：{label_name(value)} → {key}.stl…",
        )
        written.append(export_element_stl(mesh, os.path.join(mesh_dir, f"{key}.stl")))

    def _check_progress(percent: int, message: str) -> None:
        _notify(progress, 55.0 + float(percent) * 0.35, message)

    report = check_report(meshes, progress=_check_progress if progress is not None else None)
    report_path = os.path.join(case_dir, "check_report.json")
    _notify(progress, 91, "正在写出 check_report.json…")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    written.append({"path": os.path.abspath(report_path)})

    if metrics is not None:
        from .metrics import metrics_to_json  # 避免循环导入

        metrics_path = os.path.join(case_dir, "metrics.json")
        _notify(progress, 94, "正在写出 metrics.json…")
        with open(metrics_path, "w", encoding="utf-8") as handle:
            handle.write(metrics_to_json(metrics))
        written.append({"path": os.path.abspath(metrics_path)})

    if patch_manifest:
        patch_path = os.path.join(case_dir, "mask_patches.json")
        _notify(progress, 96, "正在写入手工修正记录 mask_patches.json…")
        with open(patch_path, "w", encoding="utf-8") as handle:
            json.dump(patch_manifest, handle, ensure_ascii=False, indent=2)
        written.append({"path": os.path.abspath(patch_path)})

    if write_seg and case.has_seg:
        seg_path = write_seg_nifti(case, os.path.join(case_dir, f"{case.case_id}_seg.nii.gz"))
        _notify(progress, 98, "正在写出修正后的分割标签…")
        written.append({"path": seg_path})

    _notify(progress, 100, f"导出完成：已写出 {len(written)} 个文件")
    return {
        "case_id": case.case_id,
        "output_dir": case_dir,
        "files": written,
        "report": report,
        "report_path": os.path.abspath(report_path),
    }
