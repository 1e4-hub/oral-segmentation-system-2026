"""P5-lite：客观测量参考（只给可复核的客观量，不给诊断结论）。

对应接口文档 §3 的 ``P5 metrics.py``：输入影像、标签与 spacing，返回可 JSON
序列化的客观指标，并保存 ``metrics.json``。界面里每条参考都带来源标签，
并按 SSR-4.5 只做"几何测量 + 质量自检"，不做病变识别、不做治疗建议。

能提供的（与 CDR 文档 §5.2 白名单一致）：元素清单、逐元素体积与包围盒、
牙齿连通域计数、邻接粗估、分割质量自检分。
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from .case_model import (
    DISCLAIMER,
    FINE_LABEL_MAX,
    LABELS,
    element_key,
    group_of,
    is_reliable,
    label_name,
    label_note,
)

try:  # scipy 仅用于连通域计数，缺失时降级为"未计算"
    from scipy import ndimage as _ndimage
except ImportError:  # pragma: no cover
    _ndimage = None

#: 与训练一致的体素间距（接口文档 §3 P2 约定）
TARGET_SPACING_MM = 0.30


def _index_to_mm(case, index_zyx: np.ndarray) -> np.ndarray:
    """体素下标 (z, y, x) → 物理坐标 mm（X, Y, Z 顺序）。"""
    spacing = np.asarray(case.spacing, dtype=float)
    origin = np.asarray(case.origin or (0.0, 0.0, 0.0), dtype=float)
    index_zyx = np.asarray(index_zyx, dtype=float)
    return np.array(
        [
            origin[0] + index_zyx[2] * spacing[2],
            origin[1] + index_zyx[1] * spacing[1],
            origin[2] + index_zyx[0] * spacing[0],
        ]
    )


def count_components(mask: np.ndarray) -> int | None:
    """连通域个数（6-邻接）；scipy 缺失时返回 None（界面显示"未计算"）。"""
    if _ndimage is None:
        return None
    if not np.any(mask):
        return 0
    structure = _ndimage.generate_binary_structure(3, 1)
    labeled, count = _ndimage.label(mask, structure=structure)
    return int(count)


def compute_metrics(case, include_components: bool = True) -> dict[str, Any]:
    """计算客观测量与质量自检，返回可直接写 ``metrics.json`` 的字典。"""
    started = time.perf_counter()
    spacing = np.asarray(case.spacing, dtype=float)
    voxel_volume = float(np.prod(spacing))
    warnings = list(case.meta.get("warnings", []))

    elements: dict[str, dict[str, Any]] = {}
    for value in case.element_values():
        mask = case.seg == value
        voxels = int(np.count_nonzero(mask))
        entry: dict[str, Any] = {
            "label": int(value),
            "name": label_name(value),
            "key": element_key(value),
            "group": group_of(value),
            "reliable": is_reliable(value),
            "voxels": voxels,
            "volume_mm3": round(voxels * voxel_volume, 3),
            "note": label_note(value),
            "source": f"由 {case.case_id} 的分割标签体素与 spacing 直接计算",
        }
        bounds = _mask_bounds(mask)
        if bounds is not None:
            lower, upper = bounds
            size_voxels = np.array(upper) - np.array(lower)
            entry["bbox_index_zyx"] = [int(v) for v in lower] + [int(v) for v in upper]
            entry["size_mm"] = {
                "x": round(float(size_voxels[2] * spacing[2]), 3),
                "y": round(float(size_voxels[1] * spacing[1]), 3),
                "z": round(float(size_voxels[0] * spacing[0]), 3),
            }
            entry["bbox_mm"] = {
                axis: [
                    round(float(_index_to_mm(case, np.array(lower))[i]), 3),
                    round(float(_index_to_mm(case, np.array(upper))[i]), 3),
                ]
                for i, axis in enumerate(("x", "y", "z"))
            }
            centroid_index = np.array(
                [np.mean(np.argwhere(mask), axis=0)[i] for i in range(3)]
            )
            centroid_mm = _index_to_mm(case, centroid_index)
            entry["centroid_mm"] = {
                axis: round(float(centroid_mm[i]), 3) for i, axis in enumerate(("x", "y", "z"))
            }
        else:
            entry["size_mm"] = {"x": 0.0, "y": 0.0, "z": 0.0}
            entry["centroid_mm"] = {"x": None, "y": None, "z": None}
        entry["components"] = (
            count_components(mask) if include_components else None
        )
        if int(value) == 1 and entry["components"] is not None:
            entry["components_note"] = (
                "牙齿为合并类：连通域个数只是粗略参考，"
                "不代表逐颗牙分割能力（fine 模型未接入）"
            )
        elements[element_key(value)] = entry

    foreground = int(np.count_nonzero(case.seg)) if case.has_seg else 0
    total = int(case.seg.size) if case.has_seg else 0
    quality = {
        "foreground_voxels": foreground,
        "foreground_fraction": round(foreground / total, 6) if total else 0.0,
        "labels_present": case.all_label_values(),
        "isotropic_0_30_mm": bool(np.allclose(spacing, TARGET_SPACING_MM, atol=1e-3)),
        "spacing_mm": [round(float(v), 4) for v in spacing],
        "unknown_labels": [
            int(v)
            for v in case.all_label_values()
            if v not in LABELS and not (6 <= int(v) <= FINE_LABEL_MAX)
        ],
        "warnings": warnings,
    }

    self_check = build_self_check(case, elements, quality)
    elapsed = time.perf_counter() - started
    return {
        "case_id": case.case_id,
        "generated_by": "GUI 原型 P5-lite（客观测量参考）",
        "units": {"length": "mm", "volume": "mm^3"},
        "image": {
            "shape_zyx": list(case.shape),
            "spacing_mm": [round(float(v), 4) for v in spacing],
            "origin_mm": [round(float(v), 4) for v in (case.origin or (0.0, 0.0, 0.0))],
            "intensity": case.meta.get("intensity", {}),
        },
        "elements": elements,
        "quality": quality,
        "self_check": self_check,
        "compute_seconds": round(elapsed, 3),
        "source_note": (
            "全部数值由分割标签体素与 spacing 直接计算；上颌骨与牙槽管仅可视化、"
            "不作为临床精度承诺，牙齿为合并类、不支持逐颗牙结论"
        ),
        "disclaimer": DISCLAIMER,
    }


def _mask_bounds(mask: np.ndarray):
    index = np.argwhere(mask)
    if index.size == 0:
        return None
    lower = tuple(int(v) for v in index.min(axis=0))
    upper = tuple(int(v) + 1 for v in index.max(axis=0))
    return lower, upper


def build_self_check(case, elements: dict, quality: dict) -> dict:
    """启发式质量自检（提示用，不是精度指标）。"""
    items = [
        {
            "name": "影像与标签形状一致",
            "ok": bool(case.has_seg and case.seg.shape == case.image.shape),
            "detail": f"image{case.shape} seg{tuple(case.seg.shape) if case.has_seg else None}",
        },
        {
            "name": "体素间距 0.30 mm 各向同性",
            "ok": quality["isotropic_0_30_mm"],
            "detail": f"{quality['spacing_mm']}",
        },
        {
            "name": "标签值在已知范围内",
            "ok": not quality["unknown_labels"],
            "detail": f"未知标签 {quality['unknown_labels'] or '无'}",
        },
        {
            "name": "下颌骨存在（当前承诺类别）",
            "ok": "mandible" in elements and elements["mandible"]["voxels"] > 0,
            "detail": f"voxels={elements.get('mandible', {}).get('voxels', 0)}",
        },
        {
            "name": "前景占比在合理区间（0.5%–60%）",
            "ok": 0.005 <= quality["foreground_fraction"] <= 0.60,
            "detail": f"{quality['foreground_fraction'] * 100:.2f}%",
        },
    ]
    passed = sum(1 for item in items if item["ok"])
    return {
        "score": int(round(100 * passed / len(items))),
        "passed": passed,
        "total": len(items),
        "items": items,
        "note": "启发式自检分，仅用于提示分割结果是否可用，不代表精度验收结论",
    }


def metrics_to_json(metrics: dict) -> str:
    return json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=False)


def format_metrics_lines(metrics: dict | None) -> list[tuple[str, str]]:
    """把指标压成"名称 / 数值"两列，供界面表格展示。"""
    if not metrics:
        return [("（尚未计算指标）", "")]
    rows: list[tuple[str, str]] = []
    image = metrics.get("image", {})
    quality = metrics.get("quality", {})
    self_check = metrics.get("self_check", {})
    rows.append(("影像尺寸 (Z,Y,X)", str(image.get("shape_zyx", ""))))
    rows.append(("体素间距 mm", str(image.get("spacing_mm", ""))))
    rows.append(
        ("前景体素占比", f"{quality.get('foreground_fraction', 0.0) * 100:.2f}%")
    )
    rows.append(
        (
            "质量自检分",
            f"{self_check.get('score', 0)} / 100"
            f"（{self_check.get('passed', 0)}/{self_check.get('total', 0)} 项通过）",
        )
    )
    # SSR-4.5 要求"每条参考带来源"：把来源写在界面上，而不只是 metrics.json 里
    rows.append(
        (
            "测量来源",
            "由分割标签体素 × spacing 直接计算（P5-lite）；"
            "上颌骨与牙槽管仅可视化，不作为精度承诺",
        )
    )
    for _key, entry in metrics.get("elements", {}).items():
        size = entry.get("size_mm", {})
        rows.append((f"{entry['name']} 体积 mm³", f"{entry['volume_mm3']}"))
        rows.append(
            (
                f"{entry['name']} 包围盒 mm",
                f"{size.get('x')} × {size.get('y')} × {size.get('z')}",
            )
        )
        if entry.get("components") is not None:
            rows.append((f"{entry['name']} 连通域数", str(entry["components"])))
    return rows
