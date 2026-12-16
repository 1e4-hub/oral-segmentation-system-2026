"""合成演示数据：不接触任何真实患者影像，供演示与自动化测试使用。

按接口约定 v2 与 tests/README.md 的要求，测试与演示一律用合成数据：
这里生成一个示意牙弓（拱形下颌骨/上颌骨 + 32 个独立牙位柱 + 左右牙槽管），
标签严格使用规范 36 类：1–32 各对应一个 FDI 牙位，33 上颌骨、34 下颌骨、
35 左牙槽管、36 右牙槽管；spacing 默认用训练一致的 0.30 mm。32 颗示意牙沿
同一牙弓排布，只用于覆盖标签空间与交互流程，**不是解剖形态精确的体模**。

.. warning::
   合成数据仅用于跑通流程与演示，**不得用它得出任何精度结论**；
   ``meta["data_origin"]`` 里写明了这一点。
"""

from __future__ import annotations

import os

import numpy as np

from .case_model import (
    CANAL_LEFT,
    CANAL_RIGHT,
    MANDIBLE,
    MAXILLA,
    TOOTH_LABELS,
    CaseModel,
)
from .metrics import compute_metrics

#: 演示病例代号（ASCII，接口文档 §4 要求）
DEMO_CASE_ID = "demo001"

#: 合成数据在影像与标签里的强度（HU 量级，仅作示意）
INTENSITY = {
    "air": -500.0,
    "soft_tissue": 60.0,
    "canal": 300.0,
    "maxilla": 900.0,
    "mandible": 1200.0,
    "teeth": 2400.0,
}


def _arch_profile(x: np.ndarray, x_center: float, arch_y0: float, curvature: float):
    """牙弓近似抛物线：y = y0 + k(x-xc)²，返回 (曲线高度, 一阶导)。"""
    curve = arch_y0 + curvature * (x - x_center) ** 2
    slope = 2.0 * curvature * (x - x_center)
    return curve, slope


def _arch_distance(x: np.ndarray, y: np.ndarray, x_center: float, arch_y0: float, curvature: float) -> np.ndarray:
    """点 (x, y) 到牙弓曲线的近似垂直距离（(ny, nx) 网格）。"""
    curve, slope = _arch_profile(x, x_center, arch_y0, curvature)
    vertical = np.abs(y[:, None] - curve[None, :])
    return vertical / np.sqrt(1.0 + slope[None, :] ** 2)


def make_synthetic_case(
    case_id: str = DEMO_CASE_ID,
    shape: tuple[int, int, int] = (72, 176, 176),
    spacing: tuple[float, float, float] = (0.3, 0.3, 0.3),
    seed: int = 20261214,
    with_metrics: bool = True,
) -> CaseModel:
    """构造一个带 5 类标签的合成病例。

    所有几何量按体数据的物理尺寸**按比例**定义；X 维需足以容纳 32 个不重叠的
    牙位列（默认及测试用小体数据均满足），返回包含全部 36 个前景标签的病例。
    """
    nz, ny, nx = (int(v) for v in shape)
    spacing = tuple(float(v) for v in spacing)
    rng = np.random.default_rng(seed)

    x = np.arange(nx, dtype=np.float32) * spacing[2]
    y = np.arange(ny, dtype=np.float32) * spacing[1]
    z = np.arange(nz, dtype=np.float32) * spacing[0]
    width_mm = float(x[-1]) if nx > 1 else float(spacing[2])
    height_mm = float(y[-1]) if ny > 1 else float(spacing[1])
    depth_mm = float(z[-1]) if nz > 1 else float(spacing[0])

    x_center = width_mm / 2.0
    arch_y0 = 0.15 * height_mm
    # 牙弓在 |x-xc| = 0.34*width 处抬升 0.25*height
    curvature = 0.25 * height_mm / max((0.34 * width_mm) ** 2, 1e-6)
    band_mm = max(0.07 * min(width_mm, height_mm), 0.9)
    canal_radius = max(0.023 * width_mm, 0.9)
    soft_mm = max(0.27 * width_mm, 5.0)

    dist = _arch_distance(x, y, x_center, arch_y0, curvature)  # (ny, nx)

    seg = np.zeros((nz, ny, nx), dtype=np.uint8)
    image = np.full((nz, ny, nx), INTENSITY["air"], dtype=np.float32)

    soft = (dist <= soft_mm) & (z[:, None, None] <= depth_mm)
    image[soft] = INTENSITY["soft_tissue"]

    arch_band = dist <= band_mm
    # 牙弓只铺到牙列跨度（0.34*width）；否则抛物线会一直延伸到体数据边缘，
    # 造成元素贴着边界、等值面必然开口（导出会被判"非水密"）。
    in_arch_span = np.abs(x - x_center) <= 0.34 * width_mm + 1e-6
    # 下颌骨：牙弓下段的骨体
    mandible = (
        (arch_band & in_arch_span[None, :])[None, :, :]
        & (z[:, None, None] >= 0.12 * depth_mm)
        & (z[:, None, None] <= 0.62 * depth_mm)
    )
    # 上颌骨：牙弓上段（合成数据里覆盖率 100%，与真实 ToothFairy2 的 37% 不同）；
    # 上界收在 0.97*depth，避免贴住体数据顶面而开口
    maxilla = (
        (arch_band & in_arch_span[None, :])[None, :, :]
        & (z[:, None, None] > 0.90 * depth_mm)
        & (z[:, None, None] <= 0.97 * depth_mm)
    )

    # 32 个独立示意牙位：把牙弓 X 跨度分成 32 段互不相交的矩形柱，每柱一个 FDI 标签。
    # 既保证 36 类全部出现、每个牙位为单一闭合体素块，又不贴体数据边界。
    arch_columns = np.flatnonzero(in_arch_span)
    if arch_columns.size < len(TOOTH_LABELS):
        raise ValueError(
            f"shape={shape} 的 X 向牙弓跨度仅 {arch_columns.size} 列，"
            "不足以生成 32 个互不重叠的示意牙位"
        )
    edges = np.floor(
        arch_columns[0]
        + np.arange(len(TOOTH_LABELS) + 1) * arch_columns.size / len(TOOTH_LABELS)
    ).astype(int)
    edges[-1] = int(arch_columns[-1]) + 1
    tooth_xy = np.zeros((ny, nx), dtype=np.uint8)
    half_rows = max(0, min(2, ny // 96))
    for slot, label in enumerate(TOOTH_LABELS):
        x_lo, x_hi = int(edges[slot]), int(edges[slot + 1])
        if x_hi <= x_lo:
            raise ValueError(f"shape={shape} 无法为牙位标签 {label} 分配独立 X 列")
        x_mid = float(x[(x_lo + x_hi - 1) // 2])
        curve_mid = arch_y0 + curvature * (x_mid - x_center) ** 2
        row_mid = int(round(curve_mid / spacing[1]))
        row_lo = max(1, row_mid - half_rows)
        row_hi = min(ny - 1, row_mid + half_rows + 1)
        tooth_xy[row_lo:row_hi, x_lo:x_hi] = int(label)

    teeth = (tooth_xy[None, :, :] > 0) & (z[:, None, None] > 0.62 * depth_mm) & (
        z[:, None, None] <= 0.90 * depth_mm
    )

    # 左右牙槽管：靠后牙区的细管
    canals = {}
    for offset, label in ((-0.27 * width_mm, CANAL_LEFT), (0.27 * width_mm, CANAL_RIGHT)):
        x_t = x_center + offset
        curve, _ = _arch_profile(np.asarray([x_t], dtype=np.float32), x_center, arch_y0, curvature)
        cx, cy = float(x_t), float(curve[0])
        tube = ((x[None, :] - cx) ** 2 + (y[:, None] - cy) ** 2) <= canal_radius**2
        canals[label] = (
            tube[None, :, :]
            & (z[:, None, None] >= 0.20 * depth_mm)
            & (z[:, None, None] <= 0.50 * depth_mm)
        )

    # 赋值顺序即优先级：下颌骨 → 逐牙标签 → 上颌骨 → 牙槽管（各目标 z 层不重叠）
    seg[mandible] = MANDIBLE
    image[mandible] = INTENSITY["mandible"]
    tooth_label_grid = np.broadcast_to(tooth_xy[None, :, :], seg.shape)
    seg[teeth] = tooth_label_grid[teeth]
    image[teeth] = INTENSITY["teeth"]
    seg[maxilla] = MAXILLA
    image[maxilla] = INTENSITY["maxilla"]
    for label, mask in canals.items():
        seg[mask] = label
        image[mask] = INTENSITY["canal"]

    noise = rng.normal(0.0, 12.0, size=image.shape).astype(np.float32)
    image = image + noise
    image[soft] += rng.normal(0.0, 25.0, size=int(np.count_nonzero(soft))).astype(np.float32)

    case = CaseModel(
        case_id=case_id,
        image=image,
        spacing=spacing,
        origin=(0.0, 0.0, 0.0),
        direction=tuple(float(v) for v in np.eye(3).ravel()),
        seg=seg,
        meta={
            "data_origin": "synthetic（合成演示数据，非真实病例，不得用于精度结论）",
            "label_scheme": "canonical36",
            "axis_order": "Z,Y,X",
            "spacing_order": "sz,sy,sx",
            "generator": "oral_segmentation.synthetic.make_synthetic_case",
            "geometry_mm": {
                "extent_x": round(width_mm, 3),
                "extent_y": round(height_mm, 3),
                "extent_z": round(depth_mm, 3),
                "arch_band_mm": round(band_mm, 3),
                "teeth_generated": len(TOOTH_LABELS),
                "tooth_rows_y": 2 * half_rows + 1,
                "canal_radius_mm": round(canal_radius, 3),
            },
            "intensity_reference": INTENSITY,
            "intensity": {
                "min": float(image.min()),
                "p01": float(np.percentile(image, 1)),
                "p50": float(np.percentile(image, 50)),
                "p99": float(np.percentile(image, 99)),
                "max": float(image.max()),
            },
            "warnings": [],
        },
        paths={},
    )
    case.validate()
    if with_metrics:
        case.metrics = compute_metrics(case, include_components=True)
    return case


def write_synthetic_case(
    out_dir: str,
    case_id: str = DEMO_CASE_ID,
    **kwargs,
) -> dict:
    """把合成病例写成 ``{case_id}_0000.nii.gz`` + ``{case_id}_seg.nii.gz``。

    走 :mod:`oral_segmentation.nifti`，因此目录含中文（例如本项目路径）也能正常写出。
    """
    from . import nifti

    case = make_synthetic_case(case_id=case_id, **kwargs)
    os.makedirs(out_dir, exist_ok=True)
    image_path = os.path.join(out_dir, f"{case.case_id}_0000.nii.gz")
    seg_path = os.path.join(out_dir, f"{case.case_id}_seg.nii.gz")

    affine = nifti.affine_from_geometry(case.spacing, case.origin, case.direction)
    nifti.write_volume(image_path, case.image, affine=affine, dtype=np.float32)
    nifti.write_volume(seg_path, case.seg, affine=affine, dtype=np.uint8)

    case.paths.update({"input": image_path, "seg_input": seg_path})
    case.meta["affine"] = [[float(v) for v in row] for row in affine]
    return {"case": case, "image_path": image_path, "seg_path": seg_path}
