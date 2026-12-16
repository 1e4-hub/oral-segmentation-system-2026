"""P4-lite：按标签提取等值面网格（VTK marching cubes，单位 mm、比例 1:1）。

接口文档 §3 的 ``P4 extract.py`` 负责"按标签提取结构，登记生成路径到 paths"；
原型内先实现网格提取这一段，落盘由 P6（``exporter.py``）完成。

实现要点
--------
* 掩膜数组为 ``(Z, Y, X)``；VTK 的体素编号是 **x 变化最快**，所以按 C 序（默认）
  展平即对应 VTK 的点顺序，``(i, j, k)`` 的物理坐标 = ``origin + (x*sx, y*sy, z*sz)``；
* ``spacing`` 用 mm，``origin`` 原样传入，导出网格即为 1:1 毫米坐标；
* 裁剪包围盒时**必须向外留一圈背景**（``pad=1``）：紧贴前景裁剪会让方块内部没有
  0/1 交界，marching cubes 直接返回空网格（这是实际踩过的坑）；
* 只在掩膜包围盒内做等值面化，避免对整个体数据做无用的 marching cubes。
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

try:  # pragma: no cover - 依赖缺失时给出可读提示
    import pyvista as pv
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("网格提取需要 pyvista：请先 pip install -r requirements.txt") from exc

from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonCore import VTK_FLOAT
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersCore import vtkMarchingCubes

from .case_model import BACKGROUND, element_key


def mask_bounds(mask: np.ndarray, pad: int = 0) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    """掩膜非零体素的包围盒（下界含、上界不含，顺序 (z, y, x)）。

    ``pad`` 向外扩若干体素（并夹在体数据范围内）：等值面化必须保留一圈背景，
    否则裁剪到紧贴前景的方块内部没有任何 0/1 交界，marching cubes 会返回空结果。
    """
    index = np.argwhere(mask)
    if index.size == 0:
        return None
    shape = np.asarray(mask.shape)
    lower = np.maximum(index.min(axis=0) - int(pad), 0)
    upper = np.minimum(index.max(axis=0) + 1 + int(pad), shape)
    return tuple(int(v) for v in lower), tuple(int(v) for v in upper)  # type: ignore[return-value]


def mask_to_mesh(
    mask: np.ndarray,
    spacing: tuple,
    origin: tuple | None = None,
    max_triangles: int | None = None,
    field_value: float = 0.5,
) -> "pv.PolyData | None":
    """二值掩膜 → 三角网格（mm）。

    返回 ``None`` 表示该标签没有体素，而不是"空数组伪装成功"。
    """
    if mask is None:
        return None
    mask = np.asarray(mask)
    if mask.ndim != 3:
        raise ValueError(f"掩膜必须是三维数组，当前 ndim={mask.ndim}")
    bounds = mask_bounds(mask, pad=1)
    if bounds is None:
        return None
    lower, upper = bounds
    sub = np.asarray(mask[lower[0] : upper[0], lower[1] : upper[1], lower[2] : upper[2]])
    nz, ny, nx = sub.shape

    spacing = tuple(float(v) for v in spacing)
    origin = tuple(float(v) for v in (origin or (0.0, 0.0, 0.0)))
    # 裁剪后的子块原点：沿 (x, y, z) 方向平移
    sub_origin = (
        origin[0] + lower[2] * spacing[2],
        origin[1] + lower[1] * spacing[1],
        origin[2] + lower[0] * spacing[0],
    )

    image = vtkImageData()
    image.SetDimensions(nx, ny, nz)
    image.SetSpacing(spacing[2], spacing[1], spacing[0])
    image.SetOrigin(*sub_origin)
    # VTK 的体素编号是 x 变化最快 → 用 C 序（默认）展平 (Z, Y, X) 数组
    scalars = numpy_to_vtk(
        np.ascontiguousarray(sub, dtype=np.float32).ravel(order="C"),
        deep=1,
        array_type=VTK_FLOAT,
    )
    scalars.SetName("mask")
    image.GetPointData().SetScalars(scalars)

    contour = vtkMarchingCubes()
    contour.SetInputData(image)
    contour.SetNumberOfContours(1)
    contour.SetValue(0, float(field_value))
    contour.ComputeNormalsOn()
    contour.ComputeGradientsOff()
    contour.ComputeScalarsOff()
    contour.Update()

    output = contour.GetOutput()
    if output.GetNumberOfPoints() == 0:
        return None

    mesh = pv.wrap(output).copy()
    mesh = mesh.triangulate()
    mesh = mesh.clean()  # 合并重复点，减面
    if max_triangles is not None and mesh.n_cells > int(max_triangles):
        mesh = mesh.decimate(target_reduction=1.0 - float(max_triangles) / mesh.n_cells)
        mesh = mesh.triangulate()
    mesh.field_data.pop("mask", None)
    return mesh


def build_element_meshes(
    seg: np.ndarray,
    spacing: tuple,
    origin: tuple | None = None,
    labels: Iterable[int] | None = None,
    max_triangles: int | None = 1_500_000,
) -> dict[int, "pv.PolyData"]:
    """按标签提取网格；无体素的标签不出现在结果里。"""
    if seg is None:
        return {}
    seg = np.asarray(seg)
    values = (
        [int(v) for v in labels]
        if labels is not None
        else [int(v) for v in np.unique(seg) if int(v) != BACKGROUND]
    )
    meshes: dict[int, "pv.PolyData"] = {}
    for value in values:
        if value == BACKGROUND:
            continue
        mesh = mask_to_mesh(
            seg == value, spacing=spacing, origin=origin, max_triangles=max_triangles
        )
        if mesh is not None:
            meshes[value] = mesh
    return meshes


def mesh_key(value: int) -> str:
    """网格在 ``paths`` 里的登记名（沿用元素导出名）。"""
    return element_key(value)


def mesh_stats(mesh: "pv.PolyData") -> dict:
    """网格的客观统计量（网格检查与界面展示共用）。"""
    if mesh is None:
        return {"points": 0, "triangles": 0, "bounds_mm": None}
    bounds = [float(v) for v in mesh.bounds]
    return {
        "points": int(mesh.n_points),
        "triangles": int(mesh.n_cells),
        "bounds_mm": bounds,
        "size_mm": [bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]],
    }
