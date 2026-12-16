"""P4 网格提取的测试：物理尺寸（mm、1:1）与轴序不能错。"""

from __future__ import annotations

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from oral_segmentation.extract import (  # noqa: E402
    build_element_meshes,
    mask_bounds,
    mask_to_mesh,
    mesh_stats,
)


def test_mask_bounds_is_empty_for_empty_mask():
    assert mask_bounds(np.zeros((5, 5, 5), dtype=bool)) is None


def test_mask_to_mesh_returns_none_instead_of_empty_array():
    assert mask_to_mesh(np.zeros((6, 6, 6), dtype=np.uint8), spacing=(1, 1, 1)) is None


def test_mesh_bounds_map_index_to_millimetres_with_correct_axis_order():
    """体素下标 → mm 的换算必须与 spacing=(sz, sy, sx) 一致。

    三个轴的间距与下标范围都不同，任何 x/y/z 互换都会让断言失败。
    """
    shape = (24, 32, 40)  # (Z, Y, X)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[10:16, 20:26, 4:10] = 1  # z:10–15, y:20–25, x:4–9

    spacing = (0.5, 0.6, 0.7)  # (sz, sy, sx)
    origin = (1.0, 2.0, 3.0)  # (ox, oy, oz)

    mesh = mask_to_mesh(mask, spacing=spacing, origin=origin)
    assert mesh is not None
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds

    # marching cubes 在 0/1 之间取 0.5 等值面 → 落在体素中心之间
    assert xmin == pytest.approx(origin[0] + (4 - 0.5) * spacing[2], abs=0.2)
    assert xmax == pytest.approx(origin[0] + (9 + 0.5) * spacing[2], abs=0.2)
    assert ymin == pytest.approx(origin[1] + (20 - 0.5) * spacing[1], abs=0.2)
    assert ymax == pytest.approx(origin[1] + (25 + 0.5) * spacing[1], abs=0.2)
    assert zmin == pytest.approx(origin[2] + (10 - 0.5) * spacing[0], abs=0.2)
    assert zmax == pytest.approx(origin[2] + (15 + 0.5) * spacing[0], abs=0.2)


def test_mesh_size_in_mm_is_one_to_one():
    shape = (20, 20, 20)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[5:15, 5:15, 5:15] = 1
    mesh = mask_to_mesh(mask, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    stats = mesh_stats(mesh)
    assert stats["size_mm"] == pytest.approx([10.0, 10.0, 10.0], abs=0.1)
    assert stats["triangles"] > 0


def test_build_element_meshes_skips_empty_labels():
    from oral_segmentation.synthetic import make_synthetic_case

    case = make_synthetic_case(case_id="case001", shape=(48, 96, 96), with_metrics=False)
    meshes = build_element_meshes(case.seg, case.spacing, case.origin)
    assert set(meshes) == set(range(1, 37))
    for mesh in meshes.values():
        assert mesh.n_points > 0 and mesh.n_cells > 0


def test_max_triangles_decimation_is_respected():
    shape = (32, 32, 32)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[4:28, 4:28, 4:28] = 1
    mesh = mask_to_mesh(mask, spacing=(0.3, 0.3, 0.3), max_triangles=500)
    assert mesh.n_cells <= 900  # 允许抽面后再三角化带来的一点误差
    assert mesh.n_points > 0


def test_synthetic_elements_are_closed_surfaces():
    """合成体模每个元素都必须是闭合曲面。

    贴着体数据边界元素会得到开口曲面，导出就会被判「非水密」——
    这是演示时最容易暴露的问题，所以固化成测试。
    """
    from oral_segmentation.exporter import check_mesh
    from oral_segmentation.synthetic import make_synthetic_case

    case = make_synthetic_case(case_id="case001", shape=(48, 96, 96), with_metrics=False)
    meshes = build_element_meshes(case.seg, case.spacing, case.origin)
    assert set(meshes) == set(range(1, 37))
    for label, mesh in meshes.items():
        report = check_mesh(mesh)
        assert report["watertight"], (
            label,
            f"open_edges={report['open_edges']}",
            f"non_manifold={report['non_manifold_edges']}",
        )
