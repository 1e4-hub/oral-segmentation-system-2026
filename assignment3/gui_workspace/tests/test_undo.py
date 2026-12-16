"""画笔修正与撤销/重做的测试（SSR-4.6 要求撤销 ≥20 步）。"""

from __future__ import annotations

import numpy as np
import pytest

from oral_segmentation.case_model import MANDIBLE, TOOTH_LABELS, CaseModel
from oral_segmentation.undo import (
    AXIS_X,
    AXIS_Y,
    AXIS_Z,
    MaskEditor,
    UndoStack,
    plane_shape,
    plane_to_voxel,
    stamp_disk,
    take_plane,
)

TEETH = TOOTH_LABELS[0]  # v2：单个 FDI 牙位标签（1 = FDI 11），不再是合并类


def make_case(shape=(10, 12, 14)):
    image = np.zeros(shape, dtype=np.float32)
    seg = np.zeros(shape, dtype=np.uint8)
    seg[3:7, 4:9, 5:11] = MANDIBLE
    return CaseModel(
        case_id="case001",
        image=image,
        spacing=(0.3, 0.3, 0.3),
        origin=(0.0, 0.0, 0.0),
        direction=tuple(float(v) for v in np.eye(3).ravel()),
        seg=seg,
        paths={},
    )


@pytest.mark.parametrize(
    "axis,index,row,col,expected",
    [
        (AXIS_Z, 5, 7, 9, (5, 7, 9)),
        (AXIS_Y, 7, 5, 9, (5, 7, 9)),
        (AXIS_X, 9, 5, 7, (5, 7, 9)),
    ],
)
def test_plane_to_voxel_axis_mapping(axis, index, row, col, expected):
    assert plane_to_voxel(axis, index, row, col) == expected


@pytest.mark.parametrize(
    "axis,expected",
    [(AXIS_Z, (12, 14)), (AXIS_Y, (10, 14)), (AXIS_X, (10, 12))],
)
def test_plane_shape_matches_axis(axis, expected):
    seg = np.zeros((10, 12, 14), dtype=np.uint8)
    assert plane_shape(seg, axis) == expected


def test_take_plane_is_a_view_of_the_same_volume():
    volume = np.zeros((4, 5, 6), dtype=np.uint8)
    plane = take_plane(volume, AXIS_X, 2)
    plane[:] = 7
    assert np.all(volume[:, :, 2] == 7)


def test_stamp_disk_paints_a_round_region():
    plane = np.zeros((21, 21), dtype=np.uint8)
    stamp_disk(plane, (10, 10), 3, TEETH)
    assert plane[10, 10] == TEETH
    assert plane[10, 14] == 0
    assert np.count_nonzero(plane) == 29  # 半径 3 的离散圆盘


def test_stamp_disk_clips_at_border_without_crashing():
    plane = np.zeros((5, 5), dtype=np.uint8)
    stamp_disk(plane, (0, 0), 4, TEETH)
    assert plane[0, 0] == TEETH


def test_paint_creates_patch_and_changes_seg():
    case = make_case()
    editor = MaskEditor(case)
    patch = editor.paint(AXIS_Z, 5, [(5, 6)], radius=2, label=TEETH)
    assert patch is not None
    assert patch.n_changed > 0
    assert np.any(case.seg == TEETH)
    assert editor.patch_manifest()[0]["label"] == TEETH


def test_paint_with_no_change_returns_none():
    case = make_case()
    editor = MaskEditor(case)
    # 只往背景画"背景"，等于没有改动
    patch = editor.paint(AXIS_Z, 0, [(0, 0)], radius=1, label=0)
    assert patch is None
    assert editor.undo_depth == 0


def test_undo_and_redo_restore_exact_voxels():
    case = make_case()
    editor = MaskEditor(case)
    original = case.seg.copy()
    editor.paint(AXIS_Z, 5, [(5, 6)], radius=2, label=TEETH)
    changed = case.seg.copy()
    assert not np.array_equal(changed, original)

    assert editor.undo() is not None
    assert np.array_equal(case.seg, original)
    assert editor.redo() is not None
    assert np.array_equal(case.seg, changed)


def test_undo_stack_keeps_at_least_20_steps():
    case = make_case(shape=(10, 12, 60))
    editor = MaskEditor(case, limit=50)
    # 每一笔都往"新的列"上涂，保证每次都有实际改动
    for index in range(25):
        editor.paint(AXIS_Z, 5, [(3, 2 + index)], radius=1, label=TEETH)
    assert editor.undo_depth == 25
    for _ in range(25):
        editor.undo()
    assert editor.undo_depth == 0
    assert not editor.can_undo
    assert editor.can_redo


def test_undo_stack_limit_drops_oldest_patch():
    case = make_case(shape=(10, 12, 60))
    editor = MaskEditor(case, limit=20)
    for index in range(30):
        editor.paint(AXIS_Z, 5, [(3, 2 + index)], radius=1, label=TEETH)
    assert editor.undo_depth == 20
    # 最旧的 10 笔已被丢弃：撤销到底后仍保留最后一笔的效果
    for _ in range(20):
        editor.undo()
    assert not editor.can_undo
    assert np.any(case.seg == TEETH)


def test_new_stroke_clears_redo_branch():
    case = make_case()
    editor = MaskEditor(case)
    editor.paint(AXIS_Z, 5, [(5, 6)], radius=1, label=TEETH)
    editor.undo()
    assert editor.can_redo
    editor.paint(AXIS_Z, 5, [(6, 6)], radius=1, label=TEETH)
    assert not editor.can_redo


def test_undo_stack_touches_only_the_target_label_region():
    case = make_case()
    editor = MaskEditor(case)
    before = case.seg.copy()
    editor.paint(AXIS_Y, 6, [(5, 8)], radius=2, label=TEETH)
    # 被修改的体素必须落在该切片上
    diff = np.argwhere(case.seg != before)
    assert diff.size > 0
    assert set(int(v) for v in diff[:, 1]) == {6}


def test_editor_version_bumps_on_every_change():
    case = make_case()
    editor = MaskEditor(case)
    start = editor.version
    editor.paint(AXIS_Z, 5, [(5, 6)], radius=1, label=TEETH)
    assert editor.version == start + 1
    editor.undo()
    assert editor.version == start + 2
    editor.redo()
    assert editor.version == start + 3
