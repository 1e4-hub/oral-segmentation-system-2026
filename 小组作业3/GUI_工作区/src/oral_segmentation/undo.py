"""P8 的画笔修正与撤销/重做（不依赖 Qt，可单独测试）。

做法与接口文档 §3 对齐：画笔只改 ``CaseModel.seg``，每次"一笔"记录成一条
:class:`MaskPatch`（只保存受影响矩形的前后像素，内存可控），
由 :class:`UndoStack` 提供撤销/重做（SSR-4.6 要求撤销 ≥20 步，默认保留 50 步）。

同时 :class:`MaskEditor` 会累计"掩膜补丁"清单，供活动 V20 人工修正掩膜回流到
P4（拾取/落盘）重算网格。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: 与三视图一致的轴号：0=Z（轴位）、1=Y（冠状位）、2=X（矢状位）
AXIS_Z, AXIS_Y, AXIS_X = 0, 1, 2


def plane_to_voxel(axis: int, index: int, row: int, col: int) -> tuple[int, int, int]:
    """把某轴切片上的 (row, col) 换算成体素下标 (z, y, x)。"""
    axis = int(axis)
    if axis == AXIS_Z:
        return int(index), int(row), int(col)
    if axis == AXIS_Y:
        return int(row), int(index), int(col)
    if axis == AXIS_X:
        return int(row), int(col), int(index)
    raise ValueError(f"axis 只能是 0/1/2，当前为 {axis}")


def take_plane(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    """取切片（返回视图，调用方自行 copy）。"""
    axis = int(axis)
    if axis == AXIS_Z:
        return volume[index, :, :]
    if axis == AXIS_Y:
        return volume[:, index, :]
    if axis == AXIS_X:
        return volume[:, :, index]
    raise ValueError(f"axis 只能是 0/1/2，当前为 {axis}")


def plane_shape(volume: np.ndarray, axis: int) -> tuple[int, int]:
    """某轴切片的 (rows, cols)。"""
    shape = volume.shape
    if axis == AXIS_Z:
        return int(shape[1]), int(shape[2])
    if axis == AXIS_Y:
        return int(shape[0]), int(shape[2])
    if axis == AXIS_X:
        return int(shape[0]), int(shape[1])
    raise ValueError(f"axis 只能是 0/1/2，当前为 {axis}")


def stamp_disk(
    plane: np.ndarray,
    center: tuple[int, int],
    radius: int,
    value: int,
) -> None:
    """在二维切片上盖一个圆形笔刷（原地修改）。"""
    rows, cols = plane.shape[:2]
    row0, col0 = int(center[0]), int(center[1])
    radius = max(1, int(radius))
    r_min, r_max = max(0, row0 - radius), min(rows - 1, row0 + radius)
    c_min, c_max = max(0, col0 - radius), min(cols - 1, col0 + radius)
    if r_min > r_max or c_min > c_max:
        return
    rr = np.arange(r_min, r_max + 1)
    cc = np.arange(c_min, c_max + 1)
    grid_r, grid_c = np.meshgrid(rr, cc, indexing="ij")
    inside = (grid_r - row0) ** 2 + (grid_c - col0) ** 2 <= radius * radius
    patch = plane[r_min : r_max + 1, c_min : c_max + 1]
    patched = np.where(inside, np.asarray(value, dtype=patch.dtype), patch)
    patch[...] = patched


@dataclass
class MaskPatch:
    """一次笔画造成的切片差异（只保存受影响矩形）。"""

    axis: int
    index: int
    label: int
    row0: int
    col0: int
    before: np.ndarray
    after: np.ndarray
    kind: str = "brush"

    @property
    def n_changed(self) -> int:
        return int(np.count_nonzero(self.before != self.after))

    @property
    def nbytes(self) -> int:
        return int(self.before.nbytes + self.after.nbytes)

    def apply(self, seg: np.ndarray, use_after: bool = True) -> None:
        """把 after（或 before）写回体数据。"""
        source = self.after if use_after else self.before
        rows = slice(self.row0, self.row0 + self.before.shape[0])
        cols = slice(self.col0, self.col0 + self.before.shape[1])
        if self.axis == AXIS_Z:
            seg[self.index, rows, cols] = source
        elif self.axis == AXIS_Y:
            seg[rows, self.index, cols] = source
        elif self.axis == AXIS_X:
            seg[rows, cols, self.index] = source
        else:  # pragma: no cover - 由构造方保证
            raise ValueError(f"axis 只能是 0/1/2，当前为 {self.axis}")

    def describe(self) -> dict:
        return {
            "axis": self.axis,
            "index": self.index,
            "label": self.label,
            "kind": self.kind,
            "changed_voxels": self.n_changed,
            "bbox": [self.row0, self.col0, self.before.shape[0], self.before.shape[1]],
        }


class UndoStack:
    """定长撤销栈（默认 50 步，满足 SSR-4.6 的 ≥20 步）。"""

    def __init__(self, limit: int = 50) -> None:
        if limit < 20:
            raise ValueError("撤销栈至少保留 20 步（SSR-4.6）")
        self.limit = int(limit)
        self._done: list[MaskPatch] = []
        self._undone: list[MaskPatch] = []

    # -- 状态 -----------------------------------------------------------
    @property
    def can_undo(self) -> bool:
        return bool(self._done)

    @property
    def can_redo(self) -> bool:
        return bool(self._undone)

    @property
    def depth(self) -> int:
        return len(self._done)

    @property
    def redo_depth(self) -> int:
        return len(self._undone)

    # -- 操作 -----------------------------------------------------------
    def push(self, patch: MaskPatch) -> MaskPatch:
        """记录一笔已生效的修改（新修改会清空重做分支）。"""
        self._done.append(patch)
        self._undone.clear()
        while len(self._done) > self.limit:
            self._done.pop(0)
        return patch

    def undo(self, seg: np.ndarray) -> MaskPatch | None:
        if not self._done:
            return None
        patch = self._done.pop()
        patch.apply(seg, use_after=False)
        self._undone.append(patch)
        return patch

    def redo(self, seg: np.ndarray) -> MaskPatch | None:
        if not self._undone:
            return None
        patch = self._undone.pop()
        patch.apply(seg, use_after=True)
        self._done.append(patch)
        return patch

    def clear(self) -> None:
        self._done.clear()
        self._undone.clear()


class MaskEditor:
    """画笔/橡皮修正器：唯一允许写 ``case.seg`` 的地方。"""

    def __init__(self, case, limit: int = 50) -> None:
        self.case = case
        self.stack = UndoStack(limit=limit)
        #: seg 的版本号，网格缓存据此判断是否过期
        self.version = 0
        #: 本次会话累计的掩膜补丁（P8 输出，供 V20 回流 P4）
        self.patches: list[MaskPatch] = []

    # -- 属性 -----------------------------------------------------------
    @property
    def can_undo(self) -> bool:
        return self.stack.can_undo

    @property
    def can_redo(self) -> bool:
        return self.stack.can_redo

    @property
    def undo_depth(self) -> int:
        return self.stack.depth

    # -- 笔画 -----------------------------------------------------------
    def commit_plane_stroke(
        self,
        axis: int,
        index: int,
        before_plane: np.ndarray,
        after_plane: np.ndarray,
        label: int,
        kind: str = "brush",
    ) -> MaskPatch | None:
        """提交"一笔"：调用方给出该切片修改前/后的二维数组。

        返回 ``None`` 表示这一笔没有任何改变（不进入撤销栈）。
        """
        before = np.asarray(before_plane)
        after = np.asarray(after_plane)
        if before.shape != after.shape:
            raise ValueError("笔画前后切片形状不一致")
        changed = before != after
        if not np.any(changed):
            return None
        rows = np.flatnonzero(np.any(changed, axis=1))
        cols = np.flatnonzero(np.any(changed, axis=0))
        row0, row1 = int(rows[0]), int(rows[-1]) + 1
        col0, col1 = int(cols[0]), int(cols[-1]) + 1
        patch = MaskPatch(
            axis=int(axis),
            index=int(index),
            label=int(label),
            row0=row0,
            col0=col0,
            before=np.array(before[row0:row1, col0:col1], copy=True),
            after=np.array(after[row0:row1, col0:col1], copy=True),
            kind=str(kind),
        )
        patch.apply(self.case.seg, use_after=True)
        self.stack.push(patch)
        self.patches.append(patch)
        self.version += 1
        return patch

    def paint(
        self,
        axis: int,
        index: int,
        centers: list[tuple[int, int]],
        radius: int,
        label: int,
        kind: str = "brush",
    ) -> MaskPatch | None:
        """一次调用直接完成一笔（供测试与非 GUI 调用）。"""
        if not centers:
            return None
        before = np.array(take_plane(self.case.seg, axis, index), copy=True)
        after = before.copy()
        for center in centers:
            stamp_disk(after, center, radius, label)
        return self.commit_plane_stroke(axis, index, before, after, label, kind=kind)

    def undo(self) -> MaskPatch | None:
        patch = self.stack.undo(self.case.seg)
        if patch is not None:
            self.version += 1
        return patch

    def redo(self) -> MaskPatch | None:
        patch = self.stack.redo(self.case.seg)
        if patch is not None:
            self.version += 1
        return patch

    # -- 掩膜补丁清单 ---------------------------------------------------
    def patch_manifest(self) -> list[dict]:
        """可 JSON 序列化的补丁清单（记录来源与位置，体积很小）。"""
        return [patch.describe() for patch in self.patches]

    def clear_patches(self) -> None:
        self.patches.clear()
