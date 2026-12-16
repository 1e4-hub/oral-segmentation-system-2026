"""P7 三视图切片视图：轴向/冠状/矢状切片、翻页、标签叠加、画笔修正。

交互约定
--------
* **滚轮**上/下翻页，**Ctrl+滚轮**缩放，"**Shift+滚轮**"调窗宽窗位；
* **浏览模式**左键点击设置十字线（三视图联动）；**画笔/橡皮模式**左键拖动改标签；
* 右键或中键拖动平移；方向键/PageUp/PageDown 翻页；
* 每一笔在松开左键时提交为一个撤销步骤（SSR-4.6 要求 ≥20 步）。

标签叠加的显隐直接读取 ``CaseModel.selection``：取消勾选只是不画这一层，
不改数据，因此取消/勾选在 36 个元素规模下仍是即时响应（SSR-4.1 ≤200 ms）。
"""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..case_model import BACKGROUND, label_color, label_name
from ..undo import (
    AXIS_X,
    AXIS_Y,
    AXIS_Z,
    plane_shape,
    plane_to_voxel,
    stamp_disk,
    take_plane,
)

AXIS_TITLES = {
    AXIS_Z: "轴位 Axial · Z",
    AXIS_Y: "冠状位 Coronal · Y",
    AXIS_X: "矢状位 Sagittal · X",
}
MODE_NAVIGATE = "navigate"
MODE_BRUSH = "brush"
MODE_ERASE = "erase"


def spacing_rc(spacing: tuple, axis: int) -> tuple[float, float]:
    """切片平面上 (行方向 mm, 列方向 mm)。"""
    if axis == AXIS_Z:
        return float(spacing[1]), float(spacing[2])
    if axis == AXIS_Y:
        return float(spacing[0]), float(spacing[2])
    return float(spacing[0]), float(spacing[1])


class SliceCanvas(QtWidgets.QWidget):
    """单个切片的绘制与交互。"""

    indexChanged = QtCore.Signal(int)
    sliceStep = QtCore.Signal(int)
    crosshairMoved = QtCore.Signal(int, int)
    strokeFinished = QtCore.Signal()
    statusMessage = QtCore.Signal(str)

    MARGIN = 6

    def __init__(self, axis: int, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(220, 180)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.axis = int(axis)
        self.session = None
        self.index = 0
        self.lo = 0.0
        self.hi = 1.0
        self.mode = MODE_NAVIGATE
        self.brush_radius = 4
        self.brush_label = 1
        self.editable = True
        self.show_crosshair = True
        self.crosshair = None  # (row, col)（平面内坐标）
        self.cursor_pos = None  # (row, col)
        self.zoom = 1.0
        self.pan = QtCore.QPointF(0.0, 0.0)

        self._painting = False
        self._before: np.ndarray | None = None
        self._working: np.ndarray | None = None
        self._last_point: tuple[int, int] | None = None
        self._panning = False
        self._pan_origin = QtCore.QPointF(0.0, 0.0)

        self._base_key = None
        self._base_image: QtGui.QImage | None = None
        self._base_buffer: bytes | None = None
        self._overlay_key = None
        self._overlay_image: QtGui.QImage | None = None
        self._overlay_buffer: bytes | None = None

    # ------------------------------------------------------------------
    # 状态
    # ------------------------------------------------------------------
    def set_session(self, session) -> None:
        self.session = session
        self.zoom = 1.0
        self.pan = QtCore.QPointF(0.0, 0.0)
        self.index = self.slice_count() // 2 if self.slice_count() else 0
        rows, cols = self._plane_shape()
        self.crosshair = (rows // 2, cols // 2) if rows and cols else None
        self._reset_window_level()
        self._invalidate_cache()
        self.indexChanged.emit(self.index)
        self.update()

    def slice_count(self) -> int:
        if self.session is None:
            return 0
        return int(self.session.case.shape[self.axis])

    def set_index(self, index: int) -> None:
        count = self.slice_count()
        if count == 0:
            return
        index = int(max(0, min(count - 1, index)))
        if index == self.index:
            return
        self.index = index
        if self._painting:  # 翻页时先提交当前笔画，避免丢笔画
            self._finish_stroke()
        self._invalidate_cache()
        self.indexChanged.emit(self.index)
        self.update()

    def step_index(self, delta: int) -> None:
        self.set_index(self.index + int(delta))

    def set_window_level(self, lo: float, hi: float) -> None:
        if hi <= lo:
            hi = lo + 1.0
        self.lo, self.hi = float(lo), float(hi)
        self._base_key = None
        self.update()

    def reset_window_level(self) -> None:
        self._reset_window_level()
        self.update()

    def _reset_window_level(self) -> None:
        case = None if self.session is None else self.session.case
        intensity = (case.meta.get("intensity") if case else None) or {}
        self.lo = float(intensity.get("p01", float(np.min(case.image)) if case else 0.0))
        self.hi = float(intensity.get("p99", float(np.max(case.image)) if case else 1.0))
        if self.hi <= self.lo:
            self.hi = self.lo + 1.0
        self._base_key = None

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.setCursor(
            QtCore.Qt.CursorShape.CrossCursor
            if mode != MODE_NAVIGATE
            else QtCore.Qt.CursorShape.ArrowCursor
        )
        self.update()

    def set_brush(self, radius: int, label: int) -> None:
        self.brush_radius = max(1, int(radius))
        self.brush_label = int(label)
        self.update()

    def set_editable(self, editable: bool) -> None:
        """后台任务期间禁止改标签，避免网格缓存与标签版本不一致。"""
        self.editable = bool(editable)
        if not self.editable:
            self._cancel_stroke()
        self.update()

    def set_crosshair_plane(self, row: int, col: int) -> None:
        rows, cols = self._plane_shape()
        if not rows or not cols:
            return
        self.crosshair = (
            int(max(0, min(rows - 1, row))),
            int(max(0, min(cols - 1, col))),
        )
        self.update()

    def panel_position_mm(self) -> float:
        """当前切片的物理位置（mm）。"""
        if self.session is None:
            return 0.0
        origin = self.session.case.origin or (0.0, 0.0, 0.0)
        spacing = self.session.case.spacing
        return float(origin[self.axis] + self.index * spacing[self.axis])

    def _plane_shape(self) -> tuple[int, int]:
        if self.session is None:
            return (0, 0)
        volume = self.session.case.seg if self.session.case.has_seg else self.session.case.image
        return plane_shape(volume, self.axis)

    def _invalidate_cache(self) -> None:
        self._base_key = None
        self._overlay_key = None

    # ------------------------------------------------------------------
    # 图像
    # ------------------------------------------------------------------
    def _plane_array(self) -> np.ndarray | None:
        if self.session is None:
            return None
        return take_plane(self.session.case.image, self.axis, self.index)

    def _display_seg_plane(self) -> np.ndarray | None:
        if self.session is None or not self.session.case.has_seg:
            return None
        if self._working is not None:
            return self._working
        return take_plane(self.session.case.seg, self.axis, self.index)

    def _ensure_base_image(self) -> QtGui.QImage | None:
        plane = self._plane_array()
        if plane is None:
            return None
        key = (self.index, round(self.lo, 3), round(self.hi, 3), plane.shape)
        if self._base_image is not None and self._base_key == key:
            return self._base_image
        scaled = (plane.astype(np.float32) - self.lo) / (self.hi - self.lo)
        gray = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
        gray = np.ascontiguousarray(gray)
        self._base_buffer = gray.tobytes()
        image = QtGui.QImage(
            self._base_buffer,
            gray.shape[1],
            gray.shape[0],
            gray.shape[1],
            QtGui.QImage.Format.Format_Grayscale8,
        )
        self._base_image = image
        self._base_key = key
        return image

    def _ensure_overlay_image(self) -> QtGui.QImage | None:
        if self.session is None or not self.session.case.has_seg:
            return None
        case = self.session.case
        visible = tuple(
            sorted(
                value
                for value in self.session.element_values()
                if case.is_label_visible(value) or value == self.brush_label
            )
        )
        if self._working is not None:
            plane = self._working
            key = (self.index, visible, "work", int(plane.sum()))
        else:
            plane = take_plane(case.seg, self.axis, self.index)
            key = (self.index, visible, "seg", self.session.editor.version)
        if self._overlay_image is not None and self._overlay_key == key:
            return self._overlay_image

        rows, cols = plane.shape
        rgba = np.zeros((rows, cols, 4), dtype=np.uint8)
        # 忽略"仅可视化"类别的颜色弱化：保持颜色一致，靠元素树与提示标注边界
        for value in visible:
            mask = plane == value
            if not np.any(mask):
                continue
            rgba[mask, 0] = label_color(value)[0]
            rgba[mask, 1] = label_color(value)[1]
            rgba[mask, 2] = label_color(value)[2]
            rgba[mask, 3] = 255 if value == self.brush_label else 190
        rgba = np.ascontiguousarray(rgba)
        self._overlay_buffer = rgba.tobytes()
        image = QtGui.QImage(
            self._overlay_buffer,
            cols,
            rows,
            cols * 4,
            QtGui.QImage.Format.Format_RGBA8888,
        )
        self._overlay_image = image
        self._overlay_key = key
        return image

    def _target_rect(self) -> QtCore.QRectF:
        rows, cols = self._plane_shape()
        if rows == 0 or cols == 0:
            return QtCore.QRectF()
        row_mm, col_mm = spacing_rc(self.session.case.spacing, self.axis)
        width_mm = cols * col_mm
        height_mm = rows * row_mm
        available = QtCore.QRectF(self.rect()).adjusted(
            self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN
        )
        scale = min(available.width() / width_mm, available.height() / height_mm)
        scale *= self.zoom
        width = width_mm * scale
        height = height_mm * scale
        center = available.center() + self.pan
        return QtCore.QRectF(
            center.x() - width / 2.0, center.y() - height / 2.0, width, height
        )

    def _plane_to_widget(self, row: float, col: float, target: QtCore.QRectF) -> QtCore.QPointF:
        rows, cols = self._plane_shape()
        x = target.left() + (col + 0.5) * target.width() / max(1, cols)
        y = target.top() + (row + 0.5) * target.height() / max(1, rows)
        return QtCore.QPointF(x, y)

    def _widget_to_plane(self, pos: QtCore.QPointF, target: QtCore.QRectF):
        rows, cols = self._plane_shape()
        if target.isEmpty() or rows == 0 or cols == 0:
            return None
        col = int(np.floor((pos.x() - target.left()) / target.width() * cols))
        row = int(np.floor((pos.y() - target.top()) / target.height() * rows))
        if 0 <= row < rows and 0 <= col < cols:
            return (row, col)
        return None

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802 (Qt 命名)
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(16, 16, 18))
        if self.session is None:
            painter.setPen(QtGui.QColor(210, 210, 210))
            painter.drawText(
                self.rect(),
                QtCore.Qt.AlignmentFlag.AlignCenter,
                "尚未载入病例\n（文件菜单 → 打开病例文件夹 / 载入合成演示数据）",
            )
            return

        target = self._target_rect()
        base = self._ensure_base_image()
        overlay = self._ensure_overlay_image()
        if base is not None and not target.isEmpty():
            painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawImage(target, base)
            if overlay is not None:
                painter.drawImage(target, overlay)

            # 十字线（另外两个视图的当前位置）
            if self.show_crosshair and self.crosshair is not None:
                row, col = self.crosshair
                pen = QtGui.QPen(QtGui.QColor(120, 220, 255, 200))
                pen.setWidthF(1.2)
                painter.setPen(pen)
                center = self._plane_to_widget(row, col, target)
                painter.drawLine(
                    QtCore.QPointF(target.left(), center.y()),
                    QtCore.QPointF(target.right(), center.y()),
                )
                painter.drawLine(
                    QtCore.QPointF(center.x(), target.top()),
                    QtCore.QPointF(center.x(), target.bottom()),
                )

            # 画笔光标
            if self.mode != MODE_NAVIGATE and self.cursor_pos is not None:
                rows, cols = self._plane_shape()
                radius_px = self.brush_radius * target.width() / max(1, cols)
                center = self._plane_to_widget(*self.cursor_pos, target)
                color = label_color(self.brush_label)
                pen = QtGui.QPen(QtGui.QColor(*color, 230))
                pen.setWidthF(1.4)
                painter.setPen(pen)
                painter.drawEllipse(center, radius_px, radius_px)

        # 左上角文字：轴名 + 切片 + 物理位置
        info = (
            f"{AXIS_TITLES[self.axis]}　切片 {self.index + 1}/{max(1, self.slice_count())}"
            f"　位置 {self.panel_position_mm():.2f} mm"
        )
        painter.setPen(QtGui.QColor(235, 235, 235))
        painter.drawText(8, 16, info)

        if self.mode != MODE_NAVIGATE:
            painter.setPen(QtGui.QColor(255, 210, 120))
            action = "橡皮（擦回背景）" if self.mode == MODE_ERASE else f"画笔 → {label_name(self.brush_label)}"
            text = f"{action}　半径 {self.brush_radius} 体素"
            if not self.editable:
                text += "　（后台任务进行中，暂不可涂改）"
            painter.drawText(8, self.height() - 8, text)

    # ------------------------------------------------------------------
    # 交互
    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self.session is None:
            return
        target = self._target_rect()
        point = self._widget_to_plane(event.position(), target)
        if event.button() == QtCore.Qt.MouseButton.RightButton or event.button() == QtCore.Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_origin = event.position() - self.pan
            return
        if event.button() != QtCore.Qt.MouseButton.LeftButton or point is None:
            return
        if self.mode == MODE_NAVIGATE or not self.session.case.has_seg or not self.editable:
            self.crosshair = point
            self.crosshairMoved.emit(point[0], point[1])
            self.update()
            return
        # 开始一笔
        plane = np.array(take_plane(self.session.case.seg, self.axis, self.index), copy=True)
        self._before = plane
        self._working = plane.copy()
        self._painting = True
        self._last_point = point
        value = BACKGROUND if self.mode == MODE_ERASE else self.brush_label
        stamp_disk(self._working, point, self.brush_radius, value)
        self._overlay_key = None
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.session is None:
            return
        if self._panning:
            self.pan = event.position() - self._pan_origin
            self.update()
            return
        target = self._target_rect()
        point = self._widget_to_plane(event.position(), target)
        self.cursor_pos = point
        if self._painting and point is not None and self._working is not None:
            value = BACKGROUND if self.mode == MODE_ERASE else self.brush_label
            self._stamp_line(self._last_point, point, value)
            self._last_point = point
            self._overlay_key = None
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._panning and event.button() in (
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.MouseButton.MiddleButton,
        ):
            self._panning = False
            return
        if self._painting and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._finish_stroke()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.cursor_pos = None
        self.update()

    def wheelEvent(self, event) -> None:  # noqa: N802
        if self.session is None:
            return
        delta = event.angleDelta().y()
        modifiers = event.modifiers()
        if modifiers & QtCore.Qt.KeyboardModifier.ControlModifier:
            factor = 1.15 if delta > 0 else 1 / 1.15
            self.zoom = float(min(12.0, max(0.2, self.zoom * factor)))
            self.update()
            return
        if modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier:
            step = (self.hi - self.lo) * (0.05 if delta > 0 else -0.05)
            self.set_window_level(self.lo + step, self.hi + step)
            return
        self.sliceStep.emit(1 if delta > 0 else -1)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key in (QtCore.Qt.Key.Key_Up, QtCore.Qt.Key.Key_Right):
            self.sliceStep.emit(1)
        elif key in (QtCore.Qt.Key.Key_Down, QtCore.Qt.Key.Key_Left):
            self.sliceStep.emit(-1)
        elif key == QtCore.Qt.Key.Key_PageUp:
            self.sliceStep.emit(10)
        elif key == QtCore.Qt.Key.Key_PageDown:
            self.sliceStep.emit(-10)
        elif key == QtCore.Qt.Key.Key_Escape:
            self._cancel_stroke()
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # 笔画
    # ------------------------------------------------------------------
    def _stamp_line(self, start, end, value: int) -> None:
        if self._working is None or end is None:
            return
        if start is None:
            stamp_disk(self._working, end, self.brush_radius, value)
            return
        steps = int(max(abs(end[0] - start[0]), abs(end[1] - start[1]))) + 1
        for t in np.linspace(0.0, 1.0, steps):
            row = int(round(start[0] + t * (end[0] - start[0])))
            col = int(round(start[1] + t * (end[1] - start[1])))
            stamp_disk(self._working, (row, col), self.brush_radius, value)

    def _finish_stroke(self) -> None:
        if not self._painting or self._working is None or self._before is None:
            return
        label = BACKGROUND if self.mode == MODE_ERASE else self.brush_label
        kind = "erase" if self.mode == MODE_ERASE else "brush"
        patch = self.session.editor.commit_plane_stroke(
            self.axis, self.index, self._before, self._working, label=label, kind=kind
        )
        changed = 0 if patch is None else patch.n_changed
        self._painting = False
        self._before = None
        self._working = None
        self._last_point = None
        self._overlay_key = None
        self.update()
        if patch is not None:
            self.session.invalidate_meshes(label)
            self.statusMessage.emit(
                f"已提交一笔修正：{label_name(label)}，改动 {changed} 个体素"
                f"（可撤销步数 {self.session.editor.undo_depth}）"
            )
            self.strokeFinished.emit()

    def _cancel_stroke(self) -> None:
        if not self._painting:
            return
        self._painting = False
        self._before = None
        self._working = None
        self._last_point = None
        self._overlay_key = None
        self.update()
        self.statusMessage.emit("已放弃当前笔画（未写入标签）")

    def refresh_display(self) -> None:
        """数据被外部改动（撤销/重做/批量显隐）后刷新画面。"""
        self._invalidate_cache()
        self.update()


class SliceView(QtWidgets.QWidget):
    """切片画布 + 翻页滑条 + 标题。"""

    sliceStep = QtCore.Signal(int)
    crosshairMoved = QtCore.Signal(int, int)
    strokeFinished = QtCore.Signal()
    statusMessage = QtCore.Signal(str)

    def __init__(self, axis: int, parent=None) -> None:
        super().__init__(parent)
        self.axis = int(axis)
        self.title = QtWidgets.QLabel(AXIS_TITLES[self.axis])
        self.title.setStyleSheet("font-weight: 600; color: #e8e8e8;")
        self.canvas = SliceCanvas(self.axis, self)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.counter = QtWidgets.QLabel("0 / 0")
        self.counter.setMinimumWidth(96)
        self.counter.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.counter.setStyleSheet("color: #c8c8c8;")

        self.canvas.sliceStep.connect(self.sliceStep)
        self.canvas.crosshairMoved.connect(self.crosshairMoved)
        self.canvas.strokeFinished.connect(self.strokeFinished)
        self.canvas.statusMessage.connect(self.statusMessage)
        self.canvas.indexChanged.connect(self._sync_slider)
        self.slider.valueChanged.connect(self.canvas.set_index)

        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.counter)
        row.addWidget(self.slider, 1)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        layout.addWidget(self.title)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(row)

    # -- 转发 -----------------------------------------------------------
    def set_session(self, session) -> None:
        self.canvas.set_session(session)
        count = self.canvas.slice_count()
        self.slider.setMaximum(max(0, count - 1))
        self._sync_slider(self.canvas.index)

    def step(self, delta: int) -> None:
        self.canvas.step_index(delta)

    def set_mode(self, mode: str) -> None:
        self.canvas.set_mode(mode)

    def set_brush(self, radius: int, label: int) -> None:
        self.canvas.set_brush(radius, label)

    def set_editable(self, editable: bool) -> None:
        self.canvas.set_editable(editable)

    def set_crosshair_zyx(self, z: int, y: int, x: int) -> None:
        if self.axis == AXIS_Z:
            self.canvas.set_crosshair_plane(y, x)
        elif self.axis == AXIS_Y:
            self.canvas.set_crosshair_plane(z, x)
        else:
            self.canvas.set_crosshair_plane(z, y)

    def plane_point_to_zyx(self, row: int, col: int) -> tuple[int, int, int]:
        return plane_to_voxel(self.axis, self.canvas.index, row, col)

    def window_level(self) -> tuple[float, float]:
        return self.canvas.lo, self.canvas.hi

    def refresh_display(self) -> None:
        self.canvas.refresh_display()
        self._sync_slider(self.canvas.index)

    def set_window_level(self, lo: float, hi: float) -> None:
        self.canvas.set_window_level(lo, hi)

    def _sync_slider(self, index: int) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(index))
        self.slider.blockSignals(False)
        count = self.canvas.slice_count()
        self.counter.setText(f"{int(index) + 1} / {max(1, count)}")
