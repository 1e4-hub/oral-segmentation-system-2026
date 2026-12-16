"""P7 三维网格视图：PyVista/VTK 嵌入 Qt，分元素显隐 + 剖切。

显隐走的是 VTK actor 的 ``SetVisibility``，不重建网格，因此 36 个元素规模下
切换是即时响应（SSR-4.1 ≤200 ms）。32 个 FDI 牙位各自独立成网格，与下颌骨
使用不透明显示；上颌骨与左右牙槽管用半透明提示"仅可视化、精度未承诺"。
"""

from __future__ import annotations

import os

from PySide6 import QtCore, QtWidgets

from ..case_model import is_printable, label_color, label_name


def three_d_enabled() -> bool:
    """测试或无显示器环境可以用 ``ORAL_SEG_DISABLE_3D=1`` 关闭三维视图。"""
    value = os.environ.get("ORAL_SEG_DISABLE_3D", "").strip().lower()
    return value not in ("1", "true", "yes", "on")


class View3D(QtWidgets.QWidget):
    """三维网格面板（右栏）。"""

    statusMessage = QtCore.Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.session = None
        self.available = False
        self.error_text = ""
        self._actors: dict[int, object] = {}
        self._meshes: dict[int, object] = {}
        self._clip_enabled = False
        self._clip_value = 0.0

        self.title = QtWidgets.QLabel("三维网格（P7）")
        self.title.setStyleSheet("font-weight: 600; color: #e8e8e8;")
        self.info = QtWidgets.QLabel("尚未载入网格")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color: #b9b9b9;")

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        layout.addWidget(self.title)
        layout.addWidget(self.info)

        try:
            if not three_d_enabled():
                raise RuntimeError(
                    "测试环境按 ORAL_SEG_DISABLE_3D 关闭三维视图（网格提取与导出不受影响）"
                )
            from pyvistaqt import QtInteractor  # noqa: PLC0415

            self.plotter = QtInteractor(self)
            widget = getattr(self.plotter, "interactor", self.plotter)
            layout.addWidget(widget, 1)
            self._setup_scene()
            self.available = True
        except Exception as exc:  # pragma: no cover - 环境缺依赖时降级
            self.plotter = None
            self.error_text = f"{type(exc).__name__}: {exc}"
            hint = QtWidgets.QLabel(
                "三维视图不可用。\n\n"
                f"原因：{self.error_text}\n\n"
                "请安装依赖后重试：\n"
                "    .venv\\Scripts\\python.exe -m pip install -r requirements.txt\n\n"
                "（三视图切片、元素树、指标与导出不受影响，仍可使用。）"
            )
            hint.setWordWrap(True)
            hint.setStyleSheet("color: #ffb4a2;")
            layout.addWidget(hint, 1)

    # ------------------------------------------------------------------
    def _setup_scene(self) -> None:
        self.plotter.set_background("#111114")
        try:
            self.plotter.add_axes()
        except Exception:  # pragma: no cover - 不同版本差异
            pass
        try:
            self.plotter.enable_anti_aliasing()
        except Exception:  # pragma: no cover
            pass
        try:
            self.plotter.enable_trackball_style()
        except Exception:  # pragma: no cover
            pass

    def set_session(self, session) -> None:
        self.session = session
        self._actors.clear()
        self._meshes.clear()
        if self.available:
            self.refresh()

    # ------------------------------------------------------------------
    def refresh(self, reset_camera: bool = True) -> dict:
        """按会话里的网格重建 actor（供显隐切换之外的重建调用）。"""
        if not self.available or self.session is None:
            return {}
        plotter = self.plotter
        plotter.clear()
        self._actors.clear()
        self._meshes.clear()
        meshes = self.session.element_meshes()
        for value, mesh in sorted(meshes.items()):
            color = tuple(channel / 255.0 for channel in label_color(value))
            actor = plotter.add_mesh(
                mesh,
                color=color,
                opacity=1.0 if is_printable(value) else 0.55,
                smooth_shading=True,
                show_edges=False,
                specular=0.15,
                name=f"element_{value}",
            )
            actor.SetVisibility(bool(self.session.case.is_label_visible(value)))
            self._actors[value] = actor
            self._meshes[value] = mesh
        try:
            plotter.add_axes()
        except Exception:  # pragma: no cover
            pass
        if self._clip_enabled:
            self._apply_clip()
        self._update_info()
        if reset_camera:
            self.reset_camera()
        return meshes

    def update_visibility(self, value: int) -> bool:
        """切换单个元素的显隐（不重建网格）。"""
        actor = self._actors.get(int(value))
        visible = bool(self.session and self.session.case.is_label_visible(int(value)))
        if actor is not None:
            actor.SetVisibility(visible)
            if self.available:
                self.plotter.render()
        self._update_info()
        return visible

    def set_all_visible(self, visible: bool) -> None:
        if self.session is None:
            return
        for value in list(self._actors):
            self.session.set_visible(value, visible)
        for value, actor in self._actors.items():
            actor.SetVisibility(bool(visible))
        if self.available:
            self.plotter.render()
        self._update_info()

    # ------------------------------------------------------------------
    def reset_camera(self) -> None:
        if self.available:
            try:
                self.plotter.reset_camera()
                self.plotter.render()
            except Exception:  # pragma: no cover
                pass

    def set_clip(self, enabled: bool, value_mm: float | None = None) -> None:
        """沿 Z 轴（轴位方向）做剖切显示。"""
        self._clip_enabled = bool(enabled)
        if value_mm is not None:
            self._clip_value = float(value_mm)
        self._apply_clip()

    def _apply_clip(self) -> None:
        if not self.available:
            return
        for value, mesh in self._meshes.items():
            actor = self._actors.get(value)
            if actor is None:
                continue
            target = mesh
            if self._clip_enabled:
                try:
                    target = mesh.clip(
                        normal="z", origin=(0.0, 0.0, float(self._clip_value)), crinkle=False
                    )
                except Exception:  # pragma: no cover
                    target = mesh
            actor.GetMapper().SetInputData(target)
        self.plotter.render()

    def screenshot(self, path: str) -> bool:
        if not self.available:
            return False
        try:
            self.plotter.screenshot(path)
            return True
        except Exception:  # pragma: no cover
            return False

    # ------------------------------------------------------------------
    def _update_info(self) -> None:
        if not self._actors:
            self.info.setText("尚未载入网格")
            return
        visible = [value for value, actor in self._actors.items() if actor.GetVisibility()]
        total_triangles = sum(
            int(self._meshes[value].n_cells) for value in self._meshes
        )
        names = "、".join(label_name(value) for value in sorted(visible)) or "无"
        self.info.setText(
            f"可见 {len(visible)}/{len(self._actors)} 个元素，合计 {total_triangles:,} 个三角面\n"
            f"当前显示：{names}"
        )
