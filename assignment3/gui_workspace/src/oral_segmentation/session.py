"""GUI 会话对象：把病例、网格缓存、画笔修正与指标收在一处（不依赖 Qt）。

表现层（P7/P8）只跟 :class:`CaseSession` 打交道：

* 网格按"标签 + seg 版本"缓存，医师画完一笔才失效重算，避免每次都做等值面；
* 元素显隐直接读写 ``CaseModel.selection``（沿接口文档 §1 的语义）；
* 导出交给 P6（``exporter.py``），会话只负责组织输入。
"""

from __future__ import annotations

import time
from typing import Callable, Iterable

from . import exporter, extract, metrics as metrics_module
from .case_model import BACKGROUND, element_key, label_name
from .undo import MaskEditor

ProgressCallback = Callable[[int, str], None]


class CaseSession:
    """一个病例的会话状态。"""

    def __init__(self, case, undo_limit: int = 50, max_triangles: int = 1_500_000) -> None:
        self.case = case
        self.editor = MaskEditor(case, limit=undo_limit)
        self.max_triangles = int(max_triangles)
        self._meshes: dict[int, object] = {}
        self._mesh_version = -1
        self._element_values: list[int] | None = None
        self._element_version = -1
        # 若病例已带指标（pipeline.run 已经算过），直接沿用，避免重复计算
        self._metrics: dict | None = case.metrics or None
        self.metrics_seconds: float = 0.0

    # -- 元素清单（缓存，避免界面每次重绘都做 np.unique）------------------
    def element_values(self) -> list[int]:
        if self._element_values is None or self._element_version != self.editor.version:
            self._element_values = self.case.element_values()
            self._element_version = self.editor.version
        return self._element_values

    # -- 元素显隐（P8）---------------------------------------------------
    @property
    def visible_labels(self) -> list[int]:
        return self.case.visible_labels()

    def set_visible(self, value: int, visible: bool) -> None:
        self.case.set_label_visible(int(value), bool(visible))

    # 与 CaseModel 同名的便捷别名（界面/测试都能直接用标签值）
    set_label_visible = set_visible

    def toggle_visible(self, value: int) -> bool:
        visible = not self.case.is_label_visible(int(value))
        self.case.set_label_visible(int(value), visible)
        return visible

    # -- 网格（P4 + P7）--------------------------------------------------
    @property
    def meshes_dirty(self) -> bool:
        return self._mesh_version != self.editor.version

    def invalidate_meshes(self, label: int | None = None) -> None:
        """标签被修正后使网格缓存失效（也可只失效某个标签）。

        采用写时复制：不原地修改已返回给调用方的字典，避免"界面手上的快照"
        被悄悄抽走某个元素。
        """
        self._element_values = None
        if label is None:
            self._meshes = {}
        else:
            self._meshes = {
                key: value for key, value in self._meshes.items() if key != int(label)
            }
        self._mesh_version = -1

    def element_meshes(
        self,
        labels: Iterable[int] | None = None,
        force: bool = False,
        progress: ProgressCallback | None = None,
    ) -> dict:
        """按需计算并缓存逐元素网格（mm）。

        版本记账用**计算开始时**的 ``editor.version``：如果计算期间医师又画了一笔，
        缓存就不会自称"最新"，界面会按``meshes_dirty``重新算，避免显示半新半旧的网格。

        允许只补算部分标签（如右键导出单个元素）：当前版本已算过的标签保留在缓存中，
        未请求的标签保持缺失，之后按需补算；只有计算期间发生编辑时才标记为脏缓存。
        ``progress(percent, message)`` 可选，覆盖按请求标签逐个提取的阶段（0–100）。
        """
        version_at_start = self.editor.version
        if force or self._mesh_version != version_at_start:
            self._meshes = {}
            self._mesh_version = -1
        wanted = (
            [int(v) for v in labels]
            if labels is not None
            else [int(v) for v in self.case.element_values()]
        )
        total = max(1, len(wanted))
        for index, value in enumerate(wanted):
            if progress is not None:
                progress(
                    int(100 * index / total),
                    f"正在提取等值面（{index + 1}/{total}）：{label_name(value)}…",
                )
            if value == BACKGROUND or value in self._meshes:
                continue
            mesh = extract.mask_to_mesh(
                self.case.seg == value,
                spacing=self.case.spacing,
                origin=self.case.origin,
                max_triangles=self.max_triangles,
            )
            if mesh is not None:
                self._meshes[value] = mesh
        if self.editor.version == version_at_start:
            self._mesh_version = version_at_start
        if progress is not None:
            progress(100, f"网格提取完成（{len(wanted)} 个元素）")
        return self._meshes

    def mesh_for(self, value: int):
        meshes = self.element_meshes([int(value)])
        return meshes.get(int(value))

    def mesh_stats_by_label(self) -> dict[int, dict]:
        return {value: extract.mesh_stats(mesh) for value, mesh in self._meshes.items()}

    # -- 指标（P5）-------------------------------------------------------
    def ensure_metrics(self, force: bool = False) -> dict:
        if self._metrics is None or force:
            started = time.perf_counter()
            self._metrics = metrics_module.compute_metrics(self.case)
            # 接口文档 §1：metrics 由 P5 生产，写回公共病例对象
            self.case.metrics = self._metrics
            self.metrics_seconds = time.perf_counter() - started
        return self._metrics

    @property
    def metrics(self) -> dict | None:
        return self._metrics

    # -- 画笔修正（P8 + V20）---------------------------------------------
    def undo(self) -> bool:
        patch = self.editor.undo()
        if patch is None:
            return False
        self.invalidate_meshes(patch.label)
        return True

    def redo(self) -> bool:
        patch = self.editor.redo()
        if patch is None:
            return False
        self.invalidate_meshes(patch.label)
        return True

    def patch_manifest(self) -> list:
        return self.editor.patch_manifest()

    # -- 导出（P6）-------------------------------------------------------
    def export(
        self,
        out_dir: str,
        elements: list[str] | None = None,
        write_seg: bool = True,
        progress: ProgressCallback | None = None,
    ) -> dict:
        """导出当前病例（全部元素或 ``elements`` 指定的单个/多个元素）。

        ``progress(percent, message)`` 可选（GUI 后台导出用它驱动进度条和取消）：
        进度覆盖准备 → 提取/复用网格 → 逐元素写出 STL → 逐元素校验 → 写出其余报告/标签。
        """

        def _emit(percent: float, message: str) -> None:
            if progress is not None:
                progress(max(0, min(100, int(round(percent)))), str(message))

        _emit(1, "正在准备导出…")
        if not self.case.has_seg:
            raise ValueError("没有可导出的网格：请先确认该病例有分割标签")
        all_labels = [int(v) for v in self.element_values()]
        if not all_labels:
            raise ValueError("没有可导出的网格：请先确认该病例有分割标签")
        elements = [str(key) for key in elements] if elements is not None else None
        if elements is not None:
            if not elements:
                raise ValueError("没有指定要导出的元素")
            available = {element_key(value) for value in all_labels}
            unknown = [key for key in elements if key not in available]
            if unknown:
                raise ValueError(
                    f"病例 {self.case.case_id} 没有这些元素：{unknown}；可用元素：{sorted(available)}"
                )
            wanted = set(elements)
            target_labels = [value for value in all_labels if element_key(value) in wanted]
        else:
            target_labels = all_labels

        _emit(3, "正在准备客观测量…")
        metrics = self.ensure_metrics()
        _emit(5, "正在准备网格…")

        def _mesh_progress(percent: int, message: str) -> None:
            _emit(5.0 + float(percent) * 0.50, message)

        meshes = self.element_meshes(
            target_labels, progress=_mesh_progress if progress is not None else None
        )
        if not meshes:
            raise ValueError("没有可导出的网格：请先确认该病例有分割标签")

        def _export_progress(percent: int, message: str) -> None:
            _emit(55.0 + float(percent) * 0.44, message)

        result = exporter.export_case(
            self.case,
            meshes,
            out_dir=out_dir,
            metrics=metrics,
            patch_manifest=self.patch_manifest(),
            write_seg=write_seg,
            elements=elements,
            progress=_export_progress if progress is not None else None,
        )
        _emit(100, f"导出完成：已写出 {len(result['files'])} 个文件")
        return result

    # -- 展示 ------------------------------------------------------------
    def status_text(self) -> str:
        case = self.case
        parts = [
            f"病例 {case.case_id}",
            f"尺寸 {case.shape[0]}×{case.shape[1]}×{case.shape[2]}",
            "间距 " + "/".join(f"{v:.2f}" for v in case.spacing) + " mm",
        ]
        if case.has_seg:
            parts.append(f"规范 36 类标签 / 元素 {len(case.element_values())} 个")
            parts.append(f"可见 {len(self.visible_labels)} 个")
        else:
            parts.append("无分割标签")
        if self.editor.undo_depth:
            parts.append(f"已修正 {self.editor.undo_depth} 笔")
        return " | ".join(parts)

    def element_rows(self) -> list[dict]:
        """元素树数据源：标签、名称、分组、显隐、体积、三角面。"""
        stats = self.mesh_stats_by_label()
        metrics = self._metrics or {}
        rows: list[dict] = []
        for value in self.case.element_values():
            key = element_key(value)
            entry = metrics.get("elements", {}).get(key, {})
            stats_entry = stats.get(value, {})
            rows.append(
                {
                    "label": int(value),
                    "key": key,
                    "name": entry.get("name") or _fallback_name(value),
                    "group": entry.get("group") or _fallback_group(value),
                    "visible": self.case.is_label_visible(value),
                    "volume_mm3": entry.get("volume_mm3"),
                    "triangles": stats_entry.get("triangles", 0),
                    "note": entry.get("note", ""),
                    "reliable": bool(entry.get("reliable", False)),
                }
            )
        return rows


def _fallback_name(value: int) -> str:
    from .case_model import label_name

    return label_name(value)


def _fallback_group(value: int) -> str:
    from .case_model import group_of

    return group_of(value)
