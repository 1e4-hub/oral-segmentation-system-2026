"""P8 左元素树：分元素显隐、体积/三角面统计、牙位占位与医疗边界提示。

按接口文档 §2：牙齿是合并类（不能声称支持逐颗牙选择）、上颌骨与牙槽管
"仅可视化、精度未承诺"，元素树用分组 + 说明列把这条边界摆在界面上。
fine（36 类）要素在模型接入前只显示占位说明，不臆造牙位。
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from ..case_model import label_color, label_name, label_note

GROUP_TITLES = {
    "reliable": "承诺精度（可导出）",
    "teeth": "合并类牙齿（可导出，不逐颗）",
    "visual": "仅可视化（精度未承诺）",
    "fine": "逐颗牙（fine 模型未接入）",
    "unknown": "未知标签",
}
GROUP_ORDER = ("reliable", "teeth", "visual", "fine", "unknown")


class ElementTree(QtWidgets.QTreeWidget):
    """分元素清单。"""

    visibilityChanged = QtCore.Signal(int, bool)
    elementActivated = QtCore.Signal(int)

    COLUMNS = ("元素", "标签", "状态", "体积 mm³", "三角面", "说明")

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setColumnCount(len(self.COLUMNS))
        self.setHeaderLabels(list(self.COLUMNS))
        self.setAlternatingRowColors(True)
        self.setUniformRowHeights(True)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.setStyleSheet("QTreeWidget { color: #e6e6e6; }")
        self.session = None
        self._items: dict[int, QtWidgets.QTreeWidgetItem] = {}
        self._updating = False
        self.itemChanged.connect(self._on_item_changed)
        self.itemDoubleClicked.connect(self._on_item_double_clicked)
        for index, width in enumerate((150, 52, 60, 96, 84, 260)):
            self.setColumnWidth(index, width)

    # ------------------------------------------------------------------
    def set_session(self, session) -> None:
        self.session = session
        self.rebuild()

    def rebuild(self) -> None:
        """按会话重建整棵树（元素数量 ≤36，重建成本可忽略）。"""
        self._updating = True
        try:
            self.clear()
            self._items.clear()
            if self.session is None:
                return
            rows = self.session.element_rows()
            if not rows:
                placeholder = QtWidgets.QTreeWidgetItem(
                    self,
                    [
                        "（没有分割标签）",
                        "",
                        "",
                        "",
                        "",
                        "该病例只有影像：元素显隐、网格与导出不可用；请放入 {case_id}_seg.nii.gz，"
                        "或等待 P3 推理封装接入",
                    ],
                )
                placeholder.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                placeholder.setForeground(0, QtGui.QBrush(QtGui.QColor(255, 180, 160)))
                return
            grouped: dict[str, list[dict]] = {}
            for row in rows:
                grouped.setdefault(row.get("group", "unknown"), []).append(row)
            for group in GROUP_ORDER:
                entries = grouped.get(group)
                if not entries and group != "fine":
                    continue
                parent = QtWidgets.QTreeWidgetItem(self, [GROUP_TITLES[group]])
                parent.setFirstColumnSpanned(True)
                parent.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                font = parent.font(0)
                font.setBold(True)
                parent.setFont(0, font)
                parent.setForeground(0, QtGui.QBrush(QtGui.QColor(180, 200, 220)))
                if not entries:
                    placeholder = QtWidgets.QTreeWidgetItem(
                        parent,
                        [
                            "（未接入）",
                            "",
                            "",
                            "",
                            "",
                            "fine 逐颗牙模型尚未训练完成，当前界面只提供合并类牙齿",
                        ],
                    )
                    placeholder.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                    placeholder.setForeground(0, QtGui.QBrush(QtGui.QColor(150, 150, 150)))
                    continue
                for row in sorted(entries, key=lambda item: item["label"]):
                    self._add_element_item(parent, row)
        finally:
            self._updating = False

    def _add_element_item(self, parent, row: dict) -> None:
        value = int(row["label"])
        item = QtWidgets.QTreeWidgetItem(parent)
        item.setFlags(
            QtCore.Qt.ItemFlag.ItemIsEnabled
            | QtCore.Qt.ItemFlag.ItemIsUserCheckable
            | QtCore.Qt.ItemFlag.ItemIsSelectable
        )
        item.setCheckState(
            0,
            QtCore.Qt.CheckState.Checked if row.get("visible", True) else QtCore.Qt.CheckState.Unchecked,
        )
        item.setText(0, row.get("name") or label_name(value))
        item.setText(1, str(value))
        color = QtGui.QColor(*label_color(value))
        item.setForeground(0, QtGui.QBrush(color))
        item.setData(0, QtCore.Qt.ItemDataRole.UserRole, value)
        item.setToolTip(0, row.get("note") or label_note(value))
        self._items[value] = item
        self.update_stats()

    # ------------------------------------------------------------------
    def update_stats(self) -> None:
        """刷新状态/体积/三角面/说明列。"""
        if self.session is None:
            return
        rows = {row["label"]: row for row in self.session.element_rows()}
        self._updating = True
        try:
            for value, item in self._items.items():
                row = rows.get(value)
                if row is None:
                    continue
                visible = self.session.case.is_label_visible(value)
                item.setText(2, "可见" if visible else "隐藏")
                volume = row.get("volume_mm3")
                item.setText(3, f"{volume:,.1f}" if isinstance(volume, (int, float)) else "—")
                triangles = row.get("triangles") or 0
                item.setText(4, f"{triangles:,}" if triangles else "—")
                item.setText(5, row.get("note") or label_note(value))
                item.setCheckState(
                    0,
                    QtCore.Qt.CheckState.Checked if visible else QtCore.Qt.CheckState.Unchecked,
                )
        finally:
            self._updating = False

    # ------------------------------------------------------------------
    def _on_item_changed(self, item, column: int) -> None:
        if self._updating or column != 0:
            return
        value = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if value is None:
            return
        visible = item.checkState(0) == QtCore.Qt.CheckState.Checked
        item.setText(2, "可见" if visible else "隐藏")
        self.visibilityChanged.emit(int(value), bool(visible))

    def _on_item_double_clicked(self, item, column: int) -> None:
        value = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if value is not None:
            self.elementActivated.emit(int(value))

    def set_all_checked(self, visible: bool) -> None:
        """批量显隐（供工具栏"全部显示/全部隐藏"）。"""
        if self.session is None:
            return
        for value in list(self._items):
            self.session.set_visible(value, visible)
        self.update_stats()
