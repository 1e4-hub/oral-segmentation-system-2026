"""底部面板：客观测量参考 + 网格校验报告 + 导出按钮。

面板常驻免责声明：每条参考都能追到来源，界面不允许出现“诊断/治疗建议”类文案。
"""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from ..case_model import DISCLAIMER
from ..metrics import format_metrics_lines


class MetricsPanel(QtWidgets.QWidget):
    """测量 + 校验 + 导出的底部面板。"""

    exportRequested = QtCore.Signal()
    chooseOutputRequested = QtCore.Signal()
    rebuildRequested = QtCore.Signal()
    refreshMetricsRequested = QtCore.Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.session = None

        self.title = QtWidgets.QLabel("客观测量参考与可打印性校验")
        self.title.setStyleSheet("font-weight: 600; color: #e8e8e8;")
        self.coverage = QtWidgets.QLabel("数据充分性判定：—")
        self.coverage.setStyleSheet("color: #c8c8c8;")
        self.coverage.setWordWrap(True)
        self.self_check = QtWidgets.QLabel("质量自检：—")
        self.self_check.setStyleSheet("color: #ffd479;")
        self.output_label = QtWidgets.QLabel("输出目录：未选择")
        self.output_label.setStyleSheet("color: #b9b9b9;")
        self.output_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )

        self.choose_button = QtWidgets.QPushButton("选择输出目录…")
        self.refresh_button = QtWidgets.QPushButton("重新计算指标")
        self.rebuild_button = QtWidgets.QPushButton("重算网格")
        self.export_button = QtWidgets.QPushButton("导出 STL / 分元素文件")
        self.export_button.setToolTip(
            "写出 mesh/*.stl、metrics.json、check_report.json、修正后的 seg.nii.gz"
        )

        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(self.title)
        header.addWidget(self.self_check)
        header.addStretch(1)
        header.addWidget(self.output_label)

        buttons = QtWidgets.QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(self.choose_button)
        buttons.addWidget(self.refresh_button)
        buttons.addWidget(self.rebuild_button)
        buttons.addStretch(1)
        buttons.addWidget(self.export_button)

        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["测量项", "数值"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)

        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setPlaceholderText("网格校验报告（水密性 / 非流形边 / 未验证项）")
        self.report.setStyleSheet("font-family: Consolas, monospace;")

        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.addWidget(self.table)
        split.addWidget(self.report)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setFormat("%p%")
        self.progress.setTextVisible(True)
        self.progress.setMinimumWidth(180)
        self.progress.setMaximumWidth(260)
        self.progress.setToolTip("后台任务进度（导出、重建网格、预处理与预测实时更新）")
        self.progress.setVisible(False)
        self.status = QtWidgets.QLabel("就绪")
        self.status.setStyleSheet("color: #b9b9b9;")

        self.disclaimer = QtWidgets.QLabel(DISCLAIMER)
        self.disclaimer.setWordWrap(True)
        self.disclaimer.setStyleSheet(
            "background: #3a2f10; color: #ffd479; padding: 6px; border-radius: 4px;"
        )

        footer = QtWidgets.QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.addWidget(self.status, 1)
        footer.addWidget(self.progress)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        layout.addLayout(header)
        layout.addWidget(self.coverage)
        layout.addWidget(split, 1)
        layout.addLayout(buttons)
        layout.addLayout(footer)
        layout.addWidget(self.disclaimer)

        self.choose_button.clicked.connect(self.chooseOutputRequested)
        self.refresh_button.clicked.connect(self.refreshMetricsRequested)
        self.rebuild_button.clicked.connect(self.rebuildRequested)
        self.export_button.clicked.connect(self.exportRequested)

    # ------------------------------------------------------------------
    def set_session(self, session) -> None:
        self.session = session
        self.refresh()

    def refresh(self, metrics: dict | None = None, check: dict | None = None) -> None:
        metrics = metrics if metrics is not None else (self.session.ensure_metrics() if self.session else None)
        rows = format_metrics_lines(metrics)
        self.table.setRowCount(len(rows))
        for index, (name, value) in enumerate(rows):
            self.table.setItem(index, 0, QtWidgets.QTableWidgetItem(str(name)))
            self.table.setItem(index, 1, QtWidgets.QTableWidgetItem(str(value)))
        if metrics:
            self.self_check.setText(
                f"质量自检：{metrics['self_check']['score']} / 100"
                f"（{metrics['self_check']['passed']}/{metrics['self_check']['total']} 项通过，仅供参考）"
            )
        else:
            self.self_check.setText("质量自检：—")
        if check is not None:
            self.set_check_report(check)

    def set_check_report(self, check: dict | None) -> None:
        if not check:
            self.report.setPlainText("尚未导出，暂无网格校验报告。")
            return
        lines = [f"总判定：{check.get('verdict', '—')}", ""]
        for key, entry in check.get("elements", {}).items():
            if not entry.get("available"):
                lines.append(f"[{key}] 无网格")
                continue
            lines.append(
                f"[{key}] 三角面 {entry['triangles']:,}　"
                f"开放边 {entry['open_edges']}　非流形边 {entry['non_manifold_edges']}　"
                f"水密：{'是' if entry['watertight'] else '否'}"
            )
            if entry.get("size_mm"):
                lines.append(f"    尺寸 mm：{entry['size_mm']}")
            if entry.get("volume_mm3_from_mesh") is not None:
                lines.append(f"    网格体积 mm³：{entry['volume_mm3_from_mesh']}")
        unverified = check.get("unverified")
        if unverified:
            lines.append("")
            lines.append(f"未验证项（不得当作通过）：{unverified}")
        self.report.setPlainText("\n".join(lines))

    def set_coverage(self, coverage: dict | None) -> None:
        """展示预处理的数据充分性判定（充分=绿，不充分=橙并列出原因码/缺失区域）。"""
        if not coverage:
            self.coverage.setText("数据充分性判定：—（尚未运行预处理）")
            self.coverage.setStyleSheet("color: #c8c8c8;")
            return
        stats = coverage.get("stats", {})
        verdict = coverage.get("verdict", "—")
        text = (
            f"数据充分性判定：{verdict}　"
            f"覆盖率 {stats.get('coverage', 0.0) * 100:.2f}%"
            f"（阈值 {coverage.get('thresholds', {}).get('coverage_min', 0.95) * 100:.0f}%）"
        )
        reasons = coverage.get("reasons") or []
        if reasons:
            text += "　原因码：" + "、".join(str(item.get("code")) for item in reasons)
        missing = coverage.get("missing_regions") or []
        if missing:
            text += "　缺失区域提示：" + "；".join(missing)
        self.coverage.setText(text)
        self.coverage.setStyleSheet(
            "color: #7fe08a;" if verdict == "充分" else "color: #ffb36b;"
        )

    def set_report_text(self, text: str) -> None:
        """把一段文本写进报告区（网格校验报告与预处理摘要共用这块地方）。"""
        self.report.setPlainText(str(text))

    def set_output_dir(self, path: str) -> None:
        self.output_label.setText(f"输出目录：{path}")

    def set_progress(self, percent: int, text: str = "") -> None:
        if percent < 0:
            self.progress.setVisible(False)
            return
        self.progress.setVisible(True)
        self.progress.setValue(max(0, min(100, int(percent))))
        if text:
            self.status.setText(text)
            self.status.setToolTip(text)

    def set_status(self, text: str) -> None:
        self.status.setText(text)

    def set_busy(self, busy: bool) -> None:
        for widget in (
            self.choose_button,
            self.refresh_button,
            self.rebuild_button,
            self.export_button,
        ):
            widget.setEnabled(not busy)
        self.progress.setVisible(bool(busy))
        if not busy:
            self.progress.setValue(0)
