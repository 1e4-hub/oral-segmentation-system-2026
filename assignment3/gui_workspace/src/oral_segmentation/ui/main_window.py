"""主窗口装配：左元素树 / 中三视图 / 右三维网格 / 底部测量与导出。

本文件只做表现层装配，重活（载入、提网格、导出）通过 :class:`FunctionWorker`
丢到线程里，界面永不卡死；数据一律经 :class:`~oral_segmentation.session.CaseSession`，
不允许各视图私建数据结构。
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from .. import pipeline, preprocess, resources
from ..case_model import DISCLAIMER, FOREGROUND_LABELS, element_key, label_name
from ..version import APP_VERSION
from ..undo import AXIS_X, AXIS_Y, AXIS_Z
from .element_tree import ElementTree
from .metrics_panel import MetricsPanel
from .slice_view import MODE_BRUSH, MODE_ERASE, MODE_NAVIGATE, SliceView
from .view3d import View3D
from .workers import FunctionWorker

#: 源码工作区（兼容旧引用）；冻结发行版中的资源/输出目录请用 resources 模块
PROJECT_ROOT = resources.source_root()

#: 画笔可选的全部规范前景标签（32 个 FDI 牙位 + 上颌骨/下颌骨/左右牙槽管）
BRUSH_LABELS: tuple[tuple[int, str], ...] = tuple(
    (value, label_name(value)) for value in FOREGROUND_LABELS
)


class MainWindow(QtWidgets.QMainWindow):
    """OralSeg 桌面主窗口。"""

    def __init__(self, session=None, output_dir: str | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"口腔影像识别分割系统 OralSeg v{APP_VERSION}")
        self.resize(1680, 980)
        self.session = None
        self._worker: FunctionWorker | None = None
        self._busy = False
        self._last_dir = str(Path.home() if resources.is_frozen() else PROJECT_ROOT)
        self._output_root = output_dir or str(resources.default_output_root())
        self._brush_label = 1
        self._brush_radius = 4
        self._mode = MODE_NAVIGATE
        self._crosshair = (0, 0, 0)
        self._closing_after_worker = False
        self._silent_errors = False
        self._startup_notice = ""
        #: 可选：跟随模型权重包的 plans.json（预处理配方来源）
        self._plans_path: str | None = None
        default_config = resources.resource_path("config", "preprocess.json")
        self._config_path: str | None = str(default_config) if default_config.is_file() else None

        self._build_ui()
        self._build_actions()
        self._update_info_box()
        if session is not None:
            self.set_session(session)

    # ==================================================================
    # 界面搭建
    # ==================================================================
    def _build_ui(self) -> None:
        self.slice_views: dict[int, SliceView] = {
            AXIS_Z: SliceView(AXIS_Z),
            AXIS_Y: SliceView(AXIS_Y),
            AXIS_X: SliceView(AXIS_X),
        }
        for axis, view in self.slice_views.items():
            view.sliceStep.connect(lambda delta, a=axis: self._on_slice_step(a, delta))
            view.crosshairMoved.connect(lambda row, col, a=axis: self._on_crosshair(a, row, col))
            view.strokeFinished.connect(self._on_stroke_finished)
            view.statusMessage.connect(self._set_status)

        self.info_box = QtWidgets.QLabel()
        self.info_box.setWordWrap(True)
        self.info_box.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.info_box.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft
        )
        self.info_box.setStyleSheet(
            "background: #26262b; color: #d8d8d8; padding: 8px; border-radius: 4px;"
        )
        self.info_box.setMinimumWidth(240)

        middle = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(middle)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        grid.addWidget(self.slice_views[AXIS_Z], 0, 0)
        grid.addWidget(self.slice_views[AXIS_Y], 0, 1)
        grid.addWidget(self.slice_views[AXIS_X], 1, 0)
        grid.addWidget(self.info_box, 1, 1)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        self.tree = ElementTree()
        self.tree.visibilityChanged.connect(self._on_visibility)
        self.tree.elementActivated.connect(self._focus_element)
        self.tree.exportElementRequested.connect(self._export_element)

        tree_panel = QtWidgets.QWidget()
        tree_layout = QtWidgets.QVBoxLayout(tree_panel)
        tree_layout.setContentsMargins(6, 6, 6, 6)
        tree_layout.setSpacing(4)
        tree_title = QtWidgets.QLabel("元素列表")
        tree_title.setStyleSheet("font-weight: 600; color: #e8e8e8;")
        self.show_all_button = QtWidgets.QPushButton("全部显示")
        self.hide_all_button = QtWidgets.QPushButton("全部隐藏")
        self.show_all_button.clicked.connect(lambda: self._set_all_visible(True))
        self.hide_all_button.clicked.connect(lambda: self._set_all_visible(False))
        tree_buttons = QtWidgets.QHBoxLayout()
        tree_buttons.addWidget(self.show_all_button)
        tree_buttons.addWidget(self.hide_all_button)
        tree_layout.addWidget(tree_title)
        tree_layout.addWidget(self.tree, 1)
        tree_layout.addLayout(tree_buttons)

        self.view3d = View3D()
        self.view3d.statusMessage.connect(self._set_status)

        self.metrics_panel = MetricsPanel()
        self.metrics_panel.exportRequested.connect(self._export)
        self.metrics_panel.chooseOutputRequested.connect(self._choose_output_dir)
        self.metrics_panel.rebuildRequested.connect(self._rebuild_meshes)
        self.metrics_panel.refreshMetricsRequested.connect(self._refresh_metrics)
        self.metrics_panel.set_output_dir(os.path.join(self._output_root, "（病例代号）"))

        top = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        top.addWidget(tree_panel)
        top.addWidget(middle)
        top.addWidget(self.view3d)
        top.setStretchFactor(0, 2)
        top.setStretchFactor(1, 5)
        top.setStretchFactor(2, 3)
        top.setSizes([340, 760, 520])

        root = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        root.addWidget(top)
        root.addWidget(self.metrics_panel)
        root.setStretchFactor(0, 5)
        root.setStretchFactor(1, 2)
        root.setSizes([660, 300])
        self.setCentralWidget(root)

        self.disclaimer_label = QtWidgets.QLabel(DISCLAIMER)
        self.disclaimer_label.setStyleSheet("color: #ffd479; padding-right: 6px;")
        self.statusBar().addPermanentWidget(self.disclaimer_label, 1)
        self.statusBar().showMessage(
            "就绪：请打开病例文件夹，或用「文件 → 载入合成演示数据」快速查看界面"
        )

    def _build_actions(self) -> None:
        file_menu = self.menuBar().addMenu("文件")
        edit_menu = self.menuBar().addMenu("编辑")
        view_menu = self.menuBar().addMenu("视图")
        help_menu = self.menuBar().addMenu("帮助")

        self.open_dir_action = QtGui.QAction("打开病例文件夹…", self)
        self.open_dir_action.setShortcut(QtGui.QKeySequence("Ctrl+O"))
        self.open_dir_action.setStatusTip(
            "选择 NIfTI 病例目录或 DICOM 序列目录；分割标签可选，纯影像仅可浏览/预处理"
        )
        self.open_dir_action.triggered.connect(self._open_case_dir)

        self.open_files_action = QtGui.QAction("打开影像 + 标签文件…", self)
        self.open_files_action.setShortcut(QtGui.QKeySequence("Ctrl+Shift+O"))
        self.open_files_action.triggered.connect(self._open_files)

        self.predict_action = QtGui.QAction("用现有模型预测新病例…", self)
        self.predict_action.setStatusTip(
            "选择已脱敏的单个 .nii.gz，后台运行分割模型，生成并载入规范 36 类结果"
        )
        self.predict_action.triggered.connect(self._predict_new_case)

        self.demo_action = QtGui.QAction("载入合成演示数据", self)
        self.demo_action.setShortcut(QtGui.QKeySequence("Ctrl+D"))
        self.demo_action.setStatusTip("不读任何真实患者数据，用于查看界面与联调")
        self.demo_action.triggered.connect(self.load_demo)

        self.preprocess_action = QtGui.QAction("预处理（覆盖率判定、0.30 mm 重采样与归一化）…", self)
        self.preprocess_action.setShortcut(QtGui.QKeySequence("Ctrl+P"))
        self.preprocess_action.setStatusTip(
            "按训练配方（plans.json）做覆盖率判定、重采样到 0.30 mm 与强度归一化，并写出文件"
        )
        self.preprocess_action.triggered.connect(self._preprocess)

        self.plans_action = QtGui.QAction("选择 nnU-Net plans.json（跟随模型配方）…", self)
        self.plans_action.setStatusTip("预处理配方优先从模型权重包的 plans.json 读取，而不是手写默认值")
        self.plans_action.triggered.connect(self._choose_plans)

        self.export_action = QtGui.QAction("导出 STL / 分元素文件…", self)
        self.export_action.setShortcut(QtGui.QKeySequence("Ctrl+E"))
        self.export_action.triggered.connect(self._export)

        self.quit_action = QtGui.QAction("退出", self)
        self.quit_action.setShortcut(QtGui.QKeySequence("Ctrl+Q"))
        self.quit_action.triggered.connect(self.close)

        file_menu.addAction(self.open_dir_action)
        file_menu.addAction(self.open_files_action)
        file_menu.addAction(self.predict_action)
        file_menu.addAction(self.demo_action)
        file_menu.addSeparator()
        file_menu.addAction(self.preprocess_action)
        file_menu.addAction(self.plans_action)
        file_menu.addSeparator()
        file_menu.addAction(self.export_action)
        file_menu.addSeparator()
        file_menu.addAction(self.quit_action)

        self.undo_action = QtGui.QAction("撤销一笔修正", self)
        self.undo_action.setShortcut(QtGui.QKeySequence("Ctrl+Z"))
        self.undo_action.triggered.connect(self._undo)

        self.redo_action = QtGui.QAction("重做", self)
        self.redo_action.setShortcut(QtGui.QKeySequence("Ctrl+Shift+Z"))
        self.redo_action.triggered.connect(self._redo)

        edit_menu.addAction(self.undo_action)
        edit_menu.addAction(self.redo_action)

        self.mode_group = QtGui.QActionGroup(self)
        self.navigate_action = QtGui.QAction("浏览", self, checkable=True, checked=True)
        self.brush_action = QtGui.QAction("画笔", self, checkable=True)
        self.erase_action = QtGui.QAction("橡皮", self, checkable=True)
        self.navigate_action.setShortcut(QtGui.QKeySequence("V"))
        self.brush_action.setShortcut(QtGui.QKeySequence("B"))
        self.erase_action.setShortcut(QtGui.QKeySequence("E"))
        for action, mode in (
            (self.navigate_action, MODE_NAVIGATE),
            (self.brush_action, MODE_BRUSH),
            (self.erase_action, MODE_ERASE),
        ):
            self.mode_group.addAction(action)
            action.triggered.connect(lambda _checked=False, m=mode: self._set_mode(m))

        self.reset_camera_action = QtGui.QAction("重置三维视角", self)
        self.reset_camera_action.setShortcut(QtGui.QKeySequence("R"))
        self.reset_camera_action.triggered.connect(lambda: self.view3d.reset_camera())

        self.rebuild_action = QtGui.QAction("重算网格", self)
        self.rebuild_action.setShortcut(QtGui.QKeySequence("M"))
        self.rebuild_action.triggered.connect(self._rebuild_meshes)

        self.reset_window_action = QtGui.QAction("重置窗宽窗位", self)
        self.reset_window_action.triggered.connect(self._reset_window_level)

        self.clip_action = QtGui.QAction("剖切显示（轴位）", self, checkable=True)
        self.clip_action.setStatusTip("沿轴位方向剖开三维网格，便于查看内部结构")
        self.clip_action.toggled.connect(self._on_clip_toggled)
        self.clip_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.clip_slider.setRange(0, 0)
        self.clip_slider.setFixedWidth(150)
        self.clip_slider.setEnabled(False)
        self.clip_slider.setToolTip("剖切平面位置（轴位切片）")
        self.clip_slider.valueChanged.connect(self._on_clip_value_changed)

        for action in (
            self.navigate_action,
            self.brush_action,
            self.erase_action,
            self.reset_camera_action,
            self.rebuild_action,
            self.reset_window_action,
            self.clip_action,
        ):
            view_menu.addAction(action)

        about_action = QtGui.QAction("关于 OralSeg", self)
        about_action.triggered.connect(self._about)
        help_menu.addAction(about_action)

        toolbar = self.addToolBar("主工具栏")
        toolbar.setMovable(False)
        toolbar.addAction(self.open_dir_action)
        toolbar.addAction(self.predict_action)
        toolbar.addAction(self.demo_action)
        toolbar.addAction(self.preprocess_action)
        toolbar.addSeparator()
        toolbar.addAction(self.navigate_action)
        toolbar.addAction(self.brush_action)
        toolbar.addAction(self.erase_action)
        toolbar.addSeparator()
        toolbar.addWidget(QtWidgets.QLabel(" 画笔标签 "))
        self.brush_combo = QtWidgets.QComboBox()
        for value, text in BRUSH_LABELS:
            self.brush_combo.addItem(f"{text}（{value}）", value)
        self.brush_combo.currentIndexChanged.connect(self._on_brush_label_changed)
        toolbar.addWidget(self.brush_combo)
        toolbar.addWidget(QtWidgets.QLabel(" 半径(体素) "))
        self.radius_spin = QtWidgets.QSpinBox()
        self.radius_spin.setRange(1, 40)
        self.radius_spin.setValue(self._brush_radius)
        self.radius_spin.valueChanged.connect(self._on_brush_radius_changed)
        toolbar.addWidget(self.radius_spin)
        toolbar.addSeparator()
        toolbar.addAction(self.undo_action)
        toolbar.addAction(self.redo_action)
        toolbar.addSeparator()
        toolbar.addAction(self.rebuild_action)
        toolbar.addAction(self.reset_camera_action)
        toolbar.addSeparator()
        toolbar.addAction(self.clip_action)
        toolbar.addWidget(self.clip_slider)
        toolbar.addAction(self.export_action)

        self._shortcut_radius_dec = QtGui.QShortcut(QtGui.QKeySequence("["), self)
        self._shortcut_radius_dec.activated.connect(
            lambda: self.radius_spin.setValue(max(1, self.radius_spin.value() - 1))
        )
        self._shortcut_radius_inc = QtGui.QShortcut(QtGui.QKeySequence("]"), self)
        self._shortcut_radius_inc.activated.connect(
            lambda: self.radius_spin.setValue(self.radius_spin.value() + 1)
        )

        self._update_actions()

    # ==================================================================
    # 会话
    # ==================================================================
    def set_session(self, session) -> None:
        self.session = session
        for view in self.slice_views.values():
            view.set_session(session)
        self.tree.set_session(session)
        self.view3d.set_session(session)  # 先把网格算出来
        self.tree.update_stats()  # 再把体积/三角面刷进元素树（否则这两列一直是"—"）
        self.metrics_panel.set_session(session)
        self.metrics_panel.set_output_dir(self._case_output_dir())
        self.metrics_panel.set_coverage((session.case.meta.get("preprocess") or {}).get("coverage"))
        self._sync_clip_range()
        self._update_info_box()
        self._update_actions()
        self.setWindowTitle(
            f"口腔影像识别分割系统 OralSeg v{APP_VERSION}（规范 36 类）— 病例 {session.case.case_id}"
        )
        case = session.case
        prediction = case.meta.get("prediction") or {}
        if prediction:
            message = (
                f"已载入预测病例 {case.case_id}（两阶段模型组合结果，需人工复核）："
                f"{session.status_text()}"
            )
            flags = prediction.get("flag_messages") or prediction.get("flags") or []
            if flags:
                message += "　⚠ " + "；".join(str(v) for v in flags)
        else:
            message = f"已载入病例 {case.case_id}：{session.status_text()}"
        if str(case.meta.get("data_origin", "")).startswith("synthetic"):
            message += "　⚠ 合成演示数据：仅用于查看界面与联调，不得用于任何精度结论"
        warnings = case.meta.get("warnings") or []
        if warnings:
            message += "　提示：" + "；".join(warnings)
        self._set_status(message)

    # ==================================================================
    # 载入
    # ==================================================================
    def _open_case_dir(self) -> None:
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "选择病例文件夹（NIfTI 的 {case_id}_0000.nii.gz 或 DICOM 序列；标签可选）",
            self._last_dir,
        )
        if not directory:
            return
        self._last_dir = directory
        self._load(
            lambda: pipeline.run(directory, require_seg=False),
            f"载入病例目录 {directory}",
        )

    def _open_files(self) -> None:
        image_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择影像文件（{case_id}_0000.nii.gz）",
            self._last_dir,
            "NIfTI (*.nii.gz *.nii);;所有文件 (*)",
        )
        if not image_path:
            return
        self._last_dir = os.path.dirname(image_path)
        seg_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择已分割的标签文件（{case_id}_seg.nii.gz，可取消）",
            self._last_dir,
            "NIfTI (*.nii.gz *.nii);;所有文件 (*)",
        )
        seg = seg_path or None
        self._load(
            lambda: pipeline.open_files(image_path, seg),
            f"载入影像 {os.path.basename(image_path)}",
        )

    def load_demo(self) -> None:
        """载入合成演示病例（不读任何真实患者数据）。"""
        self._load(lambda: pipeline.load_demo_case(), "生成合成演示病例…")

    def _predict_new_case(self) -> None:
        image_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择待预测影像（已脱敏的单个 .nii.gz；DICOM 序列请通过「打开病例文件夹」导入并预处理）",
            self._last_dir,
            "NIfTI (*.nii.gz)",
        )
        if not image_path:
            return
        self._last_dir = os.path.dirname(image_path)
        self.predict_file(image_path)

    def predict_file(self, image_path: str, predictor=None) -> FunctionWorker | None:
        """后台运行分割模型，完成后把规范 36 类结果作为普通会话载入。"""
        if self._busy:
            self._set_status("已有任务在执行，请稍候…")
            return None
        prediction_root = os.path.join(self._output_root, "predictions")

        def _task(progress=None):
            return pipeline.predict_case(
                image_path,
                output_root=prediction_root,
                predictor=predictor,
                progress=progress,
            )

        return self._load(_task, "正在运行分割模型，请稍候…")

    def _load(self, fn, label: str) -> FunctionWorker | None:
        def _done(case) -> None:
            session = pipeline.build_session(case)
            self.set_session(session)

        return self._run_worker(label, fn, _done)

    # ==================================================================
    # 预处理（覆盖率判定 → 0.30 mm 重采样 → 归一化）
    # ==================================================================
    def _choose_plans(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择 nnU-Net plans.json（通常在模型权重包的 nnUNetTrainer__nnUNetPlans__3d_fullres 下）",
            self._last_dir,
            "JSON (*.json);;所有文件 (*)",
        )
        if not path:
            return
        try:
            config = preprocess.PreprocessConfig.from_plans(path)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self, "plans.json 无法解析", f"{type(exc).__name__}: {exc}"
            )
            return
        self._plans_path = path
        self._last_dir = os.path.dirname(path)
        self._set_status(
            f"已选择 plans.json：{os.path.basename(path)}　配方：间距 {config.target_spacing} mm、"
            f"归一化 {config.normalization}、数据 order={config.data_order}/标签 order={config.seg_order}"
        )

    def _preprocess_config(self) -> preprocess.PreprocessConfig:
        """用户选过 plans.json 时以模型配方为准；否则用随仓库的阈值/配方配置。"""
        if self._plans_path:
            return preprocess.default_config(plans_path=self._plans_path)
        return preprocess.default_config(config_path=self._config_path)

    def _preprocess(self) -> None:
        if self.session is None or self._busy:
            return
        case = self.session.case
        out_dir = os.path.join(self._output_root, f"{case.case_id}_preprocessed")

        def _fn(progress=None):
            config = self._preprocess_config()
            if progress:
                progress(5, "正在进行覆盖率判定…")
            new_case, report = preprocess.preprocess_case(case, config=config, write_dir=out_dir)
            if progress:
                progress(95, "整理预处理结果…")
            return report

        def _done(report) -> None:
            self.set_session(pipeline.build_session(report["case"]))
            coverage = report["coverage"]
            source = (
                f"plans.json（{os.path.basename(self._plans_path)}）"
                if self._plans_path
                else (self._config_path or "内置默认配方")
            )
            lines = [
                f"配方来源：{source}",
                f"配方指纹：{report['recipe_fingerprint']}　步骤：{' → '.join(report['pipeline_order'])}",
                (
                    f"重采样：{report['original']['spacing_mm']} → "
                    f"{report['resampled']['target_spacing_mm']} mm"
                    f"（形状 {report['original']['shape_zyx']} → {report['resampled']['new_shape_zyx']}）"
                ),
                (
                    f"归一化：{report['normalization'].get('scheme')}"
                    f"　mean={report['normalization'].get('mean')}"
                    f"　std={report['normalization'].get('std')}"
                    f"　scope={report['normalization'].get('scope')}"
                ),
                "",
            ]
            lines += [
                f"{name}：{value}" for name, value in preprocess.format_coverage_lines(coverage)
            ]
            if report.get("written"):
                lines += ["", "写出文件："] + [
                    f"  {entry['path']}（{entry['role']}）" for entry in report["written"]
                ]
            lines += [
                "",
                f"可复现指纹：{preprocess.reproducibility_hash(report['case'])}",
                "交给 nnUNetPredictor 的是「原始强度」文件（它会自行裁剪/归一化/重采样）；"
                "不要用 *_norm 版本喂它，否则会双重归一化。",
            ]
            if report.get("warnings"):
                lines += ["", "提示："] + [f"  - {item}" for item in report["warnings"]]
            self.metrics_panel.set_report_text("\n".join(lines))
            if coverage["verdict"] == "充分":
                self._set_status(
                    f"预处理完成：覆盖率判定【充分】，已写出 "
                    f"{len(report.get('written') or [])} 个文件"
                )
            else:
                codes = "、".join(str(item.get("code")) for item in coverage.get("reasons", []))
                self._set_status(
                    f"预处理完成：覆盖率判定【不充分】（{codes}），建议按报告提示复核影像完整性或重新扫描"
                )

        return self._run_worker("预处理中…", _fn, _done)

    # ==================================================================
    # 异步任务
    # ==================================================================
    def _run_worker(self, label: str, fn, on_result) -> FunctionWorker | None:
        if self._busy:
            self._set_status("已有任务在执行，请稍候…")
            return None
        self._busy = True
        self.metrics_panel.set_busy(True)
        self.metrics_panel.set_progress(0, label)
        self._update_actions()
        worker = FunctionWorker(fn, parent=self)
        worker.progressed.connect(self._on_progress)
        worker.completed.connect(on_result)
        worker.failed.connect(self._on_worker_error)
        worker.cancelled.connect(self._on_worker_cancelled)
        worker.finished.connect(self._on_worker_finished)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()
        return worker

    def _on_worker_cancelled(self, message: str) -> None:
        """取消不是错误：只更新状态栏，不弹模态框（否则会挡住自动退出/截图流程）。"""
        self._set_status(str(message))

    def _on_progress(self, percent: int, text: str) -> None:
        self.metrics_panel.set_progress(percent, text or "")
        if text:
            self.statusBar().showMessage(text)

    def _on_worker_error(self, message: str) -> None:
        self._set_status("任务失败：" + message.splitlines()[0])
        self.metrics_panel.set_status("任务失败")
        if not self._silent_errors:
            QtWidgets.QMessageBox.critical(self, "任务失败", message)

    def _on_worker_finished(self) -> None:
        self._busy = False
        self._worker = None
        self.metrics_panel.set_busy(False)
        self._update_actions()
        if self._closing_after_worker:
            self._closing_after_worker = False
            self.close()

    # ==================================================================
    # 交互响应
    # ==================================================================
    def _on_crosshair(self, axis: int, row: int, col: int) -> None:
        from ..undo import plane_to_voxel

        view = self.slice_views[axis]
        z, y, x = plane_to_voxel(axis, view.canvas.index, row, col)
        self._crosshair = (z, y, x)
        for other_axis, other in self.slice_views.items():
            other.set_crosshair_zyx(z, y, x)
        self._update_info_box()

    def _on_slice_step(self, axis: int, delta: int) -> None:
        view = self.slice_views[axis]
        view.step(delta)
        if view.canvas.crosshair:
            self._on_crosshair(axis, *view.canvas.crosshair)

    def _on_stroke_finished(self) -> None:
        self._after_edit("已提交画笔修正，正在更新网格…")
        self._rebuild_meshes(silent=True)

    def _on_visibility(self, label: int, visible: bool) -> None:
        if self.session is None:
            return
        self.session.set_visible(label, visible)
        self.view3d.update_visibility(label)
        self.tree.update_stats()
        self._update_info_box()
        self._set_status(f"{label_name(label)}：{'显示' if visible else '隐藏'}")

    def _set_all_visible(self, visible: bool) -> None:
        """批量显隐（元素树的复选框同步更新）。"""
        if self.session is None:
            return
        for label in self.session.element_values():
            self.session.set_visible(label, visible)
            self.view3d.update_visibility(label)
        self.tree.update_stats()
        self._update_info_box()
        self._set_status("已全部显示" if visible else "已全部隐藏")

    def _focus_element(self, label: int) -> None:
        if self.session is None:
            return
        if not self.session.mesh_for(label):
            self._set_status(f"{label_name(label)} 没有网格（该标签没有体素）")
            return
        self.session.set_visible(label, True)
        self.tree.update_stats()
        self.view3d.update_visibility(label)
        self.view3d.reset_camera()
        self._set_status(f"已定位到 {label_name(label)}")

    def _set_mode(self, mode: str) -> None:
        self._mode = mode
        for view in self.slice_views.values():
            view.set_mode(mode)
        hints = {
            MODE_NAVIGATE: "浏览模式：左键设置十字线，滚轮翻页",
            MODE_BRUSH: f"画笔模式：左键拖动把体素改为 {label_name(self._brush_label)}（松开左键记一步）",
            MODE_ERASE: "橡皮模式：左键拖动把体素擦回背景（松开左键记一步）",
        }
        self._set_status(hints.get(mode, mode))
        self._update_info_box()

    def _on_brush_label_changed(self, index: int) -> None:
        self._brush_label = int(self.brush_combo.itemData(index) or 1)
        self._apply_brush_settings()

    def _on_brush_radius_changed(self, value: int) -> None:
        self._brush_radius = int(value)
        self._apply_brush_settings()

    def _apply_brush_settings(self) -> None:
        for view in self.slice_views.values():
            view.set_brush(self._brush_radius, self._brush_label)
        self._update_info_box()

    def _reset_window_level(self) -> None:
        for view in self.slice_views.values():
            view.canvas.reset_window_level()
        self._set_status("已按影像 1%/99% 分位重置窗宽窗位")

    # -- 剖切显示 ---------------------------------------------------------
    def _sync_clip_range(self) -> None:
        if self.session is None:
            self.clip_slider.setRange(0, 0)
            return
        count = int(self.session.case.shape[0])
        self.clip_slider.blockSignals(True)
        self.clip_slider.setRange(0, max(0, count - 1))
        self.clip_slider.setValue(count // 2)
        self.clip_slider.blockSignals(False)
        if self.clip_action.isChecked():
            self._apply_clip()

    def _on_clip_toggled(self, checked: bool) -> None:
        self.clip_slider.setEnabled(bool(checked))
        self._apply_clip()

    def _on_clip_value_changed(self, _value: int) -> None:
        if self.clip_action.isChecked():
            self._apply_clip()

    def _apply_clip(self) -> None:
        if self.session is None:
            return
        spacing_z = float(self.session.case.spacing[0])
        origin_z = float((self.session.case.origin or (0.0, 0.0, 0.0))[2])
        value_mm = origin_z + self.clip_slider.value() * spacing_z
        self.view3d.set_clip(self.clip_action.isChecked(), value_mm)
        if self.clip_action.isChecked():
            self._set_status(f"剖切（轴位）：z = {value_mm:.2f} mm（切片 {self.clip_slider.value()}）")

    def _undo(self) -> None:
        if self.session is None:
            return
        if not self.session.undo():
            self._set_status("没有可撤销的修正")
            return
        self._after_edit(f"已撤销一笔（剩余可撤销 {self.session.editor.undo_depth} 步）")

    def _redo(self) -> None:
        if self.session is None:
            return
        if not self.session.redo():
            self._set_status("没有可重做的修正")
            return
        self._after_edit(f"已重做一笔（可撤销 {self.session.editor.undo_depth} 步）")

    def _after_edit(self, message: str) -> None:
        for view in self.slice_views.values():
            view.refresh_display()
        self.tree.update_stats()
        self._update_info_box()
        self._update_actions()
        self._set_status(message)

    def _refresh_metrics(self) -> None:
        if self.session is None:
            return
        self.session.ensure_metrics(force=True)
        self.metrics_panel.refresh()
        self.tree.update_stats()
        self._set_status(
            f"指标已重算（{self.session.metrics_seconds:.2f} s）"
        )

    def _rebuild_meshes(self, silent: bool = False) -> None:
        if self.session is None or self._busy:
            return
        session = self.session

        def _fn(progress=None):
            """逐标签重算：既能报告进度，也能在取消时尽快停下。"""
            labels = session.element_values()
            session.invalidate_meshes()
            total = max(1, len(labels))
            meshes: dict = {}
            for index, label in enumerate(labels):
                if progress:
                    progress(int(100 * index / total), f"正在提取等值面：{label_name(label)}…")
                meshes.update(session.element_meshes([int(label)]))
            if progress:
                progress(95, "正在更新三维视图…")
            return meshes

        def _done(meshes) -> None:
            self.view3d.refresh(reset_camera=not silent)
            self.tree.update_stats()
            total = sum(int(mesh.n_cells) for mesh in meshes.values())
            self._set_status(f"网格已更新：{len(meshes)} 个元素，合计 {total:,} 个三角面")
            self._update_info_box()

        self._run_worker("重算网格…", _fn, _done)

    # ==================================================================
    # 导出
    # ==================================================================
    def _case_output_dir(self) -> str:
        case_id = self.session.case.case_id if self.session else "（病例代号）"
        return os.path.join(self._output_root, case_id)

    def _choose_output_dir(self) -> None:
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择导出根目录（将在其下建立 {case_id}/ 子目录）", self._output_root
        )
        if not directory:
            return
        self._output_root = directory
        self.metrics_panel.set_output_dir(self._case_output_dir())

    def _export(self) -> FunctionWorker | None:
        """底部按钮 / 文件菜单 / 工具栏 / Ctrl+E：后台导出当前病例全部产物。"""
        return self._export_elements(None)

    def _export_element(self, label: int) -> FunctionWorker | None:
        """元素树右键菜单：只后台导出该标签元素的 STL 模型。"""
        return self._export_elements([element_key(int(label))], label=int(label))

    def _export_elements(self, elements: list[str] | None, label: int | None = None) -> FunctionWorker | None:
        """所有导出入口共用的异步导出链路（后台线程 + 进度 + 错误反馈）。

        旧实现误把 ``out_dir`` 作为第 4 个位置参数传给只接收 3 个参数的
        ``_run_worker``，在 Qt 槽内抛 TypeError；windowed exe 无控制台所以完全静默。
        这里用带 ``progress`` 回调的闭包调用 ``session.export``，由 FunctionWorker
        自动注入进度/取消回调，并由 ``_run_worker`` 正确接收参数。
        """
        if self.session is None:
            self._set_status("请先载入病例再导出")
            return None
        if self._busy:
            self._set_status("已有任务在执行，请稍候…")
            return None
        session = self.session
        case = session.case
        if not case.has_seg:
            self._set_status("该病例没有标签，无法导出网格与分元素文件")
            return None
        out_dir = self._output_root
        if elements is not None:
            target = label_name(label) if label is not None else "、".join(elements)
            title = "单个元素导出完成"
            label_text = f"正在导出单个元素：{target}…"
        else:
            title = "导出完成"
            label_text = "导出中：准备写出 STL 与报告…"

        def _task(progress=None):
            return session.export(out_dir, elements=elements, progress=progress)

        def _done(result: dict) -> None:
            self.metrics_panel.set_check_report(result["report"])
            self.metrics_panel.set_output_dir(result["output_dir"])
            files = result["files"]
            verdict = result["report"].get("verdict", "")
            self._set_status(f"已导出 {len(files)} 个文件：{verdict}")
            lines = [f"输出目录：{result['output_dir']}", "", f"总判定：{verdict}", "", "文件："]
            for entry in files[:40]:
                lines.append("  " + str(entry.get("path")))
            if len(files) > 40:
                lines.append(f"  ……（共 {len(files)} 个）")
            unverified = result["report"].get("unverified")
            if unverified:
                lines += ["", f"未验证项（不得当作通过）：{unverified}"]
            lines += ["", DISCLAIMER]
            if not self._silent_errors:
                QtWidgets.QMessageBox.information(self, title, "\n".join(lines))

        return self._run_worker(label_text, _task, _done)

    # ==================================================================
    # 状态与提示
    # ==================================================================
    def _set_status(self, message: str) -> None:
        self.statusBar().showMessage(str(message))
        self.metrics_panel.set_status(str(message))

    def _update_info_box(self) -> None:
        if self.session is None:
            notice = ""
            if self._startup_notice:
                notice = (
                    "<div style='color:#ff9e80'>启动提示："
                    + self._startup_notice.replace("<", "&lt;").replace("\n", "<br>")
                    + "</div><br>"
                )
            self.info_box.setText(
                notice
                + "<b>尚未载入病例</b><br><br>"
                "快捷键：Ctrl+O 打开病例文件夹 · Ctrl+D 载入合成演示数据<br>"
                "需要从影像开始？「文件 → 用现有模型预测新病例…」会在后台运行分割模型并载入结果<br>"
                "V 浏览 · B 画笔 · E 橡皮 · Ctrl+Z 撤销 · M 重算网格 · R 重置三维视角 · Ctrl+E 导出<br><br>"
                "采用规范 36 类标签：0 背景；1–32 逐颗 FDI 牙；33 上颌骨；"
                "34 下颌骨；35/36 左右牙槽管<br>"
                "界面提供分割结果浏览、修正、可视化与几何测量：<br>"
                "逐颗牙可分别选择/导出，精度因牙位而异，不承诺逐牙临床精度<br>"
                "上颌骨、牙槽管仅作可视化参考，精度未承诺；不做病变识别，不给治疗建议"
            )
            return
        case = self.session.case
        prediction = case.meta.get("prediction") or {}
        prediction_html = ""
        if prediction:
            prediction_flags = prediction.get("flag_messages") or []
            if prediction_flags:
                flag_html = "<span style='color:#ff9e80'>⚠ " + "；".join(
                    str(v) for v in prediction_flags
                ) + "</span>"
            else:
                flag_html = (
                    "已生成规范 36 类标签；未触发结构性空输出警告，"
                    "但仍须人工复核，不代表精度达标。"
                )
            prediction_html = (
                "<div style='color:#9ad0ff'><b>模型预测：</b>两阶段模型组合结果（逐牙模型 + 颌骨/牙槽管模型，"
                "未经人工修正；上颌骨与牙槽管仅作可视化参考，右牙槽管不可靠）</div>"
                f"<div>{flag_html}</div><br>"
            )
        mode_text = {
            MODE_NAVIGATE: "浏览",
            MODE_BRUSH: f"画笔→{label_name(self._brush_label)}",
            MODE_ERASE: "橡皮",
        }[self._mode]
        rows = self.session.element_rows()
        element_lines = "".join(
            f"<tr><td style='padding-right:6px'>{row['name']}</td>"
            f"<td align='right'>{row['volume_mm3'] if row['volume_mm3'] is not None else '—'}</td>"
            f"<td align='right'>{row['triangles'] or '—'}</td></tr>"
            for row in rows
        )
        self.info_box.setText(
            prediction_html
            + f"<b>病例 {case.case_id}</b>（{case.shape[0]}×{case.shape[1]}×{case.shape[2]}，"
            f"间距 {'/'.join(f'{v:.2f}' for v in case.spacing)} mm）<br>"
            f"十字线 (z,y,x) = {self._crosshair}<br>"
            f"模式：{mode_text}　画笔半径 {self._brush_radius} 体素<br>"
            f"可撤销 {self.session.editor.undo_depth} 步 · 累计修正 "
            f"{len(self.session.patch_manifest())} 笔<br>"
            f"<table><tr><th align='left'>元素</th><th>体积 mm³</th><th>三角面</th></tr>"
            f"{element_lines}</table>"
            "<br><span style='color:#ffd479'>规范 36 类：逐颗牙独立且可分别导出，但精度因牙位而异；"
            "上颌骨、牙槽管仅作可视化参考、精度未承诺；本界面不做病变识别，不给治疗建议。</span>"
        )

    def _update_actions(self) -> None:
        has_session = self.session is not None
        has_seg = bool(has_session and self.session.case.has_seg)
        can_edit = has_seg and not self._busy
        for action in (self.export_action, self.rebuild_action):
            action.setEnabled(bool(has_seg) and not self._busy)
        for action in (self.brush_action, self.erase_action, self.navigate_action):
            action.setEnabled(can_edit)
        # 后台任务期间关掉画布编辑：否则网格缓存会与标签版本不一致
        for view in self.slice_views.values():
            view.set_editable(can_edit)
        self.undo_action.setEnabled(bool(can_edit and self.session.editor.can_undo))
        self.redo_action.setEnabled(bool(can_edit and self.session.editor.can_redo))
        self.reset_camera_action.setEnabled(bool(has_session and not self._busy))
        self.reset_window_action.setEnabled(bool(has_session))
        if not (has_session and not self._busy) and self.clip_action.isChecked():
            self.clip_action.setChecked(False)
        self.clip_action.setEnabled(bool(has_session and not self._busy))
        self.show_all_button.setEnabled(can_edit)
        self.hide_all_button.setEnabled(can_edit)
        self.open_dir_action.setEnabled(not self._busy)
        self.open_files_action.setEnabled(not self._busy)
        self.predict_action.setEnabled(not self._busy)
        self.demo_action.setEnabled(not self._busy)
        self.preprocess_action.setEnabled(bool(has_session) and not self._busy)
        self.plans_action.setEnabled(not self._busy)

    def set_startup_notice(self, message: str) -> None:
        """启动阶段失败时的可读提示（不用模态框，避免挡住自动化/截图流程）。"""
        self._startup_notice = str(message)
        if self._startup_notice:
            first_line = self._startup_notice.splitlines()[0]
            self._set_status(f"启动提示：{first_line}")
        self._update_info_box()

    def _about(self) -> None:
        QtWidgets.QMessageBox.information(
            self,
            "关于 OralSeg",
            f"口腔影像识别分割系统 OralSeg v{APP_VERSION}\n\n"
            "· 提供三视图切片、三维网格、分元素显隐、画笔修正、撤销/重做与模型导出\n"
            "· 采用规范 36 类统一输出：逐颗牙可分别选择与导出，上颌骨、下颌骨与牙槽管分别标注\n"
            "· 可打开 NIfTI 或 DICOM 序列（标签可选），执行覆盖率判定、0.30 mm 重采样与强度归一化并写出\n"
            "· 可在「文件 → 用现有模型预测新病例…」对已脱敏的单个 .nii.gz 运行分割，"
            "结果自动载入为规范 36 类病例\n"
            "· 预测结果来自逐牙模型与颌骨/牙槽管模型的组合；后处理只清理明显孤立碎片，需人工复核，"
            "上颌骨与牙槽管仅作可视化参考，模型精度以验证报告为准\n"
            "· 壁厚与自交验证尚未接入；导出结果为三维模型与几何测量参考\n\n"
            + DISCLAIMER,
        )

    # ==================================================================
    def closeEvent(self, event) -> None:  # noqa: N802
        worker = self._worker
        if worker is not None and worker.isRunning():
            worker.cancel()
            if not worker.wait(5000):
                # 线程仍在跑：拒绝这次关闭，等它结束后自动再关（否则会 0xC0000409 崩溃）
                self._closing_after_worker = True
                self._set_status("后台任务正在结束，完成后将自动关闭窗口…")
                event.ignore()
                return
        super().closeEvent(event)
