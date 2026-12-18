r"""应用程序入口：``python run_gui.py`` 或 ``python -m oral_segmentation.ui.app``。

支持无界面自检（便于课程环境里做冒烟测试与截图留证）：

.. code-block:: text

    python run_gui.py --demo --offscreen --screenshot out\demo.png --exit-after 3
"""

from __future__ import annotations

import argparse
import os
import sys

DARK_STYLE = """
QWidget { background: #1f1f23; color: #e6e6e6; }
QMenuBar, QMenu, QToolBar, QStatusBar { background: #26262b; color: #e6e6e6; }
QLineEdit, QComboBox, QSpinBox, QTableWidget, QTreeWidget, QPlainTextEdit, QTextEdit {
    background: #2a2a30; color: #e6e6e6; selection-background-color: #3d5a80;
}
QPushButton { background: #34343c; color: #e6e6e6; padding: 4px 10px; border-radius: 3px; }
QPushButton:hover { background: #3f3f49; }
QPushButton:disabled { color: #7a7a7a; }
QHeaderView::section { background: #2f2f36; color: #dcdcdc; }
QProgressBar { background: #2a2a30; border: 1px solid #3a3a42; }
QProgressBar::chunk { background: #4f7cac; }
QSplitter::handle { background: #2a2a30; }
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_gui.py",
        description="口腔影像识别分割系统 · 桌面图形界面（无界面批量处理请用 OralSegCli）",
    )
    parser.add_argument(
        "--case-dir",
        help="病例目录（NIfTI 的 {case_id}_0000.nii.gz 或 DICOM 序列；分割标签可选）",
    )
    parser.add_argument("--image", help="直接指定影像文件（.nii.gz）")
    parser.add_argument("--seg", help="直接指定已分割的标签文件（可省略）")
    parser.add_argument("--case-id", help="显式指定 ASCII 病例代号（默认从文件名推导）")
    parser.add_argument("--demo", action="store_true", help="载入合成演示数据（不读真实患者数据）")
    parser.add_argument("--output-dir", help="导出根目录（默认使用用户数据目录下的 output）")
    parser.add_argument("--offscreen", action="store_true", help="使用 offscreen 平台（无显示器环境）")
    parser.add_argument("--screenshot", help="启动后截图到指定文件（用于留证）")
    parser.add_argument("--exit-after", type=float, default=3.0, help="配合 --screenshot：截图后退出前的等待秒数")
    parser.add_argument("--version", action="store_true", help="打印版本与冻结接口标识后退出")
    auto = parser.add_mutually_exclusive_group()
    auto.add_argument(
        "--auto-preprocess",
        action="store_true",
        help="验收用：对已载入病例触发后台预处理，完成后退出（0=成功）",
    )
    auto.add_argument(
        "--auto-predict",
        metavar="IMAGE",
        help="验收用：启动后触发后台预测该 .nii.gz，完成后退出（0=成功）",
    )
    auto.add_argument(
        "--auto-export",
        action="store_true",
        help="验收用：对已载入的规范 36 类病例触发后台 STL 导出（与底部导出按钮同一槽），完成后退出（0=成功）",
    )
    auto.add_argument(
        "--auto-export-element",
        type=int,
        metavar="LABEL",
        help="验收用：对已载入病例仅导出单个标签值（如 27 或 34）的 STL 模型，完成后退出（0=成功）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.version:
        from ..version import version_info

        info = version_info()
        print(f"{info['app_name']} {info['app_version']}（接口 {info['interface_version']}）")
        for key, value in info.items():
            if key not in ("app_name", "app_version", "interface_version"):
                print(f"{key}: {value}")
        return 0

    if args.offscreen:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6 import QtCore, QtGui, QtWidgets

    from .. import pipeline
    from .main_window import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("口腔影像识别分割系统 OralSeg")
    app.setStyleSheet(DARK_STYLE)
    app.setStyle("Fusion")

    session = None
    startup_error = None
    try:
        if args.image:
            case = pipeline.open_files(args.image, args.seg, case_id=args.case_id)
            session = pipeline.build_session(case)
        elif args.case_dir:
            case = pipeline.run(args.case_dir, case_id=args.case_id, require_seg=False)
            session = pipeline.build_session(case)
        elif args.demo:
            session = pipeline.build_session(pipeline.load_demo_case())
    except Exception as exc:  # 启动阶段的失败要可读，而不是闪退
        startup_error = f"{type(exc).__name__}: {exc}"
        print(f"启动失败：{startup_error}", file=sys.stderr)

    auto_mode = bool(
        args.auto_preprocess or args.auto_predict or args.auto_export
        or args.auto_export_element is not None
    )
    if auto_mode and startup_error:
        print(f"自动验收任务未启动：{startup_error}", file=sys.stderr)
        return 2

    window = MainWindow(session=session, output_dir=args.output_dir)
    if startup_error:
        # 不用模态框挡在启动流程前面：先把提示写进窗口，模态框延后到事件循环里
        window.set_startup_notice(
            startup_error + "\n界面以「未载入病例」状态打开。"
        )
    window.show()

    def _save_evidence() -> None:
        if not args.screenshot:
            return
        QtWidgets.QApplication.processEvents()
        pixmap = window.grab()
        ok = pixmap.save(args.screenshot)
        print(f"screenshot saved={ok} path={args.screenshot} size={pixmap.width()}x{pixmap.height()}")
        stem, ext = os.path.splitext(args.screenshot)
        three_d_path = f"{stem}_3d{ext or '.png'}"
        try:
            saved_3d = window.view3d.screenshot(three_d_path)
            print(f"3d screenshot saved={saved_3d} path={three_d_path}")
        except Exception as exc:  # pragma: no cover
            print(f"3d screenshot failed: {type(exc).__name__}: {exc}")

    if auto_mode:
        window._silent_errors = True
        state = {"ok": False}

        def _finish_auto() -> None:
            _save_evidence()
            code = 0 if state["ok"] else 1
            print(f"auto task finished ok={state['ok']} exit={code}")
            app.exit(code)

        def _on_auto_done(*_args) -> None:
            state["ok"] = True

        def _start_auto() -> None:
            if args.auto_preprocess:
                worker = window._preprocess()
            elif args.auto_export:
                # 走与底部导出按钮/菜单一致的槽：QAction.triggered 的 bool 被 _export 忽略
                window.export_action.trigger()
                worker = window._worker
            elif args.auto_export_element is not None:
                # 与元素树右键“导出该元素模型”同一槽
                worker = window._export_element(int(args.auto_export_element))
            else:
                worker = window.predict_file(args.auto_predict)
            if worker is None:
                print("自动验收任务未能启动（已有任务在运行或未载入病例）", file=sys.stderr)
                app.exit(2)
                return
            worker.completed.connect(_on_auto_done)
            worker.finished.connect(lambda: QtCore.QTimer.singleShot(300, _finish_auto))

        # 等事件循环开始、初始病例渲染完成后再触发后台任务
        QtCore.QTimer.singleShot(800, _start_auto)
    elif args.screenshot:

        def _capture() -> None:
            _save_evidence()
            app.quit()

        # 计时器必须在这里注册：早于任何模态框，否则 --screenshot 会一直卡住
        QtCore.QTimer.singleShot(int(max(0.5, args.exit_after) * 1000), _capture)

    if startup_error:
        QtCore.QTimer.singleShot(
            0,
            lambda: QtWidgets.QMessageBox.critical(
                window, "启动失败", startup_error + "\n\n界面以「未载入病例」状态打开。"
            ),
        )

    return app.exec()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
