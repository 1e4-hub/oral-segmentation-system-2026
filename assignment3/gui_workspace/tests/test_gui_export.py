"""GUI 导出链路回归：底部按钮/菜单动作真实落盘、进度条、右键单元素 STL。"""

from __future__ import annotations

import os
import time

import pytest

pytest.importorskip("PySide6")

from PySide6 import QtCore, QtWidgets  # noqa: E402

from oral_segmentation import pipeline  # noqa: E402
from oral_segmentation.synthetic import make_synthetic_case  # noqa: E402
from oral_segmentation.ui.element_tree import ElementTree  # noqa: E402
from oral_segmentation.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture()
def session():
    return pipeline.build_session(
        make_synthetic_case(case_id="case001", shape=(40, 80, 80), with_metrics=True)
    )


def _dialogs(monkeypatch):
    messages: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda *args, **kwargs: messages.append(("information", str(args[1]), str(args[2]))),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        lambda *args, **kwargs: messages.append(("critical", str(args[1]), str(args[2]))),
    )
    return messages


def _wait_idle(window: MainWindow, timeout: float = 180.0) -> None:
    deadline = time.time() + timeout
    while window._busy and time.time() < deadline:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.01)
    QtWidgets.QApplication.processEvents()
    assert window._busy is False and window._worker is None


def test_export_button_runs_in_background_writes_all_products_and_shows_progress(
    qapp, session, case_tmp, monkeypatch
):
    """底部「导出 STL / 分元素文件」按钮必须真实写出产物并驱动进度条。"""
    messages = _dialogs(monkeypatch)
    out_root = case_tmp / "button_out"
    window = MainWindow(session=session, output_dir=str(out_root))
    window.show()
    events: list[tuple[int, str]] = []
    window.metrics_panel.export_button.click()
    worker = window._worker
    assert worker is not None and window._busy is True
    assert window.metrics_panel.progress.isVisible()
    assert window.metrics_panel.progress.value() == 0
    assert window.metrics_panel.export_button.isEnabled() is False
    worker.progressed.connect(lambda percent, text: events.append((int(percent), str(text))))

    saw_updated_progress = False
    deadline = time.time() + 180.0
    while window._busy and time.time() < deadline:
        QtWidgets.QApplication.processEvents()
        if events and window.metrics_panel.progress.isVisible():
            if window.metrics_panel.progress.value() == events[-1][0] and events[-1][0] > 0:
                saw_updated_progress = True
        time.sleep(0.005)
    QtWidgets.QApplication.processEvents()
    assert window._busy is False and window._worker is None
    assert not [entry for entry in messages if entry[0] == "critical"], messages
    assert any(entry[0] == "information" and entry[1] == "导出完成" for entry in messages)
    assert window.metrics_panel.progress.isVisible() is False
    assert window.metrics_panel.export_button.isEnabled() is True

    case_dir = out_root / "case001"
    stls = sorted(path.name for path in (case_dir / "mesh").glob("*.stl"))
    assert len(stls) == 36
    assert {"tooth_11.stl", "mandible.stl", "maxilla.stl"} <= set(stls)
    assert (case_dir / "metrics.json").is_file()
    assert (case_dir / "check_report.json").is_file()
    assert (case_dir / "case001_seg.nii.gz").is_file()
    assert all((case_dir / "mesh" / name).stat().st_size > 100 for name in stls)
    assert "已导出" in window.statusBar().currentMessage()
    assert "水密" in window.metrics_panel.report.toPlainText()

    assert events, "导出没有通过 FunctionWorker 报告进度"
    percentages = [percent for percent, _ in events]
    assert percentages == sorted(percentages), "进度条百分比不应回退"
    assert max(percentages) == 100
    assert any("正在提取等值面" in text for _, text in events)
    assert any("正在写出 STL" in text for _, text in events)
    assert any("正在校验网格" in text for _, text in events)
    assert sum("正在写出 STL" in text for _, text in events) == 36
    assert saw_updated_progress, "导出期间界面进度条未随进度更新"
    window.close()


def test_export_action_menu_toolbar_path_writes_files(qapp, session, case_tmp, monkeypatch):
    """文件菜单/工具栏的导出 QAction 也必须走通同一条导出链路。"""
    messages = _dialogs(monkeypatch)
    out_root = case_tmp / "action_out"
    window = MainWindow(session=session, output_dir=str(out_root))
    window.show()
    assert window.export_action in window.menuBar().actions()[0].menu().actions()
    window.export_action.trigger()
    assert window._worker is not None and window._busy is True
    _wait_idle(window)
    assert not [entry for entry in messages if entry[0] == "critical"], messages
    assert any(entry[1] == "导出完成" for entry in messages)
    case_dir = out_root / "case001"
    assert len(list((case_dir / "mesh").glob("*.stl"))) == 36
    assert (case_dir / "check_report.json").is_file()
    window.close()


def test_element_tree_context_menu_emits_export_for_only_the_clicked_element(qapp, session, monkeypatch):
    tree = ElementTree()
    tree.set_session(session)
    tree.resize(900, 1200)
    tree.show()
    tree.expandAll()
    item = tree._items[27]  # 牙 43
    tree.scrollToItem(item)
    QtWidgets.QApplication.processEvents()
    rect = tree.visualItemRect(item)
    assert rect.isValid(), "测试需要可见的元素行"
    captured: dict[str, object] = {}

    def fake_exec(menu, *args, **kwargs):
        action = next(a for a in menu.actions() if a.objectName() == "exportElementAction")
        captured["text"] = action.text()
        return action

    monkeypatch.setattr(tree, "_exec_menu", fake_exec)
    received: list[int] = []
    tree.exportElementRequested.connect(received.append)
    tree._show_context_menu(rect.center())
    assert received == [27]
    assert "牙 43" in str(captured.get("text"))

    # 分组标题行不给导出菜单
    group = tree.topLevelItem(0)
    group_rect = tree.visualItemRect(group)

    def _must_not_open(*args, **kwargs):
        pytest.fail("分组标题不应弹出导出菜单")

    monkeypatch.setattr(tree, "_exec_menu", _must_not_open)
    tree._show_context_menu(group_rect.center())
    assert received == [27]
    tree.close()


def test_main_window_right_click_exports_single_element_and_full_export_still_complete(
    qapp, session, case_tmp, monkeypatch
):
    """右键导出只写该元素的 STL；随后整例导出仍能补全全部 36 个元素（缓存不被破坏）。"""
    messages = _dialogs(monkeypatch)
    out_root = case_tmp / "single_out"
    window = MainWindow(session=session, output_dir=str(out_root))
    window.resize(1680, 980)
    window.show()
    window.tree.expandAll()
    window.tree.scrollToItem(window.tree._items[27])
    QtWidgets.QApplication.processEvents()
    rect = window.tree.visualItemRect(window.tree._items[27])
    assert rect.isValid()

    def fake_exec(menu, *args, **kwargs):
        return next(a for a in menu.actions() if a.objectName() == "exportElementAction")

    monkeypatch.setattr(window.tree, "_exec_menu", fake_exec)
    events: list[tuple[int, str]] = []
    window.tree._show_context_menu(rect.center())
    worker = window._worker
    assert worker is not None and window._busy is True
    worker.progressed.connect(lambda percent, text: events.append((int(percent), str(text))))
    _wait_idle(window)
    assert not [entry for entry in messages if entry[0] == "critical"], messages
    assert any(
        entry[1] == "单个元素导出完成" and "tooth_43.stl" in entry[2] for entry in messages
    )
    case_dir = out_root / "case001"
    mesh_dir = case_dir / "mesh"
    assert sorted(path.name for path in mesh_dir.glob("*.stl")) == ["tooth_43.stl"]
    assert (mesh_dir / "tooth_43.stl").stat().st_size > 100
    report = __import__("json").loads((case_dir / "check_report.json").read_text(encoding="utf-8"))
    assert list(report["elements"]) == ["tooth_43"]
    assert events and events[-1][0] == 100
    assert any("正在提取等值面" in text and "牙 43" in text for _, text in events)
    assert any("正在写出 STL" in text and "tooth_43.stl" in text for _, text in events)

    # 同一会话随后导整整例：原本只补算了 1 个网格，不能因此漏掉其他 35 个
    messages.clear()
    window.metrics_panel.export_button.click()
    assert window._worker is not None and window._busy is True
    _wait_idle(window)
    assert not [entry for entry in messages if entry[0] == "critical"], messages
    assert any(entry[1] == "导出完成" for entry in messages)
    assert len(list(mesh_dir.glob("*.stl"))) == 36
    window.close()


def test_export_entry_methods_return_started_worker_for_automation(qapp, session, case_tmp, monkeypatch):
    """--auto-export / --auto-export-element 依赖槽返回已启动的 worker，不能只启动不返回。"""
    messages = _dialogs(monkeypatch)
    out_root = case_tmp / "auto_out"
    window = MainWindow(session=session, output_dir=str(out_root))
    window.show()
    worker = window._export_element(34)
    assert worker is not None and worker is window._worker and window._busy is True
    _wait_idle(window)
    assert not [entry for entry in messages if entry[0] == "critical"], messages
    assert sorted(path.name for path in (out_root / "case001" / "mesh").glob("*.stl")) == ["mandible.stl"]

    messages.clear()
    worker = window._export()
    assert worker is not None and worker is window._worker and window._busy is True
    _wait_idle(window)
    assert not [entry for entry in messages if entry[0] == "critical"], messages
    assert len(list((out_root / "case001" / "mesh").glob("*.stl"))) == 36
    window.close()


def test_export_requires_loaded_case_and_seg_without_spawning_worker(qapp, case_tmp, monkeypatch):
    messages = _dialogs(monkeypatch)
    window = MainWindow(session=None, output_dir=str(case_tmp / "empty_out"))
    window._export()
    assert window._worker is None
    assert "请先载入病例" in window.statusBar().currentMessage()
    window.close()
    assert messages == []


def test_right_click_export_does_not_start_while_busy(qapp, session, case_tmp, monkeypatch):
    messages = _dialogs(monkeypatch)
    window = MainWindow(session=session, output_dir=str(case_tmp / "busy_out"))
    window._busy = True
    assert window._export() is None
    assert "已有任务在执行" in window.statusBar().currentMessage()
    window._busy = False
    window.close()
    assert messages == []
