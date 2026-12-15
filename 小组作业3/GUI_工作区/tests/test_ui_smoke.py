"""界面冒烟测试（offscreen 平台）：装配、切片绘制、显隐、撤销、导出。

测试环境默认关闭 VTK 三维窗口（``ORAL_SEG_DISABLE_3D=1``，见 conftest.py），
因为 offscreen 平台没有原生窗口句柄；网格提取与导出仍被 test_extract /
test_exporter 完整覆盖。三维视图在有显示器的环境里由 ``run_gui.py`` 实测。
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from oral_segmentation import pipeline  # noqa: E402
from oral_segmentation.case_model import DISCLAIMER  # noqa: E402
from oral_segmentation.synthetic import make_synthetic_case  # noqa: E402
from oral_segmentation.ui.element_tree import ElementTree  # noqa: E402
from oral_segmentation.ui.main_window import MainWindow  # noqa: E402
from oral_segmentation.ui.slice_view import (  # noqa: E402
    MODE_BRUSH,
    MODE_ERASE,
    MODE_NAVIGATE,
    SliceCanvas,
)
from oral_segmentation.undo import AXIS_X, AXIS_Y, AXIS_Z, stamp_disk, take_plane  # noqa: E402

SMALL = (40, 80, 80)


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture()
def session():
    return pipeline.build_session(
        make_synthetic_case(case_id="case001", shape=SMALL, with_metrics=True)
    )


# --------------------------------------------------------------------------
# 三视图切片
# --------------------------------------------------------------------------


def test_slice_canvas_paints_image_and_label_overlay(qapp, session):
    canvas = SliceCanvas(AXIS_Z)
    canvas.set_session(session)
    canvas.resize(320, 320)
    image = canvas.grab().toImage()
    colors = {
        image.pixelColor(x, y).getRgb()
        for x in range(0, image.width(), 6)
        for y in range(0, image.height(), 6)
    }
    assert len(colors) >= 3, f"切片画面颜色过少，可能没画出影像/标签：{colors}"


def test_slice_canvas_hides_label_overlay_when_unchecked(qapp, session):
    canvas = SliceCanvas(AXIS_Z)
    canvas.set_session(session)
    canvas.resize(320, 320)
    with_labels = canvas.grab().toImage()
    session.set_label_visible(1, False)
    session.set_label_visible(3, False)
    canvas.refresh_display()
    without = canvas.grab().toImage()
    assert with_labels != without


def test_slice_canvas_steps_through_slices(qapp, session):
    canvas = SliceCanvas(AXIS_Z)
    canvas.set_session(session)
    assert canvas.slice_count() == SMALL[0]
    start = canvas.index
    canvas.step_index(3)
    assert canvas.index == min(SMALL[0] - 1, start + 3)
    canvas.set_index(10**6)
    assert canvas.index == SMALL[0] - 1
    canvas.set_index(-5)
    assert canvas.index == 0


def test_canvas_refuses_edit_when_not_editable(qapp, session):
    """后台任务期间必须禁止涂改，否则网格缓存会与标签版本撕裂。"""
    canvas = SliceCanvas(AXIS_Z)
    canvas.set_session(session)
    canvas.resize(400, 400)
    canvas.set_mode(MODE_BRUSH)
    canvas.set_brush(3, 1)
    canvas.set_editable(False)

    target = canvas._target_rect()
    center = target.center()
    for event_type, button in (
        (QtCore.QEvent.Type.MouseButtonPress, QtCore.Qt.MouseButton.LeftButton),
        (QtCore.QEvent.Type.MouseMove, QtCore.Qt.MouseButton.NoButton),
        (QtCore.QEvent.Type.MouseButtonRelease, QtCore.Qt.MouseButton.LeftButton),
    ):
        event = QtGui.QMouseEvent(
            event_type,
            center,
            button,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        if event_type == QtCore.QEvent.Type.MouseButtonPress:
            canvas.mousePressEvent(event)
        elif event_type == QtCore.QEvent.Type.MouseMove:
            canvas.mouseMoveEvent(event)
        else:
            canvas.mouseReleaseEvent(event)

    assert session.editor.undo_depth == 0
    assert not canvas._painting
    canvas.set_editable(True)


def test_mouse_stroke_creates_exactly_one_undo_step(qapp, session):
    """走完整的鼠标路径：按下 → 拖动 → 松开只记一笔。"""
    canvas = SliceCanvas(AXIS_Z)
    canvas.set_session(session)
    canvas.resize(400, 400)
    canvas.set_mode(MODE_BRUSH)
    canvas.set_brush(3, 1)
    target = canvas._target_rect()
    center = target.center()

    press = QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseButtonPress,
        center,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    canvas.mousePressEvent(press)
    move = QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseMove,
        center + QtCore.QPointF(12, 0),
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    canvas.mouseMoveEvent(move)
    release = QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseButtonRelease,
        center + QtCore.QPointF(12, 0),
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    canvas.mouseReleaseEvent(release)

    assert session.editor.undo_depth == 1
    assert session.editor.patches and session.editor.patches[0].n_changed > 0
    assert not canvas._painting
    assert session.undo() is True
    assert session.editor.undo_depth == 0


def test_erase_mode_paints_background(qapp, session):
    canvas = SliceCanvas(AXIS_Y)
    canvas.set_session(session)
    canvas.set_mode(MODE_ERASE)
    canvas.set_brush(2, 1)
    plane = np.array(take_plane(session.case.seg, AXIS_Y, canvas.index), copy=True)
    after = plane.copy()
    stamp_disk(after, (10, 10), 2, 0)
    patch = session.editor.commit_plane_stroke(
        AXIS_Y, canvas.index, plane, after, label=0, kind="erase"
    )
    assert patch is None or patch.kind == "erase"
    canvas.set_mode(MODE_NAVIGATE)
    assert canvas.mode == MODE_NAVIGATE


def test_crosshair_projection_matches_global_index(qapp, session):
    views = {axis: SliceCanvas(axis) for axis in (AXIS_Z, AXIS_Y, AXIS_X)}
    for canvas in views.values():
        canvas.set_session(session)
    z, y, x = 12, 30, 25
    views[AXIS_Z].set_crosshair_plane(y, x)
    views[AXIS_Y].set_crosshair_plane(z, x)
    views[AXIS_X].set_crosshair_plane(z, y)
    assert views[AXIS_Z].crosshair == (y, x)
    assert views[AXIS_Y].crosshair == (z, x)
    assert views[AXIS_X].crosshair == (z, y)


# --------------------------------------------------------------------------
# 主窗口
# --------------------------------------------------------------------------


def test_element_tree_groups_and_notes(qapp, session):
    tree = ElementTree()
    tree.set_session(session)
    titles = [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())]
    assert "承诺精度（可导出）" in titles
    # 牙齿是合并类：必须独立分组，既不能混进"仅可视化"，也不能混进"未知标签"
    assert "合并类牙齿（可导出，不逐颗）" in titles
    assert "未知标签" not in titles
    assert any("仅可视化" in title for title in titles)
    assert any("fine" in title for title in titles)
    item = tree._items[3]
    assert item.checkState(0) == QtCore.Qt.CheckState.Checked
    assert "下颌骨" in item.text(0)
    assert tree._items[1].text(0) == "牙齿"


def test_element_tree_emits_visibility_change(qapp, session):
    tree = ElementTree()
    tree.set_session(session)
    received = []
    tree.visibilityChanged.connect(lambda label, visible: received.append((label, visible)))
    tree._items[2].setCheckState(0, QtCore.Qt.CheckState.Unchecked)
    assert received == [(2, False)]


def test_main_window_assembles_all_panels(qapp, session, case_tmp):
    window = MainWindow(session=session, output_dir=str(case_tmp))
    assert window.tree.topLevelItemCount() >= 2
    assert window.slice_views[AXIS_Z].canvas.slice_count() == SMALL[0]
    assert window.metrics_panel.table.rowCount() > 0
    assert window.view3d.title.text().startswith("三维网格")
    assert window.session is session
    window.close()


def test_main_window_visibility_undo_and_export(qapp, session, case_tmp):
    window = MainWindow(session=session, output_dir=str(case_tmp))
    window._on_visibility(2, False)
    assert not session.case.is_label_visible(2)
    window._set_all_visible(True)
    assert all(session.case.is_label_visible(value) for value in session.element_values())

    session.editor.paint(AXIS_Z, 10, [(20, 20)], radius=2, label=1)
    window._undo()
    assert session.editor.undo_depth == 0
    window._redo()
    assert session.editor.undo_depth == 1

    result = session.export(str(case_tmp / "out"))
    window.metrics_panel.set_check_report(result["report"])
    assert os.path.isfile(os.path.join(result["output_dir"], "metrics.json"))
    assert "水密" in window.metrics_panel.report.toPlainText()
    window.close()


def test_disclaimer_is_always_visible_even_without_case(qapp):
    window = MainWindow()
    assert window.disclaimer_label.text() == DISCLAIMER
    assert window.metrics_panel.disclaimer.text() == DISCLAIMER
    window.close()


def test_main_window_offers_demo_action_without_files(qapp, case_tmp):
    window = MainWindow(output_dir=str(case_tmp))
    assert "未载入病例" in window.info_box.text()
    assert window.export_action.isEnabled() is False
    window.close()


def test_demo_case_shows_synthetic_data_notice(qapp, case_tmp):
    """合成数据提示必须出现在界面上，而不只是菜单项里。"""
    session = pipeline.build_session(
        make_synthetic_case(case_id="case001", shape=SMALL, with_metrics=True)
    )
    window = MainWindow(session=session, output_dir=str(case_tmp))
    assert "合成演示数据" in window.statusBar().currentMessage()
    assert "不得用于任何精度结论" in window.statusBar().currentMessage()
    window.close()


def test_main_window_exposes_clip_controls(qapp, session, case_tmp):
    """P7 doc 里的"剖切"必须有界面入口，不能只有 API。"""
    window = MainWindow(session=session, output_dir=str(case_tmp))
    assert window.clip_action.isCheckable()
    assert window.clip_slider.maximum() == SMALL[0] - 1
    window.clip_action.setChecked(True)
    assert window.clip_slider.isEnabled()
    window.clip_slider.setValue(SMALL[0] // 4)
    assert window.clip_action.isChecked()
    window.clip_action.setChecked(False)
    assert not window.clip_slider.isEnabled()
    window.close()


def test_close_while_worker_runs_does_not_crash(qapp, session, case_tmp):
    """关窗时后台任务未结束：要等它收尾（或拒绝本次关闭后自动关），不能带着 QThread 退出。"""
    import time

    window = MainWindow(session=session, output_dir=str(case_tmp))
    window.show()

    def slow(progress=None):
        for index in range(20):
            time.sleep(0.05)
            if progress:
                progress(index * 5, "测试用慢任务…")
        return {}

    worker = window._run_worker("慢任务", slow, lambda _result: None)
    assert worker is not None and window._busy
    window.close()
    assert (not window.isVisible()) or window._closing_after_worker

    deadline = time.time() + 10
    while (worker.isRunning() or window._closing_after_worker) and time.time() < deadline:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.02)
    QtWidgets.QApplication.processEvents()
    assert not worker.isRunning()
    assert not window.isVisible()
