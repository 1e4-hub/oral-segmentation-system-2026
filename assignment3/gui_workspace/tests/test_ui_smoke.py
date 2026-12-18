"""界面冒烟测试（offscreen 平台）：装配、切片绘制、显隐、撤销、导出。

测试环境默认关闭 VTK 三维窗口（``ORAL_SEG_DISABLE_3D=1``，见 conftest.py），
因为 offscreen 平台没有原生窗口句柄；网格提取与导出仍被 test_extract /
test_exporter 完整覆盖。三维视图在有显示器的环境里由 ``run_gui.py`` 实测。
"""

from __future__ import annotations

import os
import re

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
    # 默认切在中段 Z 层，该层主要可见下颌骨（34）；隐藏它应改变叠加画面
    session.set_label_visible(34, False)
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
    assert "逐颗牙（FDI 独立标签，可分别选择/导出）" in titles
    assert "未知标签" not in titles
    assert any("仅可视化" in title for title in titles)
    assert not any("未接入" in title or "合并类" in title for title in titles)
    assert len(tree._items) == 36
    assert set(tree._items) == set(range(1, 37))
    mandible = tree._items[34]
    assert mandible.checkState(0) == QtCore.Qt.CheckState.Checked
    assert "下颌骨" in mandible.text(0)
    assert tree._items[33].text(0) == "上颌骨"
    # v2：标签 1/2/3/4/5 必须是牙 11/12/13/14/15，而不是旧版 coarse 语义
    assert [tree._items[v].text(0) for v in (1, 2, 3, 4, 5)] == [
        "牙 11", "牙 12", "牙 13", "牙 14", "牙 15"
    ]
    assert tree._items[1].text(1) == "1"
    assert tree._items[27].text(0) == "牙 43"
    assert tree._items[32].text(0) == "牙 48"
    assert tree._items[35].text(0) == "左牙槽管"
    assert tree._items[36].text(0) == "右牙槽管"
    assert "FDI" in tree._items[1].toolTip(0)
    assert "未承诺" in tree._items[33].toolTip(0)


def test_element_tree_gives_teeth_distinct_colors_and_independent_checks(qapp, session):
    tree = ElementTree()
    tree.set_session(session)
    colors = {
        tree._items[value].foreground(0).color().getRgb()[:3]
        for value in range(1, 33)
    }
    assert len(colors) == 32  # 每颗牙各自颜色，不共用合并类颜色
    received = []
    tree.visibilityChanged.connect(lambda label, visible: received.append((label, visible)))
    tree.visibilityChanged.connect(session.set_visible)
    tree._items[27].setCheckState(0, QtCore.Qt.CheckState.Unchecked)
    tree._items[32].setCheckState(0, QtCore.Qt.CheckState.Unchecked)
    assert received == [(27, False), (32, False)]
    assert 27 not in session.visible_labels and 32 not in session.visible_labels
    assert 1 in session.visible_labels and 34 in session.visible_labels


def test_element_tree_emits_visibility_change(qapp, session):
    tree = ElementTree()
    tree.set_session(session)
    received = []
    tree.visibilityChanged.connect(lambda label, visible: received.append((label, visible)))
    tree._items[33].setCheckState(0, QtCore.Qt.CheckState.Unchecked)
    assert received == [(33, False)]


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
    window._on_visibility(33, False)
    assert not session.case.is_label_visible(33)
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


def test_main_window_uses_unified36_semantics_for_brush_and_copy(qapp, session, case_tmp):
    window = MainWindow(session=session, output_dir=str(case_tmp))
    labels = [window.brush_combo.itemData(i) for i in range(window.brush_combo.count())]
    assert labels == list(range(1, 37))
    texts = [window.brush_combo.itemText(i) for i in range(window.brush_combo.count())]
    assert texts[0].startswith("牙 11（1）")
    assert window.brush_combo.itemText(labels.index(34)).startswith("下颌骨（34）")
    assert window._brush_label == 1
    info = window.info_box.text()
    assert "规范 36 类" in info and "逐颗牙独立" in info
    assert "合并类" not in info
    assert "规范 36 类" in window.windowTitle()
    window.close()


def test_main_window_exports_a_single_selected_tooth_without_other_labels(qapp, session, case_tmp):
    window = MainWindow(session=session, output_dir=str(case_tmp))
    result = session.export(str(case_tmp / "out"), elements=["tooth_11"])
    mesh_dir = os.path.join(result["output_dir"], "mesh")
    assert sorted(os.listdir(mesh_dir)) == ["tooth_11.stl"]
    with open(os.path.join(result["output_dir"], "metrics.json"), encoding="utf-8") as handle:
        import json

        metrics = json.load(handle)
    assert "tooth_11" in metrics["elements"] and "teeth" not in metrics["elements"]
    assert metrics["quality"]["label_scheme"] == "canonical36"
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


def test_user_visible_help_text_has_no_internal_phase_codes(qapp, session, case_tmp, monkeypatch):
    """帮助/标题/菜单等用户可见文案不应暴露 P1–P8、FU2.1 等内部阶段编号。"""
    from oral_segmentation.ui.app import build_parser

    window = MainWindow(session=session, output_dir=str(case_tmp))
    shown: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda _parent, title, text, *args, **kwargs: shown.append(f"{title}\n{text}"),
    )
    window._about()
    assert shown, "关于对话框应显示用户帮助"
    texts = [
        window.windowTitle(),
        window.view3d.title.text(),
        window.metrics_panel.title.text(),
        window.metrics_panel.coverage.text(),
        window.metrics_panel.progress.toolTip(),
        window.info_box.text(),
        *shown,
    ]
    texts += [a.text() + " " + a.statusTip() + " " + a.toolTip() for a in window.findChildren(QtGui.QAction)]
    texts += [w.text() + " " + w.toolTip() for w in window.findChildren(QtWidgets.QLabel)]
    texts += [w.text() + " " + w.toolTip() for w in window.findChildren(QtWidgets.QPushButton)]
    parser = build_parser()
    texts += [parser.description or ""]
    texts += [" ".join(action.help or "" for action in parser._actions)]
    for group in parser._action_groups:
        texts += [group.title or ""] + [f"{a.help or ''} {a.metavar or ''}" for a in group._group_actions]
    internal = re.compile(r"\bP[1-8]\b|FU\d|IF-2|SSR-|CDR\b|原型|\bcoarse\b|\bfine\b", re.IGNORECASE)
    offenders = [text for text in texts if internal.search(text or "")]
    assert not offenders, f"用户可见文案仍含内部说法：{offenders}"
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


def test_main_window_p2_preprocess_action(qapp, session, case_tmp):
    """GUI 里的 P2 动作：跑通异步 worker、写出文件、把覆盖率结论显示在面板上。"""
    import time

    window = MainWindow(session=session, output_dir=str(case_tmp))
    window.show()
    window._preprocess()
    assert window._worker is not None

    # 等窗口自己收尾（worker 结束即被 deleteLater，不能再去碰它）
    finished: list[bool] = []
    window._worker.finished.connect(lambda: finished.append(True))
    deadline = time.time() + 120
    while not finished and time.time() < deadline:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.02)
    QtWidgets.QApplication.processEvents()
    assert finished, "P2 任务在超时前没有结束"
    assert window._busy is False
    assert window._worker is None

    assert "数据充分性判定" in window.metrics_panel.coverage.text()
    assert "充分" in window.metrics_panel.coverage.text()
    report_text = window.metrics_panel.report.toPlainText()
    assert "配方指纹" in report_text and "重采样" in report_text

    case_id = session.case.case_id
    out_dir = os.path.join(str(case_tmp), f"{case_id}_preprocessed")
    assert os.path.isfile(os.path.join(out_dir, f"{case_id}_0000.nii.gz"))
    assert os.path.isfile(os.path.join(out_dir, f"{case_id}_0000_norm.nii.gz"))
    assert os.path.isfile(os.path.join(out_dir, f"{case_id}_preprocess_report.json"))
    # 会话已替换成预处理后的病例，并带上了 P2 元信息
    assert isinstance(window.session.case.meta.get("preprocess"), dict)
    window.close()


def test_main_window_p2_selected_plans_override_shipped_config(qapp, session, case_tmp, monkeypatch):
    """用户选了 plans.json 时，随仓库的默认 preprocess.json 不得静默覆盖它。"""
    import json
    import time

    from oral_segmentation import preprocess

    plans = {
        "plans_name": "nnUNetPlans",
        "transpose_forward": [0, 1, 2],
        "foreground_intensity_properties_per_channel": {
            "0": {"min": -1000.0, "max": 3071.0}
        },
        "configurations": {
            "3d_fullres": {
                "spacing": [0.6, 0.6, 0.6],
                "normalization_schemes": ["ZScoreNormalization"],
                "use_mask_for_norm": [False],
                "resampling_fn_data_kwargs": {"is_seg": False, "order": 3, "order_z": 0},
                "resampling_fn_seg_kwargs": {"is_seg": True, "order": 1, "order_z": 0},
            }
        },
    }
    plans_path = case_tmp / "custom_plans.json"
    plans_path.write_text(json.dumps(plans), encoding="utf-8")
    expected = preprocess.PreprocessConfig.from_plans(str(plans_path))
    assert expected.fingerprint() != preprocess.PreprocessConfig().fingerprint()

    window = MainWindow(session=session, output_dir=str(case_tmp))
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(plans_path), "JSON (*.json)"),
    )
    window._choose_plans()
    assert window._plans_path == str(plans_path)
    window.show()
    window._preprocess()
    assert window._worker is not None
    deadline = time.time() + 120
    while window._busy and time.time() < deadline:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.02)
    QtWidgets.QApplication.processEvents()
    assert window._busy is False and window._worker is None

    new_case = window.session.case
    assert new_case.spacing == pytest.approx((0.6, 0.6, 0.6), abs=1e-7)
    assert new_case.meta["preprocess"]["recipe_fingerprint"] == expected.fingerprint()
    expected_shape = preprocess.compute_new_shape(
        session.case.shape, session.case.spacing, expected.target_spacing
    )
    assert new_case.shape == expected_shape
    report_text = window.metrics_panel.report.toPlainText()
    assert "plans.json（custom_plans.json）" in report_text
    assert expected.fingerprint() in report_text
    window.close()


def test_main_window_open_dir_allows_image_only_for_preprocess(qapp, case_tmp, monkeypatch):
    """打开无标签的纯影像目录应可浏览并启用 P2（不再被 require_seg 拦截）。"""
    import time

    from oral_segmentation import nifti

    raw_dir = case_tmp / "image_only"
    raw_dir.mkdir()
    image = np.zeros((24, 48, 48), dtype=np.float32)
    image[6:18, 10:38, 12:36] = 1200.0
    nifti.write_volume(
        str(raw_dir / "pat001_0000.nii.gz"),
        image,
        spacing=(0.3, 0.3, 0.3),
        origin=(0.0, 0.0, 0.0),
        dtype=np.float32,
    )
    window = MainWindow(output_dir=str(case_tmp))
    window.show()
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(raw_dir)
    )
    window._open_case_dir()
    assert window._worker is not None
    deadline = time.time() + 30
    while window._busy and time.time() < deadline:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.02)
    QtWidgets.QApplication.processEvents()
    assert not window._busy and window._worker is None
    assert window.session is not None
    assert window.session.case.case_id == "pat001"
    assert not window.session.case.has_seg
    assert window.preprocess_action.isEnabled()
    assert window.export_action.isEnabled() is False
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


def test_main_window_offers_prediction_action_and_loads_predicted_case(qapp, case_tmp, monkeypatch):
    """P3 已封装：GUI 必须有可发现的入口，经后台线程预测后按普通 CaseModel 会话显示。"""
    import time

    from oral_segmentation import pipeline as pipeline_module
    from oral_segmentation.synthetic import make_synthetic_case

    calls = []

    def fake_predict_case(image_path, output_root=None, predictor=None, progress=None, **kwargs):
        calls.append((image_path, output_root, predictor))
        if progress is not None:
            progress(5, "模拟 coarse+fine 推理…")
            progress(100, "模拟完成")
        case = make_synthetic_case(case_id="predcase", shape=SMALL, with_metrics=True)
        case.meta["data_origin"] = "model_prediction:existing_coarse+fine_offline"
        case.meta["prediction"] = {
            "source": "existing_coarse_fine_offline",
            "status": "completed",
            "flags": ["NO_TEETH_PREDICTED"],
            "flag_messages": ["清理后没有任何牙齿标签（1–32）；请人工复核输入与结果。"],
            "notes": ["仅供原型查看/复核，不代表精度达标。"],
        }
        return case

    monkeypatch.setattr(pipeline_module, "predict_case", fake_predict_case)

    window = MainWindow(session=None, output_dir=str(case_tmp))
    window.show()
    assert window.predict_action.isEnabled()
    assert "预测新病例" in window.predict_action.text()
    # 通过真实菜单动作入口（文件对话框选一个路径）驱动异步流程
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(case_tmp / "predcase_0000.nii.gz"), "NIfTI (*.nii.gz)"),
    )
    window._predict_new_case()
    worker = window._worker
    assert worker is not None and window._busy
    assert window.predict_action.isEnabled() is False
    deadline = time.time() + 10
    while window._busy and time.time() < deadline:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.02)
    QtWidgets.QApplication.processEvents()
    assert not window._busy
    assert len(calls) == 1 and calls[0][0].endswith("predcase_0000.nii.gz")
    assert calls[0][1] == os.path.join(str(case_tmp), "predictions")
    assert window.session is not None and window.session.case.case_id == "predcase"
    assert sorted(window.session.case.element_values()) == list(range(1, 37))
    status = window.statusBar().currentMessage()
    assert "已载入预测病例" in status and "两阶段模型组合结果" in status
    assert "coarse" not in status and "fine" not in status
    assert "没有任何牙齿标签" in status
    info = window.info_box.text()
    assert "模型预测" in info and "没有任何牙齿标签" in info and "两阶段模型组合结果" in info
    assert "右牙槽管不可靠" in info and "coarse" not in info and "fine" not in info
    assert window.predict_action.isEnabled()
    # 预测结果仍是普通可编辑/可导出的规范 36 类会话（不绕过现有 GUI 基线）
    window._on_visibility(34, False)
    assert not window.session.case.is_label_visible(34)
    window.close()
