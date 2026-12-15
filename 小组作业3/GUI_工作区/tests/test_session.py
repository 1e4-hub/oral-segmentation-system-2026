"""GUI 会话对象的测试：网格缓存、显隐与状态文本。"""

from __future__ import annotations

import pytest

from oral_segmentation.synthetic import make_synthetic_case
from oral_segmentation.session import CaseSession
from oral_segmentation.undo import AXIS_Z

pv = pytest.importorskip("pyvista")

SMALL = (48, 96, 96)


def make_session(**kwargs):
    case = make_synthetic_case(case_id="case001", shape=SMALL, with_metrics=True)
    return CaseSession(case, **kwargs)


def test_element_values_are_cached_and_invalidated_after_edit():
    session = make_session()
    assert session.element_values() == [1, 2, 3, 4, 5]
    session.editor.paint(AXIS_Z, 10, [(10, 10)], radius=1, label=1)
    session.invalidate_meshes(1)
    assert session.element_values() == [1, 2, 3, 4, 5]


def test_meshes_are_cached_until_seg_changes():
    session = make_session()
    meshes = session.element_meshes()
    assert set(meshes) == {1, 2, 3, 4, 5}
    same = session.element_meshes()
    assert all(same[label] is meshes[label] for label in meshes)

    session.editor.paint(AXIS_Z, 10, [(10, 10)], radius=2, label=1)
    session.invalidate_meshes(1)
    assert session.meshes_dirty
    rebuilt = session.element_meshes()
    assert rebuilt[1] is not meshes[1]


def test_visibility_round_trip_and_rows():
    session = make_session()
    assert session.visible_labels == [1, 2, 3, 4, 5]
    assert session.toggle_visible(2) is False
    assert 2 not in session.visible_labels
    assert session.toggle_visible(2) is True
    rows = session.element_rows()
    assert {row["key"] for row in rows} == {
        "teeth",
        "maxilla",
        "mandible",
        "canal_left",
        "canal_right",
    }
    mandible = next(row for row in rows if row["key"] == "mandible")
    assert mandible["reliable"] is True
    assert mandible["volume_mm3"] > 0


def test_undo_and_redo_through_session_invalidate_meshes():
    session = make_session()
    session.element_meshes()
    session.editor.paint(AXIS_Z, 10, [(20, 20)], radius=2, label=1)
    assert session.undo() is True
    assert session.meshes_dirty
    assert session.redo() is True
    assert session.meshes_dirty
    session.element_meshes()
    assert not session.meshes_dirty


def test_status_text_mentions_case_and_edits():
    session = make_session()
    text = session.status_text()
    assert "case001" in text
    assert "元素" in text
    session.editor.paint(AXIS_Z, 10, [(20, 20)], radius=1, label=1)
    assert "已修正" in session.status_text()


def test_ensure_metrics_writes_into_case_model():
    session = make_session()
    metrics = session.ensure_metrics(force=True)
    assert session.case.metrics["case_id"] == "case001"
    assert metrics["self_check"]["score"] >= 0
    assert session.metrics_seconds >= 0


def test_cache_is_not_marked_fresh_if_edited_during_computation(monkeypatch):
    """计算期间又发生编辑 → 缓存不能自称最新（否则界面会一直显示旧网格）。"""
    from oral_segmentation import extract as extract_module
    from oral_segmentation import session as session_module

    session = make_session()
    original = extract_module.mask_to_mesh

    def wrapped(mask, spacing, origin, max_triangles=None, field_value=0.5):
        mesh = original(mask, spacing, origin, max_triangles, field_value)
        session.editor.version += 1  # 模拟"计算过程中医师又画了一笔"
        return mesh

    monkeypatch.setattr(session_module.extract, "mask_to_mesh", wrapped)
    session.element_meshes()
    assert session.meshes_dirty


def test_patch_manifest_is_json_friendly():
    import json

    session = make_session()
    session.editor.paint(AXIS_Z, 10, [(20, 20)], radius=2, label=3)
    manifest = session.patch_manifest()
    assert manifest
    json.dumps(manifest, ensure_ascii=False)
    assert manifest[0]["changed_voxels"] > 0
