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


ALL_LABELS = list(range(1, 37))


def test_element_values_are_cached_and_invalidated_after_edit():
    session = make_session()
    assert session.element_values() == ALL_LABELS
    session.editor.paint(AXIS_Z, 10, [(10, 10)], radius=1, label=1)
    session.invalidate_meshes(1)
    assert session.element_values() == ALL_LABELS


def test_meshes_are_cached_until_seg_changes():
    session = make_session()
    meshes = session.element_meshes()
    assert set(meshes) == set(ALL_LABELS)
    same = session.element_meshes()
    assert all(same[label] is meshes[label] for label in meshes)

    session.editor.paint(AXIS_Z, 10, [(10, 10)], radius=2, label=1)
    session.invalidate_meshes(1)
    assert session.meshes_dirty
    rebuilt = session.element_meshes()
    assert rebuilt[1] is not meshes[1]


def test_visibility_round_trip_and_rows():
    session = make_session()
    assert session.visible_labels == ALL_LABELS
    assert session.toggle_visible(33) is False  # 上颌骨（规范标签 33）
    assert 33 not in session.visible_labels
    assert session.toggle_visible(33) is True
    rows = session.element_rows()
    keys = {row["key"] for row in rows}
    assert keys == {f"tooth_{code}" for code in (
        "11", "12", "13", "14", "15", "16", "17", "18",
        "21", "22", "23", "24", "25", "26", "27", "28",
        "31", "32", "33", "34", "35", "36", "37", "38",
        "41", "42", "43", "44", "45", "46", "47", "48",
    )} | {"maxilla", "mandible", "canal_left", "canal_right"}
    assert "teeth" not in keys
    mandible = next(row for row in rows if row["key"] == "mandible")
    assert mandible["label"] == 34 and mandible["reliable"] is True
    assert mandible["volume_mm3"] > 0
    tooth = next(row for row in rows if row["key"] == "tooth_43")
    assert tooth["label"] == 27 and tooth["reliable"] is False
    maxilla = next(row for row in rows if row["key"] == "maxilla")
    assert maxilla["label"] == 33 and maxilla["group"] == "visual"


def test_each_tooth_mesh_is_independent_and_selectable():
    session = make_session()
    meshes = session.element_meshes([1, 27, 32])
    assert set(meshes) == {1, 27, 32}
    assert len({id(meshes[v]) for v in meshes}) == 3
    session.set_visible(27, False)  # 单独隐藏 FDI 43，不影响其他牙
    assert 27 not in session.visible_labels
    assert {1, 32, 34}.issubset(set(session.visible_labels))


def test_partial_mesh_extraction_does_not_make_full_cache_incomplete():
    """右键单元素导出只补算一个网格后，整例导出仍必须能补齐其余元素。"""
    session = make_session()
    partial = session.element_meshes([27])
    assert set(partial) == {27}
    all_meshes = session.element_meshes()
    assert set(all_meshes) == set(ALL_LABELS)
    assert all_meshes[27] is partial[27]  # 已算过的网格复用缓存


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
