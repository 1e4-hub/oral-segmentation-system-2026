"""公共病例对象与标签语义的测试（接口文档 §1/§2 的守门测试）。"""

from __future__ import annotations

import numpy as np
import pytest

from oral_segmentation.case_model import (
    BACKGROUND,
    MANDIBLE,
    MAXILLA,
    RELIABLE,
    TEETH,
    VISUAL_ONLY,
    CaseModel,
    element_key,
    group_of,
    is_printable,
    is_reliable,
    label_name,
    label_note,
)


def make_case(seg=None, spacing=(0.3, 0.3, 0.3), case_id="case001"):
    image = np.zeros((8, 10, 12), dtype=np.float32)
    if seg is None:
        seg = np.zeros_like(image, dtype=np.uint8)
        seg[2:6, 3:7, 4:9] = MANDIBLE
    return CaseModel(
        case_id=case_id,
        image=image,
        spacing=spacing,
        origin=(0.0, 0.0, 0.0),
        direction=tuple(float(v) for v in np.eye(3).ravel()),
        seg=seg,
        paths={},
    )


def test_label_semantics_match_contract():
    """标签语义必须与接口文档 §2 完全一致。"""
    assert label_name(0) == "背景"
    assert label_name(1) == "牙齿"
    assert label_name(3) == "下颌骨"
    assert RELIABLE == {3}
    assert VISUAL_ONLY == {2, 4, 5}
    assert is_reliable(MANDIBLE) and not is_reliable(TEETH)
    assert "仅可视化" in label_note(2)
    assert "合并类" in label_note(1)
    assert group_of(3) == "reliable"
    assert group_of(2) == "visual"


def test_teeth_has_its_own_group_and_is_printable():
    """牙齿是合并类：既不属于"仅可视化"，也不算"承诺可逐颗"，必须独立分组。"""
    assert group_of(TEETH) == "teeth"
    assert group_of(MANDIBLE) == "reliable"
    assert group_of(MAXILLA) == "visual"
    assert is_printable(TEETH) is True
    assert is_printable(MANDIBLE) is True
    assert is_printable(MAXILLA) is False
    assert is_reliable(TEETH) is False  # 不是逐颗承诺


def test_element_keys_match_output_layout():
    """导出名必须与接口文档 §4 的 mesh/ 布局一致。"""
    assert element_key(1) == "teeth"
    assert element_key(2) == "maxilla"
    assert element_key(3) == "mandible"
    assert element_key(4) == "canal_left"
    assert element_key(5) == "canal_right"
    assert element_key(6).startswith("label_")


def test_validate_rejects_shape_mismatch():
    case = make_case()
    case.seg = np.zeros((8, 10, 11), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape 不一致"):
        case.validate()


def test_validate_rejects_bad_spacing():
    case = make_case(spacing=(0.3, 0.0, 0.3))
    with pytest.raises(ValueError, match="spacing"):
        case.validate()


def test_validate_rejects_non_ascii_case_id():
    case = make_case(case_id="病例001")
    with pytest.raises(ValueError, match="ASCII"):
        case.validate()


def test_validate_warns_on_unknown_label_and_keeps_running():
    seg = np.zeros((8, 10, 12), dtype=np.uint8)
    seg[1:3, 1:3, 1:3] = 99
    case = make_case(seg=seg)
    warnings = case.validate()
    assert any("未知标签" in item for item in warnings)
    with pytest.raises(ValueError, match="未知标签"):
        case.validate(strict_labels=True)


def test_validate_warns_without_seg():
    case = make_case(seg=np.zeros((8, 10, 12), dtype=np.uint8))
    case.seg = None
    warnings = case.validate()
    assert any("没有分割标签" in item for item in warnings)
    assert case.element_values() == []
    assert not case.has_seg


def test_selection_defaults_and_toggle():
    case = make_case()
    assert case.element_values() == [MANDIBLE]
    assert case.visible_labels() == [MANDIBLE]
    case.set_label_visible(MANDIBLE, False)
    assert case.hidden_labels() == [MANDIBLE]
    assert case.visible_labels() == []
    assert case.selection == {"mandible": False}


def test_selection_round_trip_by_key():
    case = make_case()
    case.set_selection("mandible", False)
    assert not case.is_label_visible(MANDIBLE)
    case.set_selection("mandible", True)
    assert case.is_label_visible(MANDIBLE)


def test_summary_shape_comes_from_z_y_x():
    case = make_case()
    summary = case.summary()
    assert summary["shape"] == [8, 10, 12]
    assert summary["spacing_mm"] == [0.3, 0.3, 0.3]
    assert summary["has_seg"] is True


def test_background_is_not_an_element():
    seg = np.zeros((4, 4, 4), dtype=np.uint8)
    seg[0, 0, 0] = BACKGROUND
    seg[1, 1, 1] = TEETH
    case = make_case(seg=seg)
    assert case.element_values() == [TEETH]
