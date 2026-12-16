"""公共病例对象与标签语义的测试（接口文档 §1/§2 的守门测试）。"""

from __future__ import annotations

import numpy as np
import pytest

from oral_segmentation.case_model import (
    BACKGROUND,
    CANAL_LEFT,
    CANAL_RIGHT,
    FDI_CODES,
    LABEL_SCHEME,
    LABELS,
    MANDIBLE,
    MAXILLA,
    NON_TOOTH_LABELS,
    RELIABLE,
    TOOTH_FDI,
    TOOTH_LABELS,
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
    """v2 规范 36 类命名空间必须与接口文档 §2 完全一致。"""
    assert LABEL_SCHEME == "canonical36"
    assert set(LABELS) == set(range(37))
    assert len(TOOTH_LABELS) == 32 and len(FDI_CODES) == 32
    assert label_name(0) == "背景"
    assert label_name(1) == "牙 11"
    assert label_name(8) == "牙 18"
    assert label_name(9) == "牙 21"
    assert label_name(17) == "牙 31"
    assert label_name(25) == "牙 41"
    assert label_name(32) == "牙 48"
    # v1 coarse 同值异义：v2 的 2/3/4/5 是牙 12/13/14/15，不再是颌骨或牙槽管
    assert [label_name(v) for v in (2, 3, 4, 5)] == ["牙 12", "牙 13", "牙 14", "牙 15"]
    assert label_name(MAXILLA) == "上颌骨"
    assert label_name(MANDIBLE) == "下颌骨"
    assert label_name(CANAL_LEFT) == "左牙槽管"
    assert label_name(CANAL_RIGHT) == "右牙槽管"
    assert NON_TOOTH_LABELS == (33, 34, 35, 36)
    assert TOOTH_FDI[32] == "48" and FDI_CODES[31] == "48"
    assert RELIABLE == {34} and VISUAL_ONLY == {33, 35, 36}
    assert is_reliable(MANDIBLE) and not is_reliable(TOOTH_LABELS[0])
    assert "仅可视化" in label_note(MAXILLA)
    assert "FDI" in label_note(TOOTH_LABELS[0])
    assert "不作临床精度承诺" in label_note(TOOTH_LABELS[0])
    assert group_of(MANDIBLE) == "reliable"
    assert group_of(MAXILLA) == "visual"
    assert label_name(99) == "未知标签 99"


def test_individual_teeth_each_have_own_group_and_opaque_display():
    """每颗牙各自成组；独立可选/可导出不等于承诺全部牙位达到临床精度。"""
    assert all(group_of(value) == "teeth" for value in TOOTH_LABELS)
    assert group_of(MANDIBLE) == "reliable"
    assert group_of(MAXILLA) == "visual"
    assert is_printable(TOOTH_LABELS[0]) and is_printable(TOOTH_LABELS[-1])
    assert is_printable(MANDIBLE) is True
    assert is_printable(MAXILLA) is False
    assert is_printable(CANAL_LEFT) is False and is_printable(CANAL_RIGHT) is False
    assert is_reliable(TOOTH_LABELS[0]) is False  # 不因可独立导出就宣称可靠


def test_element_keys_match_output_layout():
    """导出名必须与接口文档 v2 §4 的 mesh/ 布局一致。"""
    assert element_key(1) == "tooth_11"
    assert element_key(8) == "tooth_18"
    assert element_key(9) == "tooth_21"
    assert element_key(16) == "tooth_28"
    assert element_key(17) == "tooth_31"
    assert element_key(24) == "tooth_38"
    assert element_key(25) == "tooth_41"
    assert element_key(32) == "tooth_48"
    assert element_key(MAXILLA) == "maxilla"
    assert element_key(MANDIBLE) == "mandible"
    assert element_key(CANAL_LEFT) == "canal_left"
    assert element_key(CANAL_RIGHT) == "canal_right"
    tooth_keys = [element_key(v) for v in TOOTH_LABELS]
    non_tooth_keys = [element_key(v) for v in NON_TOOTH_LABELS]
    all_keys = tooth_keys + non_tooth_keys
    assert len(set(all_keys)) == 36  # 36 个前景标签无重名导出
    assert not set(tooth_keys) & set(non_tooth_keys)
    assert element_key(37).startswith("label_")
    assert element_key(6) == "tooth_16"  # 不再是"未知细类"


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
    seg[1, 1, 1] = TOOTH_LABELS[0]
    case = make_case(seg=seg)
    assert case.element_values() == [TOOTH_LABELS[0]]
