"""P5 客观测量的测试：数值必须与几何直接对得上。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from oral_segmentation.case_model import DISCLAIMER, MANDIBLE, TEETH, CaseModel
from oral_segmentation.metrics import compute_metrics, format_metrics_lines, metrics_to_json


def make_box_case(spacing=(0.3, 0.4, 0.5)):
    image = np.zeros((10, 20, 30), dtype=np.float32)
    seg = np.zeros((10, 20, 30), dtype=np.uint8)
    seg[2:5, 4:9, 6:12] = MANDIBLE  # z 3 层、y 5 层、x 6 层
    seg[7:9, 15:17, 20:24] = TEETH  # 与下颌骨不连通
    return CaseModel(
        case_id="case001",
        image=image,
        spacing=spacing,
        origin=(0.0, 0.0, 0.0),
        direction=tuple(float(v) for v in np.eye(3).ravel()),
        seg=seg,
        paths={},
    )


def test_volume_and_size_match_geometry():
    case = make_box_case()
    metrics = compute_metrics(case)
    mandible = metrics["elements"]["mandible"]
    voxel_volume = 0.3 * 0.4 * 0.5
    assert mandible["voxels"] == 3 * 5 * 6
    assert mandible["volume_mm3"] == pytest.approx(90 * voxel_volume, rel=1e-6)
    assert mandible["size_mm"]["x"] == pytest.approx(6 * 0.5)
    assert mandible["size_mm"]["y"] == pytest.approx(5 * 0.4)
    assert mandible["size_mm"]["z"] == pytest.approx(3 * 0.3)


def test_components_count_counts_disjoint_regions():
    case = make_box_case()
    metrics = compute_metrics(case)
    assert metrics["elements"]["mandible"]["components"] == 1
    assert metrics["elements"]["teeth"]["components"] == 1

    case.seg[8, 18, 26] = MANDIBLE  # 再加一个孤立体素
    metrics = compute_metrics(case)
    assert metrics["elements"]["mandible"]["components"] == 2


def test_quality_flags_unknown_labels_and_spacing():
    case = make_box_case(spacing=(0.3, 0.3, 0.3))
    case.seg[1, 1, 1] = 77
    metrics = compute_metrics(case)
    assert metrics["quality"]["unknown_labels"] == [77]
    assert metrics["quality"]["isotropic_0_30_mm"] is True
    check = {item["name"]: item for item in metrics["self_check"]["items"]}
    assert check["标签值在已知范围内"]["ok"] is False


def test_metrics_are_json_serializable_and_carry_source():
    case = make_box_case()
    metrics = compute_metrics(case)
    payload = metrics_to_json(metrics)
    loaded = json.loads(payload)
    assert loaded["case_id"] == "case001"
    assert loaded["disclaimer"] == DISCLAIMER
    assert "分割标签体素" in loaded["source_note"]
    assert loaded["elements"]["mandible"]["source"].startswith("由 case001")
    # 未出现的元素不得被编造出来
    assert "maxilla" not in loaded["elements"]
    assert loaded["self_check"]["score"] == metrics["self_check"]["score"]


def test_canonical_note_about_merged_teeth():
    case = make_box_case()
    metrics = compute_metrics(case)
    entry = metrics["elements"]["teeth"]
    assert "不能逐颗" in entry["note"] or "合并类" in entry["note"]
    assert entry["reliable"] is False
    assert metrics["elements"]["mandible"]["reliable"] is True


def test_metrics_runs_on_synthetic_case_within_budget():
    from oral_segmentation.synthetic import make_synthetic_case

    case = make_synthetic_case(case_id="case002", shape=(48, 96, 96), with_metrics=False)
    metrics = compute_metrics(case)
    assert set(metrics["elements"]) == {"teeth", "maxilla", "mandible", "canal_left", "canal_right"}
    assert metrics["compute_seconds"] < 5.0
    assert all(entry["volume_mm3"] > 0 for entry in metrics["elements"].values())


def test_format_metrics_lines_is_two_column_pairs():
    from oral_segmentation.synthetic import make_synthetic_case

    case = make_synthetic_case(case_id="case003", shape=(48, 96, 96), with_metrics=False)
    rows = format_metrics_lines(compute_metrics(case))
    assert rows and all(len(row) == 2 for row in rows)
    assert any("质量自检分" == row[0] for row in rows)
    # SSR-4.5：每条参考在界面上也要能追到来源
    assert any("测量来源" == row[0] for row in rows)
