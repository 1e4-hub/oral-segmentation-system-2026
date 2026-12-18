"""后端串联（pipeline.run）的测试：缺环必须明确报错，不许静默成功。"""

from __future__ import annotations

import numpy as np
import pytest

from oral_segmentation import pipeline
from oral_segmentation.synthetic import make_synthetic_case, write_synthetic_case

SMALL = (48, 96, 96)


def test_run_rejects_missing_directory(case_tmp):
    with pytest.raises(pipeline.PipelineUnavailable, match="病例目录不存在"):
        pipeline.run(str(case_tmp / "nope"))


def test_run_reports_missing_seg_instead_of_pretending(case_tmp):
    write_synthetic_case(str(case_tmp), case_id="case001", shape=SMALL)
    (case_tmp / "case001_seg.nii.gz").unlink()
    with pytest.raises(pipeline.PipelineUnavailable, match="还没有分割结果"):
        pipeline.run(str(case_tmp))


def test_run_loads_case_and_computes_metrics(case_tmp):
    write_synthetic_case(str(case_tmp), case_id="case001", shape=SMALL)
    case = pipeline.run(str(case_tmp))
    assert case.case_id == "case001"
    assert case.has_seg
    assert case.metrics and case.metrics["case_id"] == "case001"
    assert sorted(case.element_values()) == list(range(1, 37))
    assert case.meta["label_scheme"] == "canonical36"


def test_run_can_skip_metrics(case_tmp):
    write_synthetic_case(str(case_tmp), case_id="case001", shape=SMALL)
    case = pipeline.run(str(case_tmp), compute_metrics_now=False)
    assert case.metrics == {}


def test_open_files_without_seg_is_allowed_with_warning(case_tmp):
    write_synthetic_case(str(case_tmp), case_id="case002", shape=SMALL)
    with pytest.warns(UserWarning):
        case = pipeline.open_files(
            str(case_tmp / "case002_0000.nii.gz"), None, case_id="case002"
        )
    assert not case.has_seg
    assert case.metrics == {}


def test_load_demo_case_is_explicitly_synthetic():
    case = pipeline.load_demo_case()
    assert case.meta["data_origin"].startswith("synthetic")
    assert "不得用于精度结论" in case.meta["data_origin"]
    assert case.metrics


def test_build_session_uses_precomputed_metrics():
    case = make_synthetic_case(case_id="case003", shape=SMALL, with_metrics=True)
    session = pipeline.build_session(case)
    assert session.metrics is case.metrics
    assert session.ensure_metrics() is case.metrics


def test_run_respects_explicit_case_id(case_tmp):
    write_synthetic_case(str(case_tmp), case_id="case001", shape=SMALL)
    case = pipeline.run(str(case_tmp), case_id="named_case")
    assert case.case_id == "named_case"


def test_run_can_explicitly_load_image_only_for_preprocessing(case_tmp):
    """纯影像默认仍拒绝展示；显式 require_seg=False 时应可读并交给 P2/P3。"""
    write_synthetic_case(str(case_tmp), case_id="case001", shape=SMALL)
    (case_tmp / "case001_seg.nii.gz").unlink()
    case = pipeline.run(
        str(case_tmp), case_id="case001", require_seg=False, compute_metrics_now=False
    )
    assert case.case_id == "case001"
    assert case.shape == SMALL
    assert not case.has_seg
    assert case.metrics == {}
