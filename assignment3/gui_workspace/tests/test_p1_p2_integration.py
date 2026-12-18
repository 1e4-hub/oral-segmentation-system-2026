"""P1 → P2 主入口回归：未分割的纯影像应能通过命令行生成 P3 可用的原始强度 NIfTI。"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from oral_segmentation import nifti, preprocess

GUI_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_script(script: str, *args: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"})
    return subprocess.run(
        [sys.executable, os.path.join(GUI_ROOT, "scripts", script), *args],
        cwd=GUI_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )


def test_cli_inspect_and_preprocess_accept_image_only_nifti(case_tmp):
    raw_dir = case_tmp / "image_only"
    raw_dir.mkdir()
    shape = (16, 32, 32)
    image = np.zeros(shape, dtype=np.float32)
    image[3:13, 6:26, 7:25] = 1200.0
    image[4:8, 10:20, 10:18] = 1800.0
    nifti.write_volume(
        str(raw_dir / "pat001_0000.nii.gz"),
        image,
        spacing=(0.6, 0.6, 0.6),
        origin=(1.0, 2.0, 3.0),
        dtype=np.float32,
    )

    inspected = _run_script(
        "inspect_case.py", "--case-dir", str(raw_dir), "--case-id", "pat001", "--json"
    )
    assert inspected.returncode == 0, inspected.stdout + inspected.stderr
    info = json.loads(inspected.stdout)
    assert info["case_id"] == "pat001"
    assert info["kind"] == "nifti"
    assert info["shape_zyx"] == list(shape)
    assert info["has_seg"] is False

    out_dir = case_tmp / "pat001_preprocessed"
    processed = _run_script(
        "preprocess_case.py",
        "--case-dir", str(raw_dir),
        "--case-id", "pat001",
        "--out-dir", str(out_dir),
        "--json",
    )
    assert processed.returncode in (0, 3), processed.stdout + processed.stderr
    payload = json.loads(processed.stdout)
    assert payload["case_id"] == "pat001"
    assert payload["resampled"]["target_spacing_mm"] == pytest.approx(
        [0.3, 0.3, 0.3], abs=1e-7
    )
    expected_shape = preprocess.compute_new_shape(shape, (0.6, 0.6, 0.6), (0.3, 0.3, 0.3))
    assert payload["resampled"]["new_shape_zyx"] == list(expected_shape)

    raw_path = out_dir / "pat001_0000.nii.gz"
    assert raw_path.is_file()
    assert not (out_dir / "pat001_seg.nii.gz").exists()
    raw = nifti.read_nifti(str(raw_path))
    assert raw["array"].shape == expected_shape
    assert raw["spacing"] == pytest.approx((0.3, 0.3, 0.3), abs=1e-4)
    assert np.allclose(raw["affine"][:3, :3], np.diag([0.3, 0.3, 0.3]), atol=1e-5)
    assert preprocess.looks_already_normalized(raw["array"]) is False
    assert any("没有分割标签" in item for item in payload["warnings"])
