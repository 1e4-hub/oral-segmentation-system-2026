"""交付冻结回归：源码/冻结路径解析、随包推理默认值、版本与稳定 CLI 接口。"""

from __future__ import annotations

import json
import os
import sys

import pytest

from oral_segmentation import cli, preprocess, resources
from oral_segmentation.inference import InferenceConfig, bundled_inference_defaults
from oral_segmentation.version import (
    APP_VERSION,
    INTERFACE_VERSION,
    PREPROCESS_SCHEMA,
    PREDICTION_SCHEMA,
    version_info,
)


def _fake_frozen_tree(case_tmp, monkeypatch):
    root = case_tmp / "OralSeg-1.0.0-win64"
    internal = root / "_internal"
    (internal / "config").mkdir(parents=True)
    (internal / "trainers").mkdir(parents=True)
    (root / "runtime" / "python").mkdir(parents=True)
    (root / "runtime" / "python" / "python.exe").write_bytes(b"fake")
    (root / "models" / "unified36-coarse-fine-v1.0").mkdir(parents=True)
    (root / "models" / "_nnunet_scratch" / "raw").mkdir(parents=True)
    (root / "models" / "_nnunet_scratch" / "preprocessed").mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    monkeypatch.setattr(sys, "executable", str(root / "OralSeg.exe"))
    monkeypatch.delenv("ORAL_SEG_OUTPUT_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(case_tmp / "localappdata"))
    return root, internal


def test_version_and_frozen_schema_constants():
    info = version_info()
    assert info["app_version"] == APP_VERSION == "1.0.0"
    assert info["interface_version"] == INTERFACE_VERSION == "v2"
    assert info["prediction_report_schema"] == PREDICTION_SCHEMA == "oral-unified36-prediction-v1"
    assert info["preprocess_report_schema"] == PREPROCESS_SCHEMA == "oral-preprocess-report-v1"
    cfg = preprocess.PreprocessConfig()
    assert info["default_preprocess_fingerprint"] == cfg.fingerprint() == "1e476abe1771ab8f"
    assert info["release_plans_preprocess_fingerprint"] == "da0e29e8519ad233"
    assert info["case_model_schema"] == "canonical36"


def test_frozen_resources_and_writable_root(case_tmp, monkeypatch):
    root, internal = _fake_frozen_tree(case_tmp, monkeypatch)
    assert resources.is_frozen() is True
    assert resources.bundle_root() == root
    assert resources.resource_root() == internal
    assert resources.resource_path("config", "preprocess.json") == internal / "config" / "preprocess.json"
    assert resources.resource_path("trainers") == internal / "trainers"
    assert resources.bundled_runtime_python() == root / "runtime" / "python" / "python.exe"
    assert resources.bundled_models_root() == root / "models" / "unified36-coarse-fine-v1.0"
    assert resources.bundled_scratch_root() == root / "models" / "_nnunet_scratch"
    assert resources.writable_root() == case_tmp / "localappdata" / "OralSeg"
    assert resources.default_output_root() == case_tmp / "localappdata" / "OralSeg" / "output"
    monkeypatch.setenv("ORAL_SEG_OUTPUT_DIR", str(case_tmp / "custom_out"))
    assert resources.writable_root() == case_tmp / "custom_out"


def test_frozen_inference_defaults_to_bundled_runtime_and_can_be_overridden(case_tmp, monkeypatch):
    root, _ = _fake_frozen_tree(case_tmp, monkeypatch)
    cfg = InferenceConfig.from_env(environ={})
    assert cfg.nnunet_python == str(root / "runtime" / "python" / "python.exe")
    assert cfg.nnunet_results == str(root / "models" / "unified36-coarse-fine-v1.0")
    assert cfg.nnunet_raw == str(root / "models" / "_nnunet_scratch" / "raw")
    assert cfg.nnunet_preprocessed == str(root / "models" / "_nnunet_scratch" / "preprocessed")
    assert cfg.device == "cuda" and cfg.low_vram is False
    assert cfg.nnunet_ext_trainer == ""  # defaults to bundled _MEIPASS/trainers
    assert cfg.maxilla_min_voxels == 10000 and cfg.canal_left_min_voxels == 1000
    overridden = InferenceConfig.from_env(
        environ={
            "ORAL_SEG_DEVICE": "cpu", "ORAL_SEG_LOW_VRAM": "true", "ORAL_SEG_STEP_SIZE": "0.75",
            "ORAL_SEG_MAXILLA_MIN_VOXELS": "12000", "ORAL_SEG_CANAL_LEFT_MIN_VOXELS": "750",
        }
    )
    assert overridden.device == "cpu" and overridden.low_vram is True
    assert overridden.step_size == pytest.approx(0.75)
    assert overridden.maxilla_min_voxels == 12000 and overridden.canal_left_min_voxels == 750
    assert overridden.nnunet_results == cfg.nnunet_results
    bundled = bundled_inference_defaults()
    assert bundled["nnunet_python"] == cfg.nnunet_python


def test_frozen_user_json_overrides_bundled_defaults(case_tmp, monkeypatch):
    root, _ = _fake_frozen_tree(case_tmp, monkeypatch)
    local = case_tmp / "localappdata" / "OralSeg" / "logs"
    local.mkdir(parents=True)
    (local / "inference.local.json").write_text(
        json.dumps({"device": "cpu", "min_component_voxels": 42}), encoding="utf-8"
    )
    cfg = InferenceConfig.from_env(environ={})
    assert cfg.device == "cpu" and cfg.min_component_voxels == 42
    assert cfg.nnunet_python == str(root / "runtime" / "python" / "python.exe")


def test_cli_version_and_inspect_work_without_gui(case_tmp, capsys):
    assert cli.main(["version", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["app_version"] == APP_VERSION
    from oral_segmentation import nifti

    image = case_tmp / "case001_0000.nii.gz"
    data = (__import__("numpy").arange(8 * 16 * 16, dtype="float32").reshape(8, 16, 16))
    nifti.write_volume(str(image), data, spacing=(0.3, 0.3, 0.3), dtype="float32")
    assert cli.main(["inspect", "--image", str(image), "--json"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["case_id"] == "case001"
    assert inspected["shape_zyx"] == [8, 16, 16]
    assert inspected["has_seg"] is False

