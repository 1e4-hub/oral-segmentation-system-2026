"""写入交付 BUILD_INFO.json，并记录构建环境与随包推理环境的精确包版本。"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

_FREEZE_CODE = r"""
import importlib.metadata as m
import json
rows = {}
for d in m.distributions():
    name = d.metadata.get("Name")
    if name:
        key = name.lower().replace("_", "-")
        rows.setdefault(key, []).append([name, d.version])
out = []
for key in sorted(rows):
    versions = sorted(set(v for _, v in rows[key]))
    name = sorted(rows[key])[0][0]
    out.append(f"{name}=={versions[-1]}" + ("" if len(versions) == 1 else f"  # metadata also reports: {versions[:-1]}"))
print("\n".join(out))
"""


def _freeze(python: str) -> list[str]:
    result = subprocess.run(
        [python, "-X", "utf8", "-c", _FREEZE_CODE],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"freeze failed for {python}: {result.stderr}")
    return [line for line in result.stdout.splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", required=True)
    parser.add_argument("--runtime-python", required=True)
    parser.add_argument("--app-version", required=True)
    parser.add_argument("--interface-version", required=True)
    parser.add_argument("--delivery-id", required=True)
    args = parser.parse_args()

    release = Path(args.release).resolve()
    runtime_python = str(Path(args.runtime_python).resolve())
    payload = {
        "app_name": "OralSeg",
        "app_version": args.app_version,
        "interface_version": args.interface_version,
        "delivery_id": args.delivery_id,
        "built_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "gui_packaging": "PyInstaller onedir (windowed OralSeg.exe + console OralSegCli.exe)",
        "gui_python": sys.version,
        "pyinstaller_version": metadata.version("pyinstaller"),
        "build_environment_packages": _freeze(sys.executable),
        "bundled_inference_runtime_python": runtime_python,
        "bundled_inference_runtime_version": subprocess.run(
            [runtime_python, "--version"], capture_output=True, text=True, timeout=30
        ).stdout.strip(),
        "bundled_inference_runtime_packages": _freeze(runtime_python),
        "bundled_model_release": "coarse-fine-unified36-v1.0",
        "bundled_model_result_root": "models/unified36-coarse-fine-v1.0",
        "model_manifest": "MODEL_MANIFEST.sha256",
        "notes": [
            "模型权重为公开 Release coarse-fine-unified36-v1.0 的原始文件，未改写 checkpoint。",
            "推理使用随包 runtime/python 与随包模型；不需要外接云环境、已有 Python 或本机 nnU-Net 配置。",
            "GUI/CLI 输出默认在 %LOCALAPPDATA%/OralSeg/output；可用 --output-dir 或 ORAL_SEG_OUTPUT_DIR 覆盖。",
            "status=completed / watertight_all=true 等仅表示流程与结构检查，不代表临床精度或可打印许可。",
        ],
    }
    (release / "BUILD_INFO.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("wrote", release / "BUILD_INFO.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
