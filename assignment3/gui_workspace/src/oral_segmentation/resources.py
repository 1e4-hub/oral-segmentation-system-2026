"""运行位置解析：源码运行与 PyInstaller 冻结发行版使用同一套 API。

交付目录（Windows onedir）约定::

    OralSeg-1.0.0-win64/
    ├─ OralSeg.exe                 # GUI（PyInstaller，windowed）
    ├─ _internal/                  # GUI 运行库；只读资源 config/、trainers/ 在 _MEIPASS
    ├─ OralSegCli.exe              # CLI（PyInstaller，console）
    ├─ _internal_cli/              # CLI 运行库；同样带只读资源
    ├─ runtime/python/python.exe   # 随包携带的独立 Python（仅推理使用）
    └─ models/
       ├─ unified36-coarse-fine-v1.0/  # 发布权重结果根
       └─ _nnunet_scratch/{raw,preprocessed}/

源码运行时只读资源位于 ``gui_workspace/``，可写输出仍位于 ``gui_workspace/output``。
冻结运行时只读资源随包，输出默认写到 ``%LOCALAPPDATA%/OralSeg/output``（可用
``ORAL_SEG_OUTPUT_DIR`` 覆盖），不向安装目录写入。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR_NAME = "OralSeg"
MODEL_DIR_NAME = "unified36-coarse-fine-v1.0"
SCRATCH_DIR_NAME = "_nnunet_scratch"


def is_frozen() -> bool:
    """是否运行在 PyInstaller 冻结程序中。"""
    return bool(getattr(sys, "frozen", False))


def source_root() -> Path:
    """源码工作区根（``assignment3/gui_workspace``）。"""
    return Path(__file__).resolve().parents[2]


def resource_root() -> Path:
    """只读资源根：冻结时是 PyInstaller 的 ``_MEIPASS``，源码时是工作区。"""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent / "_internal"
    return source_root()


def resource_path(*parts: str | os.PathLike[str]) -> Path:
    return resource_root().joinpath(*parts)


def bundle_root() -> Path:
    """发行版根目录（含 runtime/、models/）；源码运行时退回工作区。"""
    if not is_frozen():
        return source_root()
    exe_dir = Path(sys.executable).resolve().parent
    if (exe_dir / "runtime").is_dir() or (exe_dir / "models").is_dir():
        return exe_dir
    # 兼容把 exe 放进子目录（例如 bin/）的部署方式
    if (exe_dir.parent / "runtime").is_dir() or (exe_dir.parent / "models").is_dir():
        return exe_dir.parent
    return exe_dir


def writable_root(base: str | os.PathLike[str] | None = None) -> Path:
    """报告/预处理/预测/导出等可写数据的根目录。"""
    if base is not None:
        return Path(base)
    override = os.environ.get("ORAL_SEG_OUTPUT_DIR")
    if override and override.strip():
        return Path(override)
    if is_frozen():
        local = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if local:
            return Path(local) / APP_DIR_NAME
        return Path.home() / f".{APP_DIR_NAME.lower()}"
    return source_root()


def default_output_root(base: str | os.PathLike[str] | None = None) -> Path:
    return writable_root(base) / "output"


def default_logs_root(base: str | os.PathLike[str] | None = None) -> Path:
    return writable_root(base) / "logs"


def bundled_runtime_python() -> Path:
    return bundle_root() / "runtime" / "python" / "python.exe"


def bundled_models_root() -> Path:
    return bundle_root() / "models" / MODEL_DIR_NAME


def bundled_scratch_root() -> Path:
    return bundle_root() / "models" / SCRATCH_DIR_NAME
