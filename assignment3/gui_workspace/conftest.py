"""pytest 全局配置：导入路径、offscreen Qt、以及测试临时目录根。

设计考虑：

* 把 ``src`` 加进导入路径，测试无需安装成包；
* Qt 走 **offscreen** 平台，并在测试中关闭 VTK 原生窗口（网格提取与导出仍完整测试），
  这样无显示器的机器也能跑；
* 提供临时目录夹具 :func:`case_tmp`，**不使用 pytest 的 tmp_path**：
  受限环境（某些沙箱/受管机器）下系统临时目录可能不可写，测试不该因此失败；
* 临时目录根挑"**短且可写**"的位置：Windows 的 MAX_PATH 是 260，项目路径一长
  （例如 ``D:\\Oral system\\...\\assignment3\\gui_workspace``），P3（inference）的
  测试会把 fake nnU-Net 目录搭得很深，就会报 WinError 206（文件名或扩展名太长）。
  优先级：``ORAL_SEG_TEST_TMPDIR`` 环境变量 > 系统临时目录 > 同卷短目录 > 项目内 ``logs/``。
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
# 测试环境不创建 VTK 原生渲染窗口（网格提取与导出仍被完整测试）
os.environ.setdefault("ORAL_SEG_DISABLE_3D", "1")

PROJECT_ROOT = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _resolve_tmp_root() -> Path:
    """挑一个"短且可写"的临时目录根（避免 Windows MAX_PATH 260 限制）。"""
    candidates: list[Path] = []
    override = os.environ.get("ORAL_SEG_TEST_TMPDIR")
    if override:
        candidates.append(Path(override))
    candidates.append(Path(tempfile.gettempdir()) / "oral_seg_tests")
    anchor = PROJECT_ROOT.anchor
    if anchor and len(str(PROJECT_ROOT)) > 60:
        # 项目路径偏长 → 给一个同卷（如 D:\）的短目录候选
        candidates.append(Path(anchor) / "os_tests_tmp")
    candidates.append(PROJECT_ROOT / "logs" / "_tmp_tests")

    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return candidate
        except Exception:
            continue
    raise RuntimeError(
        "找不到可写的测试临时目录；请设置 ORAL_SEG_TEST_TMPDIR 指向一个短路径目录"
    )


#: 测试临时目录根
TMP_ROOT = _resolve_tmp_root()


@pytest.fixture()
def case_tmp(request) -> Path:
    """给单个测试用的干净临时目录（自动清理）。

    目录名刻意取短（28 字符 + 6 位随机），给 P3 测试的深层 fake 目录留出余量。
    """
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    name = "".join(ch for ch in request.node.name if ch.isalnum() or ch in "_-")[:28]
    path = TMP_ROOT / f"{name or 'test'}-{uuid.uuid4().hex[:6]}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
