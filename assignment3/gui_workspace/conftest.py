"""pytest 全局配置：导入路径、offscreen Qt、以及项目内的测试临时目录。

设计考虑：

* 把 ``src`` 加进导入路径，测试无需安装成包；
* Qt 走 **offscreen** 平台，并在测试中关闭 VTK 原生窗口（网格提取与导出仍完整测试），
  这样无显示器的机器也能跑；
* 提供一个项目内的临时目录夹具 :func:`case_tmp`，**不使用 pytest 的 tmp_path**：
  受限环境（某些沙箱/受管机器）下系统临时目录可能不可写，测试不该因此失败；
  临时目录放在已被 .gitignore 排除的 ``logs/_tmp_tests/`` 下，测完即删。
"""

from __future__ import annotations

import os
import shutil
import sys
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

#: 测试临时目录根（logs/ 已被 .gitignore 排除）
TMP_ROOT = PROJECT_ROOT / "logs" / "_tmp_tests"


@pytest.fixture()
def case_tmp(request) -> Path:
    """给单个测试用的干净临时目录（项目内、自动清理）。"""
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    name = "".join(ch for ch in request.node.name if ch.isalnum() or ch in "_-")[:40]
    path = TMP_ROOT / f"{name or 'test'}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
