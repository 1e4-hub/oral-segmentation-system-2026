"""命令行入口（源码）：``python run_cli.py <version|inspect|preprocess|predict|export> ...``。

冻结发行版对应 ``OralSegCli.exe``；无界面运行，不导入 Qt。
"""

from __future__ import annotations

import os
import sys

if not getattr(sys, "frozen", False):
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    SRC = os.path.join(PROJECT_ROOT, "src")
    if SRC not in sys.path:
        sys.path.insert(0, SRC)

from oral_segmentation.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
