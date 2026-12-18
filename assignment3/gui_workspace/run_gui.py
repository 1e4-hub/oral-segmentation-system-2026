"""一键启动脚本（在 gui_workspace 目录下运行）。

.. code-block:: text

    .venv\\Scripts\\python.exe run_gui.py                 # 打开空界面，手动选病例
    .venv\\Scripts\\python.exe run_gui.py --demo           # 载入合成演示数据
    .venv\\Scripts\\python.exe run_gui.py --case-dir data\\case001

不需要安装成包：本脚本把 ``src`` 加入 ``sys.path`` 后再调用应用入口。
"""

from __future__ import annotations

import os
import sys

if not getattr(sys, "frozen", False):
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    SRC = os.path.join(PROJECT_ROOT, "src")
    if SRC not in sys.path:
        sys.path.insert(0, SRC)

os.environ.setdefault("MPLBACKEND", "Agg")

from oral_segmentation.ui.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
