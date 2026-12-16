# -*- coding: utf-8 -*-
"""截图留证统计：对任意 PNG 采样颜色种类/亮度跨度，判断画面是否真的有内容。

用法（gui_workspace 目录下，offscreen 即可）：
    .venv\\Scripts\\python.exe scripts\\shot_stats.py output\\real_20261215.png output\\real_20261215_3d.png
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from PySide6 import QtGui  # noqa: E402


def stats(path: str) -> int:
    if not os.path.isfile(path):
        print("缺失: %s" % path)
        return 1
    img = QtGui.QImage(path)
    if img.isNull():
        print("读不出: %s" % path)
        return 1
    w, h = img.width(), img.height()
    step = max(1, max(w, h) // 240)
    colors, lum = set(), []
    for y in range(0, h, step):
        for x in range(0, w, step):
            c = img.pixelColor(x, y)
            colors.add((c.red(), c.green(), c.blue()))
            lum.append(0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue())
    span = (max(lum) - min(lum)) if lum else 0.0
    verdict = "有内容" if (len(colors) >= 20 and span > 40) else "疑似空白"
    print("%-28s %4dx%-5d %6d KB  颜色种类=%-5d 亮度跨度=%5.0f  -> %s" % (
        os.path.basename(path), w, h, os.path.getsize(path) // 1024,
        len(colors), span, verdict))
    return 0 if verdict == "有内容" else 1


if __name__ == "__main__":
    rc = 0
    for p in sys.argv[1:]:
        rc |= stats(p)
    raise SystemExit(rc)
