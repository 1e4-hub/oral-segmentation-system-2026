# -*- coding: utf-8 -*-
"""demo 走查脚本：不用眼睛也能判定「界面跑起来了、数据是对的」。

做三件事：
  1. offscreen 下装配 MainWindow，读界面状态（元素树分组/测量表/三视图/三维标题/免责声明/状态栏）
  2. 走一遍真实交互：显隐切换 → 画笔涂改 → 撤销/重做 → 导出 → 校验导出物
  3. 对 run_gui.py 生成的截图做像素统计（判"是不是空白/单一颜色"）

用法（在 gui_workspace 目录下）：
    .venv\\Scripts\\python.exe scripts\\verify_demo.py
    .venv\\Scripts\\python.exe scripts\\verify_demo.py --shot output\\demo_20261215.png
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJECT_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from oral_segmentation import pipeline  # noqa: E402
from oral_segmentation.case_model import DISCLAIMER  # noqa: E402
from oral_segmentation.ui.main_window import MainWindow  # noqa: E402
from oral_segmentation.undo import AXIS_Z  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print("  [%s] %-52s %s" % ("OK" if ok else "--", name, detail))
    if not ok:
        FAILS.append(name)


def shot_stats(path: str) -> None:
    print("\n=== 3. 截图像素统计 ===")
    if not os.path.isfile(path):
        check("截图存在: %s" % os.path.basename(path), False, "文件不存在")
        return
    img = QtGui.QImage(path)
    check("截图可读", not img.isNull(), "%dx%d  %d KB" % (
        img.width(), img.height(), os.path.getsize(path) // 1024))
    if img.isNull():
        return
    # 采样统计：不同颜色数 + 非纯色判定
    step = max(1, max(img.width(), img.height()) // 220)
    colors = set()
    lum = []
    for y in range(0, img.height(), step):
        for x in range(0, img.width(), step):
            c = img.pixelColor(x, y)
            colors.add((c.red(), c.green(), c.blue()))
            lum.append(0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue())
    span = max(lum) - min(lum) if lum else 0
    check("画面不是单色（有内容）", len(colors) >= 20 and span > 40,
          "采样颜色种类=%d  亮度跨度=%.0f" % (len(colors), span))
    # 中/右区域应比纯背景更"花"（三视图与三维各占一块）
    w, h = img.width(), img.height()
    for label, x0, x1 in (("左区(元素树)", 0.02, 0.20),
                          ("中区(三视图)", 0.24, 0.62),
                          ("右区(3D)", 0.64, 0.98)):
        cols = set()
        for y in range(int(h * 0.10), int(h * 0.62), 8):
            for x in range(int(w * x0), int(w * x1), 8):
                c = img.pixelColor(x, y)
                cols.add((c.red(), c.green(), c.blue()))
        check("%s 有内容" % label, len(cols) >= 8, "颜色种类=%d" % len(cols))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", default=os.path.join(PROJECT_ROOT, "output", "demo_20261215.png"))
    ap.add_argument("--shot3d", default=os.path.join(PROJECT_ROOT, "output", "demo_20261215_3d.png"))
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "output", "demo_check"))
    args = ap.parse_args()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])

    print("=== 1. 装配（offscreen，无显示器）===")
    session = pipeline.build_session(pipeline.load_demo_case())
    case = session.case
    print("  病例: %s  影像=%s  标签=%s  体素=%s" % (
        case.case_id, case.image.shape, case.seg.shape, case.spacing))
    print("  影像强度: %s" % {k: round(v, 1) for k, v in list(case.meta["intensity"].items())[:5]})
    print("  数据来源: %s" % case.meta["data_origin"])

    window = MainWindow(session=session, output_dir=args.out)
    window.resize(1600, 950)
    QtWidgets.QApplication.processEvents()

    titles = [window.tree.topLevelItem(i).text(0) for i in range(window.tree.topLevelItemCount())]
    print("\n  元素树分组: %s" % " | ".join(titles))
    check("元素树 ≥2 个分组", window.tree.topLevelItemCount() >= 2, str(window.tree.topLevelItemCount()))
    check("有'承诺精度'分组", any("承诺精度" in t for t in titles))
    check("有'仅可视化'分组", any("仅可视化" in t for t in titles))
    check("逐颗牙单独分组", any("逐颗牙（FDI 独立标签" in t for t in titles))
    check("无'未知标签'分组", not any("未知" in t for t in titles))
    check("元素树含 36 个独立前景元素", len(window.tree._items) == 36, str(len(window.tree._items)))
    check("标签语义为规范 36 类", case.meta.get("label_scheme") == "canonical36"
          and "牙 11" == window.tree._items[1].text(0)
          and "上颌骨" == window.tree._items[33].text(0)
          and "下颌骨" == window.tree._items[34].text(0), str(case.meta.get("label_scheme")))

    rowcount = window.metrics_panel.table.rowCount()
    check("测量表有行", rowcount > 0, "%d 行" % rowcount)
    check("三视图切片数=Z 维", window.slice_views[AXIS_Z].canvas.slice_count() == case.image.shape[0],
          "%d 层" % window.slice_views[AXIS_Z].canvas.slice_count())
    check("三维面板标题", window.view3d.title.text().startswith("三维网格"), window.view3d.title.text())
    check("免责声明在位", window.disclaimer_label.text() == DISCLAIMER)
    check("状态栏提示合成数据", "合成" in window.statusBar().currentMessage(),
          window.statusBar().currentMessage()[:48])
    check("导出按钮可用", window.export_action.isEnabled())

    print("\n=== 2. 交互走查（显隐 → 画笔 → 撤销 → 重做 → 导出）===")
    window._on_visibility(33, False)
    check("取消勾选 33(上颌骨) 生效", not case.is_label_visible(33))
    window._on_visibility(34, False)
    check("取消勾选 34(下颌骨) 生效，且不影响牙 11", not case.is_label_visible(34) and case.is_label_visible(1))
    window._set_all_visible(True)
    check("全部显示生效", all(case.is_label_visible(v) for v in session.element_values()))

    session.editor.paint(AXIS_Z, 10, [(20, 20), (22, 20)], radius=2, label=1)
    check("画笔记录 1 步撤销", session.editor.undo_depth == 1, "depth=%d" % session.editor.undo_depth)
    window._undo()
    check("撤销回到 0 步", session.editor.undo_depth == 0)
    window._redo()
    check("重做回到 1 步", session.editor.undo_depth == 1)

    result = session.export(args.out)
    out_dir = result["output_dir"]
    print("  导出目录: %s" % out_dir)
    window.metrics_panel.set_check_report(result["report"])
    QtWidgets.QApplication.processEvents()
    expect = ["metrics.json", "check_report.json", "mask_patches.json",
              "%s_seg.nii.gz" % case.case_id]
    for name in expect:
        p = os.path.join(out_dir, name)
        check("导出 %s" % name, os.path.isfile(p),
              "%d KB" % (os.path.getsize(p) // 1024) if os.path.isfile(p) else "缺失")
    mesh_dir = os.path.join(out_dir, "mesh")
    if os.path.isdir(mesh_dir):
        stls = sorted(f for f in os.listdir(mesh_dir) if f.endswith(".stl"))
        check("mesh/ 下 36 个独立 STL（32 牙 + 4 非牙）", len(stls) == 36, ", ".join(stls))
        check("无旧合并类 teeth.stl", "teeth.stl" not in stls)
        check("逐牙网格 tooth_11/43/48.stl 均存在",
              all(f"tooth_{code}.stl" in stls for code in ("11", "43", "48")))
        for f in stls:
            check("  %s 非空" % f, os.path.getsize(os.path.join(mesh_dir, f)) > 1024,
                  "%.1f MB" % (os.path.getsize(os.path.join(mesh_dir, f)) / 1024 ** 2))
    else:
        check("mesh/ 目录", False, "缺失")
    report_txt = window.metrics_panel.report.toPlainText()
    check("校验报告含'水密'", "水密" in report_txt)
    check("校验报告含'未验证'", "未验证" in report_txt)

    window.close()

    shot_stats(args.shot)
    shot_stats(args.shot3d)

    print("\n" + "=" * 60)
    if FAILS:
        print("未通过 %d 项: %s" % (len(FAILS), ", ".join(FAILS)))
        return 1
    print("全部通过 ✔")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
