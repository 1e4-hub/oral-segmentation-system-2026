# -*- coding: utf-8 -*-
"""真实病例的无界面走查（P1 读入 → P4 提网格 → P5 测量 → P6 导出与校验）。

用 ToothFairy2F_023 上的真实影像 + 规范 36 类统一预测（fine 逐牙结果与 coarse
颌骨/牙槽管组合，见 ``fine_single_case_test_20261216/test_notes.md``），验证合成数据
之外的真实链路。v2 基线只按规范 36 类解释 seg；旧版 coarse 0–5 不能直接传入。

用法（gui_workspace 目录下）：
    .venv\\Scripts\\python.exe scripts\\verify_real_case.py
    .venv\\Scripts\\python.exe scripts\\verify_real_case.py --image <img> --seg <unified36_seg> --out output\\real_case
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJECT_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from oral_segmentation import pipeline  # noqa: E402

DEFAULT_IMAGE = r"D:\nnunet_tf2\raw\Dataset112_ToothFairy2\imagesTr\ToothFairy2F_023_0000.nii.gz"
DEFAULT_SEG = os.path.join(PROJECT_ROOT, "..", "fine_single_case_test_20261216",
                           "ToothFairy2F_023_unified36_seg.nii.gz")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--seg", default=DEFAULT_SEG)
    ap.add_argument("--case-id", default="ToothFairy2F_023")
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "output", "real_case_verify"))
    args = ap.parse_args()

    print("=== P1 读入 ===")
    t0 = time.time()
    case = pipeline.open_files(args.image, args.seg, case_id=args.case_id)
    print("  用时 %.1f s" % (time.time() - t0))
    print("  影像 %s  spacing=%s  origin=%s" % (
        case.image.shape, tuple(round(v, 3) for v in case.spacing),
        tuple(round(v, 3) for v in case.origin)))
    print("  标签 %s  dtype=%s  取值=%s" % (
        case.seg.shape, case.seg.dtype, sorted(int(v) for v in set(case.seg.reshape(-1)))))
    print("  标签方案=%s  前景元素=%d" % (case.meta.get("label_scheme"), len(case.element_values())))
    print("  强度 min=%.0f max=%.0f" % (float(case.image.min()), float(case.image.max())))

    print("\n=== P5 客观测量 ===")
    group_tags = {
        "teeth": "  （逐牙独立，精度因牙位而异）",
        "visual": "  （仅可视化，精度未承诺）",
        "reliable": "  （当前承诺精度类别）",
    }
    for key, m in case.metrics.get("elements", {}).items():
        print("  %-12s 体素=%10d 体积=%9.2f cm³  尺寸=%s mm%s" % (
            key, m.get("voxels", 0), m.get("volume_mm3", 0.0) / 1000.0,
            [round(v, 1) for v in (m.get("size_mm") or {}).values()][:3] if isinstance(
                m.get("size_mm"), dict) else m.get("size_mm"),
            group_tags.get(m.get("group"), "")))
    print("  质量: %s" % json.dumps(case.metrics.get("quality", {}), ensure_ascii=False)[:220])

    print("\n=== P4/P6 提网格 + 导出 ===")
    session = pipeline.build_session(case)
    t0 = time.time()
    result = session.export(args.out)
    print("  导出用时 %.1f s" % (time.time() - t0))
    out_dir = result["output_dir"]
    print("  输出目录: %s" % out_dir)

    for root, _dirs, files in os.walk(out_dir):
        for f in sorted(files):
            p = os.path.join(root, f)
            print("    %-28s %8.1f KB" % (os.path.relpath(p, out_dir), os.path.getsize(p) / 1024.0))

    rep = result["report"]
    print("\n  水密性总判: %s" % rep.get("watertight_all"))
    print("  未通过元素: %s" % (rep.get("failed_elements") or "无"))
    for name, e in (rep.get("elements") or {}).items():
        print("    %-12s watertight=%-5s 三角面=%-8s 开放边=%-6s 非流形边=%-4s 未验证=%s" % (
            name, e.get("watertight"), e.get("triangles"), e.get("open_edges"),
            e.get("non_manifold_edges"), e.get("unverified")))
    print("\n  未验证项: %s" % rep.get("unverified"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
