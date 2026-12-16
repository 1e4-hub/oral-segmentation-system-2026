r"""命令行导出：病例目录 → STL / 分元素文件 + 客观测量 + 校验报告。

用法（在 gui_workspace 目录下）：

.. code-block:: text

    .\.venv\Scripts\python.exe scripts\export_case.py --case-dir data\demo001
    .\.venv\Scripts\python.exe scripts\export_case.py --case-dir data\case001 --out-dir output --elements tooth_11,tooth_43,mandible

输入 seg 必须是接口 v2 的规范 36 类（0 背景、1–32 FDI 逐牙、33–36 颌骨/牙槽管），
不能直接使用旧版 coarse 0–5 预测。

不带界面，适合批量跑、也适合在评审现场演示"导出后的文件到底长什么样"。
导出布局见 ``docs/environment_and_startup.md`` §5（与接口文档 §4 一致，另加
``check_report.json`` 与 ``mask_patches.json``）。

退出码：0 = 全部元素水密可交付；3 = 存在非水密元素（仍会写出文件，但会明确告警）。
"""

from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJECT_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from oral_segmentation import pipeline  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True, help="病例目录（含 {case_id}_seg.nii.gz）")
    parser.add_argument(
        "--out-dir",
        default=os.path.join(PROJECT_ROOT, "output"),
        help="导出根目录（默认 <gui_workspace>/output）",
    )
    parser.add_argument(
        "--elements",
        default=None,
        help="只导出指定元素，逗号分隔：tooth_11,…,tooth_48,maxilla,mandible,canal_left,canal_right",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    elements = [item.strip() for item in args.elements.split(",")] if args.elements else None

    case = pipeline.run(args.case_dir)
    session = pipeline.build_session(case)
    result = session.export(args.out_dir, elements=elements)

    report = result["report"]
    print(f"病例：{result['case_id']}")
    print(f"输出目录：{result['output_dir']}")
    print(f"总判定：{report['verdict']}")
    print("文件：")
    for entry in result["files"]:
        size = entry.get("bytes")
        suffix = f"（{size} 字节）" if size else ""
        print(f"  {entry['path']}{suffix}")
    if report.get("unverified"):
        print(f"未验证项（不得当作通过）：{report['unverified']}")
    print("提示：32 个 FDI 牙位为独立标签、可分别导出，但精度因牙位而异、非临床承诺；上颌骨与牙槽管仅可视化、精度未承诺。")
    return 0 if report.get("watertight_all") else 3


if __name__ == "__main__":
    raise SystemExit(main())
