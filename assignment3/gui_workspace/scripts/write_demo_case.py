r"""把合成演示病例写到磁盘（用于验证 GUI 的「打开病例文件夹」路径）。

用法（在 gui_workspace 目录下）：

.. code-block:: text

    .\.venv\Scripts\python.exe scripts\write_demo_case.py
    .\.venv\Scripts\python.exe scripts\write_demo_case.py --out-dir data\demo001 --shape 72,176,176

写出的文件名遵循接口文档 §4：``{case_id}_0000.nii.gz`` 与 ``{case_id}_seg.nii.gz``。
合成数据不接触任何真实患者影像，只用于联调与演示。
"""

from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJECT_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from oral_segmentation.synthetic import DEMO_CASE_ID, write_synthetic_case  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=os.path.join(PROJECT_ROOT, "data", DEMO_CASE_ID),
        help="写出目录（默认 data/demo001）",
    )
    parser.add_argument("--case-id", default=DEMO_CASE_ID, help="ASCII 病例代号")
    parser.add_argument(
        "--shape",
        default="72,176,176",
        help="体数据形状 Z,Y,X（默认 72,176,176，约 0.3 mm 间距）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    shape = tuple(int(part) for part in str(args.shape).split(","))
    if len(shape) != 3:
        raise SystemExit(f"--shape 需要三个整数（Z,Y,X），当前为 {args.shape!r}")

    result = write_synthetic_case(args.out_dir, case_id=args.case_id, shape=shape)
    for key, label in (("image_path", "影像"), ("seg_path", "标签")):
        path = result[key]
        print(f"{label}: {path}  ({os.path.getsize(path)} 字节)")
    print("提示：本数据为合成演示数据，不得用于任何精度结论。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
