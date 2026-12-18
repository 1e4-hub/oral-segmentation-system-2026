r"""P1 命令行：读取影像并打印基本信息（尺寸 / 间距 / HU 范围 / 元素）。

用法（在 gui_workspace 目录下）：

.. code-block:: text

    .\.venv\Scripts\python.exe scripts\inspect_case.py --case-dir data\demo001
    .\.venv\Scripts\python.exe scripts\inspect_case.py --image data\demo001\demo001_0000.nii.gz
    .\.venv\Scripts\python.exe scripts\inspect_case.py --case-dir data\dicom_case --series-index 0
    .\.venv\Scripts\python.exe scripts\inspect_case.py --case-dir data\demo001 --json

验收对应（P1「影像导入适配」）：能读 NIfTI 目录与单文件；坏文件有明确报错。
退出码：0 = 读取成功；2 = 输入错误（路径不存在 / 坏文件 / 没有可用影像）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJECT_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from oral_segmentation import loader  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--case-dir", help="病例目录（NIfTI 或 DICOM 序列）")
    source.add_argument("--image", help="直接指定影像文件（.nii.gz）")
    parser.add_argument("--seg", help="可选：分割标签文件（.nii.gz）")
    parser.add_argument("--case-id", help="显式 ASCII 病例代号（默认从文件名/目录名推导）")
    parser.add_argument("--series-index", type=int, default=0, help="DICOM 多序列时选第几个（默认 0）")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出（便于脚本消费）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.case_dir:
            if args.seg:
                files = loader.find_case_files(args.case_dir, args.case_id)
                if files["kind"] == "dicom":
                    case = loader.load_dicom_dir(
                        args.case_dir,
                        case_id=args.case_id,
                        series_index=args.series_index,
                        seg_path=args.seg,
                    )
                else:
                    case = loader.load_case(
                        files["image_path"], args.seg, case_id=args.case_id
                    )
            else:
                # 只读基本信息：纯影像（含无标签的 NIfTI / DICOM）也必须可读
                case = loader.load_case_dir(
                    args.case_dir, case_id=args.case_id, series_index=args.series_index
                )
        else:
            case = loader.load_case(args.image, args.seg, case_id=args.case_id)
    except Exception as exc:  # 坏文件必须给出可读报错，而不是静默
        print(f"读取失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    info = loader.case_info(case)
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print("=== P1 基本信息 ===")
        for name, value in loader.format_info_lines(info):
            print(f"{name}: {value}")
        print()
        print("提示：上颌骨与牙槽管仅可视化、精度未承诺；牙齿为合并类，不支持逐颗牙结论。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
