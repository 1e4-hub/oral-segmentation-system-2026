r"""P2 命令行：覆盖率判定 → 重采样 0.30 mm → 强度归一化，并写出可交付文件。

用法（在 gui_workspace 目录下）：

.. code-block:: text

    # 用内置配方（与 coarse 模型一致）
    .\.venv\Scripts\python.exe scripts\preprocess_case.py --case-dir data\demo001

    # 直接跟随模型权重包里的 plans.json（推荐：配方随模型走）
    .\.venv\Scripts\python.exe scripts\preprocess_case.py --case-dir data\demo001 ^
        --plans "..\..\..\releases\coarse-v1.0\plans.json"

    # 只看覆盖率判定，不写文件
    .\.venv\Scripts\python.exe scripts\preprocess_case.py --case-dir data\demo001 --dry-run

    # 未分割的纯影像病例或 DICOM 序列（标签可选）：同样可生成 P3 所需的原始强度 NIfTI
    .\.venv\Scripts\python.exe scripts\preprocess_case.py --case-dir data\raw_case --out-dir output\raw_case_preprocessed

退出码：0 = 预处理完成且覆盖率判定"充分"；3 = 完成但判定"不充分"（需重扫）；
       2 = 输入或配置错误。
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

from oral_segmentation import loader, pipeline, preprocess  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-dir",
        required=True,
        help="病例目录：纯影像 NIfTI 或 DICOM 序列均可；有分割标签时一并重采样",
    )
    parser.add_argument("--case-id", help="显式 ASCII 病例代号")
    parser.add_argument(
        "--series-index", type=int, default=0, help="DICOM 多序列时选择第几个（默认 0）"
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="写出目录（默认 <gui_workspace>/output/<case_id>_preprocessed）",
    )
    parser.add_argument("--plans", help="nnU-Net plans.json：从中读取配方（推荐）")
    parser.add_argument("--config", help="JSON 配置（覆盖覆盖率阈值与配方）")
    parser.add_argument("--display", choices=("raw", "normalized"), default="raw",
                        help="返回病例用哪份影像（默认 raw 原始强度）")
    parser.add_argument("--dry-run", action="store_true", help="只判定覆盖率，不写文件")
    parser.add_argument("--no-normalized", action="store_true", help="不写归一化版本")
    parser.add_argument("--no-cropped", action="store_true", help="不写训练口径的裁剪+归一化版本")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出报告")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        case = pipeline.run(
            args.case_dir,
            case_id=args.case_id,
            require_seg=False,
            compute_metrics_now=False,
            series_index=args.series_index,
        )
        config = preprocess.default_config(plans_path=args.plans, config_path=args.config)
        # 默认按病例代号分目录，避免不同病例的产物混在一起
        out_dir = args.out_dir or os.path.join(
            PROJECT_ROOT, "output", f"{case.case_id}_preprocessed"
        )
        new_case, report = preprocess.preprocess_case(
            case,
            config=config,
            write_dir=None if args.dry_run else out_dir,
            write_normalized=not args.no_normalized,
            write_cropped_norm=not args.no_cropped,
            display=args.display,
        )
    except Exception as exc:
        print(f"预处理失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    coverage = report["coverage"]
    if args.json:
        payload = {k: v for k, v in report.items() if k != "case"}
        payload["reproducibility_hash"] = preprocess.reproducibility_hash(new_case)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if coverage["verdict"] == "充分" else 3

    print(f"病例：{new_case.case_id}")
    print(f"配方指纹：{report['recipe_fingerprint']}　顺序：{' → '.join(report['pipeline_order'])}")
    print(
        f"原始：{report['original']['shape_zyx']} @ {report['original']['spacing_mm']} mm → "
        f"重采样后：{report['resampled']['new_shape_zyx']} @ {report['resampled']['target_spacing_mm']} mm"
    )
    norm = report["normalization"]
    print(
        f"归一化：{norm.get('scheme')}　mean={norm.get('mean')}　std={norm.get('std')}　"
        f"（{norm.get('scope')}）"
    )
    print()
    print("=== 覆盖率判定（FU2.1）===")
    for name, value in preprocess.format_coverage_lines(coverage):
        print(f"{name}: {value}")
    print()
    if report.get("written"):
        print("写出文件：")
        for entry in report["written"]:
            print(f"  {entry['path']}（{entry['role']}）")
    else:
        print("（dry-run：没有写出文件）")
    if report.get("warnings"):
        print()
        print("提示：")
        for warning in report["warnings"]:
            print(f"  - {warning}")
    print()
    print(f"可复现指纹：{preprocess.reproducibility_hash(new_case)}")
    print(
        "注意：交给 nnUNetPredictor 的是「原始强度」文件（它会自行裁剪/归一化/重采样），"
        "不要用 *_norm 版本喂它，否则会双重归一化。"
    )
    print("提示：上颌骨与牙槽管仅可视化、精度未承诺；牙齿为合并类，不支持逐颗牙结论。")
    return 0 if coverage["verdict"] == "充分" else 3


if __name__ == "__main__":
    raise SystemExit(main())
