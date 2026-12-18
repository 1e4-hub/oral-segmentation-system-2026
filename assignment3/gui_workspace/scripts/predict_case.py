# -*- coding: utf-8 -*-
"""无界面调用 P3 现有预测封装：单个 .nii.gz → coarse+fine → 规范 36 类病例。

运行环境配置来自（优先级从高到低）：
  1. 命令行覆盖参数；
  2. ORAL_SEG_NNUNET_PYTHON / ORAL_SEG_NNUNET_RESULTS 等环境变量；
  3. 本机未入库的 logs/inference.local.json（示例见 docs/environment_and_startup.md）。

在 GUI_工作区 目录下例子：
    .venv\\Scripts\\python.exe scripts\\predict_case.py --image D:\\data\\case001_0000.nii.gz
    .venv\\Scripts\\python.exe scripts\\predict_case.py --image ... --out D:\\results\\case001_pred --overwrite

说明：这是对现有 coarse 5 类 + fine 32 牙位两模型的离线组合封装，不是新的端到端模型；
不做 DICOM 读取/自定义重采样/临床精度判定。退出码 0 表示推理与格式校验完成（即使有
NO_TEETH_PREDICTED 等复核提示），1 表示推理/校验失败，2 表示运行环境配置不可用。
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJECT_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from oral_segmentation import pipeline  # noqa: E402
from oral_segmentation.inference import (  # noqa: E402
    InferenceConfig,
    InferenceError,
    InferenceUnavailable,
    Unified36Predictor,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, help="单个已脱敏 .nii.gz，例：case001_0000.nii.gz")
    parser.add_argument("--out", help="病例输出目录；默认在 output/predictions/ 下新建唯一目录")
    parser.add_argument("--case-id", help="ASCII 病例代号；默认从 --image 文件名推导")
    parser.add_argument("--overwrite", action="store_true", help="仅与 --out 连用：允许写入已有目录（覆盖同名产物）")
    parser.add_argument("--nnunet-python", help="外部 nnU-Net 环境的 python.exe")
    parser.add_argument("--nnunet-results", help="外部 nnU-Net 的 results 根目录")
    parser.add_argument("--device", help="cuda（默认）或 cpu")
    parser.add_argument("--low-vram", action="store_true", help="给 nnU-Net 加 --not_on_device，降低显存峰值")
    parser.add_argument("--ext-trainer", help="nnU-Net 外部 trainer 目录；默认使用本 GUI 工作区的 trainers/")
    parser.add_argument("--min-component-voxels", type=int, help="逐牙主连通域保留阈值；默认 500")
    parser.add_argument("--maxilla-min-voxels", type=int, help="上颌骨最大连通块的最小体素数；默认 10000")
    parser.add_argument("--canal-left-min-voxels", type=int, help="左牙槽管保留连通块的最小体素数；默认 1000")
    args = parser.parse_args(argv)
    if args.overwrite and not args.out:
        parser.error("--overwrite 只能和显式 --out 一起使用；默认模式自动使用新目录。")

    try:
        config = InferenceConfig.from_env()
        overrides = {}
        if args.nnunet_python:
            overrides["nnunet_python"] = args.nnunet_python
        if args.nnunet_results:
            overrides["nnunet_results"] = args.nnunet_results
        if args.device:
            overrides["device"] = args.device
        if args.low_vram:
            overrides["low_vram"] = True
        if args.ext_trainer:
            overrides["nnunet_ext_trainer"] = args.ext_trainer
        if args.min_component_voxels is not None:
            overrides["min_component_voxels"] = args.min_component_voxels
        if args.maxilla_min_voxels is not None:
            overrides["maxilla_min_voxels"] = args.maxilla_min_voxels
        if args.canal_left_min_voxels is not None:
            overrides["canal_left_min_voxels"] = args.canal_left_min_voxels
        if overrides:
            config = dataclasses.replace(config, **overrides)
        config.validate_runtime()
    except InferenceUnavailable as exc:
        print(f"预测环境未就绪：{exc}", file=sys.stderr)
        return 2
    except (InferenceError, TypeError, ValueError) as exc:
        print(f"预测配置无效：{exc}", file=sys.stderr)
        return 2

    predictor = Unified36Predictor(config)
    last_percent: list[int | None] = [None]
    last_tick: list[float] = [time.monotonic()]

    def progress(percent: int, message: str) -> None:
        now = time.monotonic()
        if percent != last_percent[0]:
            print(f"[{percent:3d}%] {message}", flush=True)
            last_percent[0] = percent
            last_tick[0] = now
        elif "运行中" in message and now - last_tick[0] >= 10.0:
            # 模型推理可能数分钟；每隔约10秒让终端用户看到仍在运行且可中断
            print(f"[{percent:3d}%] {message}", flush=True)
            last_tick[0] = now

    t0 = time.time()
    try:
        if args.out:
            case = pipeline.predict_case(
                args.image, output_dir=args.out, case_id=args.case_id,
                predictor=predictor, progress=progress, overwrite=args.overwrite,
            )
        else:
            case = pipeline.predict_case(
                args.image, output_root=os.path.join(PROJECT_ROOT, "output", "predictions"),
                case_id=args.case_id, predictor=predictor, progress=progress,
            )
    except InferenceError as exc:
        print(f"预测失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"预测异常：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    prediction = case.meta.get("prediction") or {}
    report_path = case.paths.get("prediction_report")
    print(f"\n预测完成，用时 {time.time() - t0:.1f} s")
    print(f"  病例目录：{case.paths.get('prediction_case_dir')}")
    print(f"  规范 36 类标签：{case.paths.get('prediction_seg')}")
    print(f"  预测报告：{report_path}")
    print(f"  输出标签（0–36）：{case.element_values()}")
    print(f"  dtype={case.seg.dtype} shape={case.seg.shape} spacing={case.spacing}")
    flags = prediction.get("flags") or []
    if flags:
        print("  ⚠ 需人工复核：" + "；".join(prediction.get("flag_messages") or flags))
    for note in prediction.get("notes") or []:
        print("  注：" + note)
    print("  当前结果尚未经人工修正；GUI 可继续查看、画笔修正后另存。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
