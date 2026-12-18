"""冻结的命令行接口：``OralSegCli.exe <command>`` / ``python -m oral_segmentation.cli``。

稳定子命令（v1.0 接口冻结）：
    version / inspect / preprocess / predict / export

源码脚本 ``scripts/*.py`` 的既有命令行入口保持兼容；发行版同时包含它和 GUI。
所有默认输出都写到可写根目录（源码：``gui_workspace/output``；发行版：
``%LOCALAPPDATA%/OralSeg/output``，可用 ``ORAL_SEG_OUTPUT_DIR`` 覆盖）。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

from . import loader, pipeline, preprocess, resources
from .version import APP_NAME, APP_VERSION, INTERFACE_VERSION, version_info


def _reconfigure_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _default_out_root() -> str:
    return str(resources.default_output_root())


# --------------------------------------------------------------------------
# version
# --------------------------------------------------------------------------


def _cmd_version(args: argparse.Namespace) -> int:
    info = version_info()
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print(f"{APP_NAME} {APP_VERSION}（接口 {INTERFACE_VERSION}）")
        for key in (
            "delivery_id",
            "case_model_schema",
            "prediction_report_schema",
            "preprocess_report_schema",
            "default_preprocess_fingerprint",
            "release_plans_preprocess_fingerprint",
            "frozen",
            "bundle_root",
            "resource_root",
            "writable_root",
        ):
            print(f"{key}: {info[key]}")
    return 0


# --------------------------------------------------------------------------
# inspect
# --------------------------------------------------------------------------


def _cmd_inspect(args: argparse.Namespace) -> int:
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
                    case = loader.load_case(files["image_path"], args.seg, case_id=args.case_id)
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
        print("=== 影像基本信息 ===")
        for name, value in loader.format_info_lines(info):
            print(f"{name}: {value}")
        print()
        print("提示：规范 36 类中 1–32 为逐颗牙，33 上颌骨、34 下颌骨、35/36 左右牙槽管；上颌骨与牙槽管仅作可视化参考。")
    return 0


# --------------------------------------------------------------------------
# preprocess
# --------------------------------------------------------------------------


def _cmd_preprocess(args: argparse.Namespace) -> int:
    try:
        case = pipeline.run(
            args.case_dir,
            case_id=args.case_id,
            require_seg=False,
            compute_metrics_now=False,
            series_index=args.series_index,
        )
        config = preprocess.default_config(plans_path=args.plans, config_path=args.config)
        out_dir = args.out_dir or os.path.join(
            _default_out_root(), f"{case.case_id}_preprocessed"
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
    print("=== 覆盖率判定 ===")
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
    print("提示：预处理只做覆盖率判定、重采样与归一化，不产生分割结果；后续预测请使用写出的原始强度影像。")
    return 0 if coverage["verdict"] == "充分" else 3


# --------------------------------------------------------------------------
# predict
# --------------------------------------------------------------------------


def _cmd_predict(args: argparse.Namespace) -> int:
    from .inference import (
        InferenceConfig,
        InferenceError,
        InferenceUnavailable,
        Unified36Predictor,
    )

    if args.overwrite and not args.out:
        print("参数错误：--overwrite 只能和显式 --out 一起使用；默认模式自动使用新目录。", file=sys.stderr)
        return 2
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
            if not args.json:
                print(f"[{percent:3d}%] {message}", flush=True)
            last_percent[0] = percent
            last_tick[0] = now
        elif not args.json and "运行中" in message and now - last_tick[0] >= 10.0:
            print(f"[{percent:3d}%] {message}", flush=True)
            last_tick[0] = now

    t0 = time.time()
    try:
        if args.out:
            case = pipeline.predict_case(
                args.image,
                output_dir=args.out,
                case_id=args.case_id,
                predictor=predictor,
                progress=progress,
                overwrite=args.overwrite,
            )
        else:
            case = pipeline.predict_case(
                args.image,
                output_root=os.path.join(_default_out_root(), "predictions"),
                case_id=args.case_id,
                predictor=predictor,
                progress=progress,
            )
    except InferenceError as exc:
        print(f"预测失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"预测异常：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    prediction = case.meta.get("prediction") or {}
    report_path = case.paths.get("prediction_report")
    if args.json:
        info = version_info()
        payload = {
            "status": prediction.get("status"),
            "case_id": case.case_id,
            "output_dir": case.paths.get("prediction_case_dir"),
            "seg_path": case.paths.get("prediction_seg"),
            "report_path": report_path,
            "present_labels": case.element_values(),
            "shape_zyx": list(case.shape),
            "spacing_mm": list(case.spacing),
            "flags": prediction.get("flags") or [],
            "elapsed_seconds": prediction.get("elapsed_seconds"),
            "models": prediction.get("models"),
            "app_version": info["app_version"],
            "interface_version": info["interface_version"],
            "frozen": info["frozen"],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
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


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------


def _cmd_export(args: argparse.Namespace) -> int:
    elements = [item.strip() for item in args.elements.split(",")] if args.elements else None
    try:
        case = pipeline.run(args.case_dir, case_id=args.case_id)
        session = pipeline.build_session(case)
        result = session.export(args.out_dir or _default_out_root(), elements=elements)
    except Exception as exc:
        print(f"导出失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    report = result["report"]
    if args.json:
        payload = {
            "case_id": result["case_id"],
            "output_dir": result["output_dir"],
            "verdict": report.get("verdict"),
            "watertight_all": bool(report.get("watertight_all")),
            "files": [
                {"path": entry.get("path"), "bytes": entry.get("bytes")} for entry in result["files"]
            ],
            "unverified": report.get("unverified") or [],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if report.get("watertight_all") else 3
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


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="OralSegCli",
        description="口腔影像识别分割系统 v1.0 命令行（version/inspect/preprocess/predict/export）",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("version", help="打印版本与冻结接口标识")
    p.add_argument("--json", action="store_true", help="JSON 输出")
    p.set_defaults(func=_cmd_version)

    p = sub.add_parser("inspect", help="读取影像并打印基本信息")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--case-dir", help="病例目录（NIfTI 或 DICOM 序列）")
    source.add_argument("--image", help="直接指定 NIfTI 影像文件（.nii.gz/.nii）")
    p.add_argument("--seg", help="可选：规范 36 类分割标签（.nii.gz）")
    p.add_argument("--case-id", help="显式 ASCII 病例代号")
    p.add_argument("--series-index", type=int, default=0, help="DICOM 多序列索引（默认 0）")
    p.add_argument("--json", action="store_true", help="JSON 输出")
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("preprocess", help="覆盖率判定 + 重采样 + 归一化并落盘")
    p.add_argument("--case-dir", required=True, help="病例目录（纯影像 NIfTI 或 DICOM 序列）")
    p.add_argument("--case-id", help="显式 ASCII 病例代号")
    p.add_argument("--series-index", type=int, default=0, help="DICOM 多序列索引（默认 0）")
    p.add_argument("--out-dir", default=None, help="输出目录（默认 <output>/<case_id>_preprocessed）")
    p.add_argument("--plans", help="nnU-Net plans.json：从中读取配方")
    p.add_argument("--config", help="JSON 配置（覆盖阈值与配方）")
    p.add_argument("--display", choices=("raw", "normalized"), default="raw")
    p.add_argument("--dry-run", action="store_true", help="只判定覆盖率，不写文件")
    p.add_argument("--no-normalized", action="store_true", help="不写 _norm.nii.gz")
    p.add_argument("--no-cropped", action="store_true", help="不写 _cropped_norm.nii.gz")
    p.add_argument("--json", action="store_true", help="JSON 输出")
    p.set_defaults(func=_cmd_preprocess)

    p = sub.add_parser("predict", help="两阶段模型推理 → 规范 36 类（冻结发行版使用随包运行时/权重）")
    p.add_argument("--image", required=True, help="已脱敏的单个 .nii.gz（推荐使用预处理写出的原始强度文件）")
    p.add_argument("--out", help="病例输出目录；默认在 <output>/predictions 下新建唯一目录")
    p.add_argument("--case-id", help="ASCII 病例代号；默认从文件名推导")
    p.add_argument("--overwrite", action="store_true", help="仅与 --out 连用：允许覆盖已有输出")
    p.add_argument("--nnunet-python", help="覆盖推理 Python（默认随包 runtime/python/python.exe）")
    p.add_argument("--nnunet-results", help="覆盖 nnU-Net results 根")
    p.add_argument("--device", help="cuda（默认）或 cpu")
    p.add_argument("--low-vram", action="store_true")
    p.add_argument("--ext-trainer", help="自定义 trainer 目录（默认随包 trainers）")
    p.add_argument("--min-component-voxels", type=int, default=None, help="逐牙主连通域最小体素数（默认 500）")
    p.add_argument("--maxilla-min-voxels", type=int, default=None, help="上颌骨最大连通块的最小体素数（默认 10000；更小则清空该例上颌骨）")
    p.add_argument("--canal-left-min-voxels", type=int, default=None, help="左牙槽管保留连通块的最小体素数（默认 1000）")
    p.add_argument("--json", action="store_true", help="JSON 输出（关闭进度文本，保证 stdout 为纯 JSON）")
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser("export", help="规范 36 类病例 → 逐元素 STL + metrics/check 报告")
    p.add_argument("--case-dir", required=True, help="含 {case_id}_seg.nii.gz 的规范 36 类病例目录")
    p.add_argument("--case-id", help="显式 ASCII 病例代号")
    p.add_argument("--out-dir", default=None, help="导出根目录（默认 <output>）")
    p.add_argument(
        "--elements", default=None,
        help="只导出指定元素（逗号分隔，如 tooth_11,mandible）",
    )
    p.add_argument("--json", action="store_true", help="JSON 输出")
    p.set_defaults(func=_cmd_export)
    return parser


def main(argv: list[str] | None = None) -> int:
    _reconfigure_streams()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
