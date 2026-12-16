#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate tooth predictions directly against original ToothFairy2 labels (1..32).

Reports nnU-Net-style macro mean Dice (including false-positive-only cases as Dice 0;
correctly empty cases excluded), plus present-only, absent-detection and micro metrics.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk

_GT_DIR = None


def init_worker(gt_dir):
    global _GT_DIR
    _GT_DIR = Path(gt_dir)


def analyze_case(args):
    pred_path, name = args
    gt = sitk.GetArrayFromImage(sitk.ReadImage(str(_GT_DIR / name)))
    gt = np.where((gt >= 1) & (gt <= 32), gt, 0)
    pred = sitk.GetArrayFromImage(sitk.ReadImage(str(pred_path)))
    if pred.shape != gt.shape:
        raise RuntimeError(f"Shape mismatch for {name}: {pred.shape} vs {gt.shape}")
    out = {}
    for label in range(1, 33):
        pm = pred == label
        gm = gt == label
        out[label] = (int(np.count_nonzero(pm & gm)), int(np.count_nonzero(pm)), int(np.count_nonzero(gm)))
    return name, out


def summarize(results):
    per_label = {}
    for label in range(1, 33):
        std, present, absent_correct = [], [], []
        tp_m = pred_m = ref_m = 0
        for name, metrics in results.items():
            tp, pred, ref = metrics[label]
            tp_m += tp
            pred_m += pred
            ref_m += ref
            if ref == 0:
                absent_correct.append(1.0 if pred == 0 else 0.0)
                if pred != 0:
                    std.append(0.0)
            else:
                dice = 2.0 * tp / (ref + pred)
                std.append(dice)
                present.append(dice)
        per_label[label] = {
            "Dice_mean_with_fp_cases": float(np.mean(std)),
            "Dice_present_only": float(np.mean(present)),
            "absent_GT_correct_empty_rate": float(np.mean(absent_correct)),
            "TP": tp_m,
            "FP": pred_m - tp_m,
            "FN": ref_m - tp_m,
        }
    return {
        "foreground_mean_Dice": float(np.mean([x["Dice_mean_with_fp_cases"] for x in per_label.values()])),
        "present_only_mean_Dice": float(np.mean([x["Dice_present_only"] for x in per_label.values()])),
        "absent_GT_correct_empty_rate": float(np.mean([x["absent_GT_correct_empty_rate"] for x in per_label.values()])),
        "micro_Dice": float(2 * sum(x["TP"] for x in per_label.values()) /
                            (sum(x["TP"] + x["FP"] for x in per_label.values())
                             + sum(x["TP"] + x["FN"] for x in per_label.values()))),
        "per_label": per_label,
    }


def evaluate_folder(pred_dir, gt_dir, names, workers):
    tasks = [(pred_dir / name, name) for name in names]
    results = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(str(gt_dir),)) as pool:
        futures = [pool.submit(analyze_case, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            name, metrics = future.result()
            results[name] = metrics
            if i % 10 == 0 or i == len(tasks):
                print(f"  evaluated {i}/{len(tasks)}", flush=True)
    return summarize(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, action="append", required=True, help="May be repeated")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    names = sorted(p.name for p in args.predictions[0].glob("*.nii.gz"))
    if not names:
        parser.error("No prediction files found")
    for folder in args.predictions:
        missing = [n for n in names if not (folder / n).is_file()]
        if missing:
            parser.error(f"{folder} is missing {len(missing)} predictions, e.g. {missing[0]}")
    report = {}
    for folder in args.predictions:
        print(f"Evaluating {folder.name} ({len(names)} cases)", flush=True)
        report[folder.name] = evaluate_folder(folder, args.gt_labels, names, args.workers)
        print(f"  foreground_mean_Dice={report[folder.name]['foreground_mean_Dice']:.6f}", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved {args.output}")


if __name__ == "__main__":
    main()
