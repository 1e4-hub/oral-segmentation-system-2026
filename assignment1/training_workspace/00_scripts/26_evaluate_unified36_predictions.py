#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate canonical36 unified predictions against original ToothFairy2 labels (0..36).

Reports teeth (1..32) separately from coarse-derived non-teeth (33..36), because a naive
average over 36 labels is dominated by the 32 teeth and hides weak bone/canal structures.

Definitions
-----------
* Dice_mean_standard: per-label mean over cases where the label is present in GT, plus
  GT-absent / prediction-present cases scored as Dice 0; GT-absent / prediction-empty
  cases are excluded (same convention as nnU-Net foreground Dice). This is the headline
  "with false-positive-only cases" tooth score.
* Dice_present_only: per-label mean only over cases where the reference label exists.
* absent_GT_correct_empty_rate: fraction of GT-absent cases with no predicted voxels;
  its complement is the case-level false-positive rate on absent labels.
* micro_Dice: 2*sum(TP)/(sum(pred)+sum(ref)) over all cases and labels in the group.
No morphology, no resampling, no nearest-label voting is done by the evaluator.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

STRUCTURE_NAMES = {33: "maxilla", 34: "mandible", 35: "canal_left", 36: "canal_right"}


def fdi_code(label):
    return 10 * ((label - 1) // 8 + 1) + ((label - 1) % 8) + 1


def structure_name(label):
    return f"tooth_{fdi_code(label):02d}" if 1 <= label <= 32 else STRUCTURE_NAMES[label]


def geometry_signature(image):
    return {
        "size_xyz": [int(v) for v in image.GetSize()],
        "spacing_xyz": [float(v) for v in image.GetSpacing()],
        "origin_xyz": [float(v) for v in image.GetOrigin()],
        "direction": [float(v) for v in image.GetDirection()],
    }


def geometry_matches(reference, candidate, atol=1e-5):
    if list(reference["size_xyz"]) != list(candidate["size_xyz"]):
        return False
    return all(
        np.allclose(reference[key], candidate[key], rtol=0.0, atol=atol)
        for key in ("spacing_xyz", "origin_xyz", "direction")
    )


def _mean(values):
    return float(np.mean(values)) if values else None


def _read(path):
    image = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(image), geometry_signature(image)


def analyze_case(pred_path, gt_path, name):
    pred_image = sitk.ReadImage(str(pred_path))
    gt_image = sitk.ReadImage(str(gt_path))
    pred_geometry = geometry_signature(pred_image)
    gt_geometry = geometry_signature(gt_image)
    pred = sitk.GetArrayFromImage(pred_image)
    gt = sitk.GetArrayFromImage(gt_image)
    checks = {
        "shape_mismatch": list(pred.shape) != list(gt.shape),
        "pred_non_integer": pred.dtype.kind not in "ui",
        "gt_non_integer": gt.dtype.kind not in "ui",
        "geometry_mismatch": not geometry_matches(gt_geometry, pred_geometry),
    }
    if not checks["shape_mismatch"]:
        pred_values = [int(v) for v in np.unique(pred)]
        gt_values = [int(v) for v in np.unique(gt)]
        checks["pred_out_of_range_values"] = [v for v in pred_values if v < 0 or v > 36]
        checks["gt_out_of_range_values"] = [v for v in gt_values if v < 0 or v > 36]
    else:
        checks["pred_out_of_range_values"] = []
        checks["gt_out_of_range_values"] = []
    if checks["shape_mismatch"]:
        return {"name": name, "checks": checks, "counts": None, "geometry_ok": False}
    counts = {}
    for label in range(1, 37):
        pm = pred == label
        gm = gt == label
        tp = int(np.count_nonzero(pm & gm))
        pred_mass = int(np.count_nonzero(pm))
        ref_mass = int(np.count_nonzero(gm))
        counts[label] = [tp, pred_mass, ref_mass]
    return {
        "name": name,
        "checks": checks,
        "counts": counts,
        "geometry_ok": not checks["geometry_mismatch"],
        "pred_shape_yxz": [int(v) for v in pred.shape],
    }


def _label_record(label, case_results):
    standard = []
    present_dice = []
    absent_correct = []
    absent_fp_cases = []
    present_cases = []
    tp_sum = pred_sum = ref_sum = 0
    for name in sorted(case_results):
        item = case_results[name]
        if item["counts"] is None:
            continue
        tp, pred_mass, ref_mass = item["counts"][label]
        tp_sum += tp
        pred_sum += pred_mass
        ref_sum += ref_mass
        if ref_mass == 0:
            if pred_mass == 0:
                absent_correct.append(1.0)
            else:
                standard.append(0.0)
                absent_correct.append(0.0)
                absent_fp_cases.append(name)
        else:
            dice = 2.0 * tp / (pred_mass + ref_mass)
            standard.append(dice)
            present_dice.append(dice)
            present_cases.append((name, dice))
    worst = sorted(present_cases, key=lambda pair: (pair[1], pair[0]))[:5]
    denom = pred_sum + ref_sum
    return {
        "label": label,
        "name": structure_name(label),
        "GT_present_cases": len(present_cases),
        "GT_absent_cases": len(absent_correct),
        "Dice_mean_standard": _mean(standard),
        "Dice_present_only": _mean(present_dice),
        "Dice_present_median": float(np.median(present_dice)) if present_dice else None,
        "Dice_present_min": float(min(d for _, d in present_cases)) if present_cases else None,
        "Dice_present_worst_cases": [{"case": n, "dice": float(d)} for n, d in worst],
        "absent_GT_correct_empty_cases": int(sum(absent_correct)),
        "absent_GT_false_positive_cases": len(absent_fp_cases),
        "absent_GT_correct_empty_rate": _mean(absent_correct),
        "absent_GT_false_positive_case_names": absent_fp_cases,
        "TP": tp_sum, "FP": pred_sum - tp_sum, "FN": ref_sum - tp_sum,
        "predicted_voxels": pred_sum, "reference_voxels": ref_sum,
        "micro_Dice": float(2.0 * tp_sum / denom) if denom else None,
    }


def _teeth_summary(per_label):
    labels = [per_label[label] for label in range(1, 33)]
    std = [r["Dice_mean_standard"] for r in labels if r["Dice_mean_standard"] is not None]
    present = [r["Dice_present_only"] for r in labels if r["Dice_present_only"] is not None]
    absent_rates = [r["absent_GT_correct_empty_rate"] for r in labels if r["absent_GT_correct_empty_rate"] is not None]
    absent_pairs = sum(r["GT_absent_cases"] for r in labels)
    absent_fp_pairs = sum(r["absent_GT_false_positive_cases"] for r in labels)
    tp = sum(r["TP"] for r in labels)
    pred_mass = sum(r["predicted_voxels"] for r in labels)
    ref_mass = sum(r["reference_voxels"] for r in labels)
    return {
        "label_count": 32,
        "Dice_mean_standard_with_fp_cases": _mean(std),
        "Dice_mean_present_only_unweighted_labels": _mean(present),
        "Dice_present_only_by_label": {
            r["name"]: r["Dice_present_only"] for r in labels if r["Dice_present_only"] is not None
        },
        "absent_GT_correct_empty_rate_unweighted_labels": _mean(absent_rates),
        "absent_GT_case_label_pairs_total": absent_pairs,
        "absent_GT_false_positive_case_label_pairs": absent_fp_pairs,
        "absent_GT_case_label_false_positive_rate_pooled": float(absent_fp_pairs / absent_pairs) if absent_pairs else None,
        "absent_GT_correct_empty_rate_pooled": float(1.0 - absent_fp_pairs / absent_pairs) if absent_pairs else None,
        "micro_Dice": float(2.0 * tp / (pred_mass + ref_mass)) if (pred_mass + ref_mass) else None,
        "TP": tp, "FP": pred_mass - tp, "FN": ref_mass - tp,
        "labels_standard_dice_below_0.5": [
            {"label": r["label"], "name": r["name"], "Dice_mean_standard": r["Dice_mean_standard"]}
            for r in labels if r["Dice_mean_standard"] is not None and r["Dice_mean_standard"] < 0.5
        ],
    }


def _non_tooth_summary(per_label):
    labels = [per_label[label] for label in range(33, 37)]
    std = [r["Dice_mean_standard"] for r in labels if r["Dice_mean_standard"] is not None]
    present = [r["Dice_present_only"] for r in labels if r["Dice_present_only"] is not None]
    structures = {}
    for r in labels:
        structures[r["name"]] = {
            "label": r["label"],
            "Dice_mean_standard": r["Dice_mean_standard"],
            "Dice_present_only": r["Dice_present_only"],
            "Dice_present_median": r["Dice_present_median"],
            "Dice_present_min": r["Dice_present_min"],
            "GT_present_cases": r["GT_present_cases"],
            "GT_absent_cases": r["GT_absent_cases"],
            "absent_GT_correct_empty_rate": r["absent_GT_correct_empty_rate"],
            "absent_GT_false_positive_cases": r["absent_GT_false_positive_cases"],
            "Dice_present_worst_cases": r["Dice_present_worst_cases"],
            "TP": r["TP"], "FP": r["FP"], "FN": r["FN"],
            "micro_Dice": r["micro_Dice"],
        }
    return {
        "label_count": 4,
        "labels": [33, 34, 35, 36],
        "Dice_mean_standard": _mean(std),
        "Dice_mean_present_only": _mean(present),
        "structures": structures,
        "note": "Coarse-derived labels 33..36; actual unified outputs are scored after the fine-tooth overlay.",
    }


def _failure_counts(per_label, threshold):
    return {
        structure_name(label): {
            "label": label,
            "GT_present_cases": per_label[label]["GT_present_cases"],
            "dice_below_threshold_case_count": sum(
                1 for _, dice in per_label[label]["Dice_present_all_cases"] if dice < threshold
            ),
            "threshold": threshold,
            "worst_cases": per_label[label]["Dice_present_worst_cases"],
        }
        for label in (33, 34, 35, 36)
    }


def summarize(case_results, threshold=0.5):
    # Retain all present-case dice briefly for exact failure counts (not serialized raw).
    per_label = {}
    for label in range(1, 37):
        record = _label_record(label, case_results)
        per_label[label] = record
    present_all = {label: [] for label in range(1, 37)}
    for name in sorted(case_results):
        item = case_results[name]
        if item["counts"] is None:
            continue
        for label in range(1, 37):
            tp, pred_mass, ref_mass = item["counts"][label]
            if ref_mass > 0:
                present_all[label].append((name, 2.0 * tp / (pred_mass + ref_mass)))
    for label in range(1, 37):
        per_label[label]["Dice_present_all_cases"] = present_all[label]
    teeth = _teeth_summary(per_label)
    non_tooth = _non_tooth_summary(per_label)
    non_tooth["failure_cases_by_structure"] = _failure_counts(per_label, threshold)
    per_case = []
    for name in sorted(case_results):
        item = case_results[name]
        if item["counts"] is None:
            per_case.append({"case": name, "shape_mismatch": True})
            continue
        counts = item["counts"]
        tooth_std, tooth_present = [], []
        tp_t = pred_t = ref_t = 0
        for label in range(1, 33):
            tp, p, r = counts[label]
            tp_t += tp; pred_t += p; ref_t += r
            if r > 0:
                d = 2.0 * tp / (p + r)
                tooth_std.append(d); tooth_present.append(d)
            elif p > 0:
                tooth_std.append(0.0)
        row = {
            "case": name,
            "GT_tooth_labels_present": sum(1 for label in range(1, 33) if counts[label][2] > 0),
            "predicted_tooth_labels": sum(1 for label in range(1, 33) if counts[label][1] > 0),
            "teeth_standard_mean": _mean(tooth_std),
            "teeth_present_mean": _mean(tooth_present),
            "teeth_micro_Dice": 2.0 * tp_t / (pred_t + ref_t) if (pred_t + ref_t) else None,
        }
        for label in range(33, 37):
            tp, p, r = counts[label]
            row[structure_name(label) + "_Dice"] = 2.0 * tp / (p + r) if r > 0 and (p + r) > 0 else None
        row["checks_ok"] = not any([
            item["checks"]["shape_mismatch"], item["checks"]["pred_non_integer"],
            item["checks"]["pred_out_of_range_values"], item["checks"]["gt_out_of_range_values"],
            item["checks"]["geometry_mismatch"],
        ])
        per_case.append(row)
    standard_all = [r["Dice_mean_standard"] for r in per_label.values() if r["Dice_mean_standard"] is not None]
    for label in range(1, 37):
        per_label[label].pop("Dice_present_all_cases", None)
    gt_tooth_counts = [r.get("GT_tooth_labels_present", 0) for r in per_case]
    teeth["GT_tooth_label_presence_profile"] = {
        "cases_with_zero_GT_teeth": sum(1 for v in gt_tooth_counts if v == 0),
        "cases_with_partial_GT_teeth_fewer_than_32": sum(1 for v in gt_tooth_counts if 0 < v < 32),
        "cases_with_all_32_GT_teeth_present": sum(1 for v in gt_tooth_counts if v == 32),
        "GT_present_tooth_labels_min_per_case": min(gt_tooth_counts),
        "GT_present_tooth_labels_max_per_case": max(gt_tooth_counts),
        "note": "Per-case mean over all 32 labels is None when GT has no teeth; such a case is still penalized in label-wise standard Dice when any tooth is predicted on a GT-absent label.",
    }
    return {
        "schema": "oral-unified36-evaluation-v1",
        "case_count": len(case_results),
        "teeth_1_32": teeth,
        "non_tooth_33_36": non_tooth,
        "naive_canonical36_macro_Dice": _mean(standard_all),
        "interpretation_warning": (
            "36类简单平均被32颗牙主导，会掩盖上颌骨/牙槽管弱项；不得作为全结构或临床精度结论。"
            "牙位标准宏平均包含GT缺牙但预测有牙的假阳病例（Dice记0），反映实际统一输出的残余误报。"
        ),
        "per_label": {str(label): per_label[label] for label in range(1, 37)},
        "per_case": per_case,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True, help="Directory of unified36 .nii.gz predictions")
    parser.add_argument("--gt-labels", type=Path, required=True, help="Directory of original 0..36 GT .nii.gz")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--per-case-csv", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--failure-threshold", type=float, default=0.5)
    args = parser.parse_args()

    pred_files = {p.name: p for p in args.predictions.glob("*.nii.gz") if p.is_file()}
    if not pred_files:
        parser.error("No .nii.gz predictions found")
    gt_files = {p.name: p for p in args.gt_labels.glob("*.nii.gz") if p.is_file()}
    missing_gt = sorted(set(pred_files) - set(gt_files))
    if missing_gt:
        parser.error(f"Missing GT for {len(missing_gt)} predictions, e.g. {missing_gt[:3]}")
    names = sorted(pred_files)
    results = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(analyze_case, pred_files[name], gt_files[name], name) for name in names]
        for i, future in enumerate(as_completed(futures), 1):
            item = future.result()
            results[item["name"]] = item
            if i % 10 == 0 or i == len(names):
                print(f"evaluated {i}/{len(names)}", flush=True)

    checks = {}
    for flag in ("shape_mismatch", "pred_non_integer", "gt_non_integer", "geometry_mismatch"):
        bad = sorted(n for n, item in results.items() if item["checks"][flag])
        checks[flag + "_cases"] = bad
    for flag in ("pred_out_of_range_values", "gt_out_of_range_values"):
        bad = {}
        for n, item in results.items():
            if item["checks"][flag]:
                bad[n] = item["checks"][flag]
        checks[flag + "_cases"] = bad
    checks["all_cases_valid"] = not any(bool(v) for v in checks.values())
    report = summarize(results, args.failure_threshold)
    report["failure_threshold"] = args.failure_threshold
    report["checks"] = checks
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.per_case_csv:
        args.per_case_csv.parent.mkdir(parents=True, exist_ok=True)
        fields = ["case", "GT_tooth_labels_present", "predicted_tooth_labels", "teeth_standard_mean", "teeth_present_mean", "teeth_micro_Dice"]
        fields += [structure_name(l) + "_Dice" for l in range(33, 37)] + ["checks_ok"]
        with args.per_case_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(report["per_case"])

    t = report["teeth_1_32"]
    n = report["non_tooth_33_36"]
    print(f"cases={report['case_count']} all_checks_valid={checks['all_cases_valid']}")
    print(f"teeth standard_macro={t['Dice_mean_standard_with_fp_cases']:.6f} "
          f"present_only={t['Dice_mean_present_only_unweighted_labels']:.6f} "
          f"absent_correct={t['absent_GT_correct_empty_rate_unweighted_labels']:.6f} "
          f"micro={t['micro_Dice']:.6f}")
    for name in ("maxilla", "mandible", "canal_left", "canal_right"):
        s = n["structures"][name]
        print(f"{name}: Dice={s['Dice_mean_standard']:.6f} present={s['GT_present_cases']} "
              f"min={s['Dice_present_min']:.6f}")
    print(f"naive36_macro={report['naive_canonical36_macro_Dice']:.6f} (not a headline metric)")
    return 0 if checks["all_cases_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
