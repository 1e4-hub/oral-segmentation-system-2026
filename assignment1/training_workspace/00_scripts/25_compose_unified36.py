#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Offline coarse + fine -> canonical 36-class NIfTI composition (deterministic).

Inputs are raw nnU-Net predictions on the *same geometry*:
  * coarse: 0 background, 1 merged teeth, 2 maxilla, 3 mandible, 4 left canal, 5 right canal;
  * fine:   0 background, 1..32 individual FDI teeth only.

Rules (no resampling, morphology, smoothing, or learned fusion):
  1. For each fine FDI label, retain only its largest 6-connected component; clear the
     label entirely when even its largest component is below --min-component-voxels.
  2. Map coarse non-tooth labels 2..5 to canonical labels 33..36
     (maxilla, mandible, left canal, right canal).
  3. Overlay cleaned fine labels 1..32; fine teeth win on conflicts with coarse 33..36.
  4. Entirely discard coarse merged-teeth label 1. Its voxels outside the cleaned fine
     teeth become background 0 (never assigned to a nearest or arbitrary tooth).
  5. After overlay, clean isolated fragments of non-tooth labels 33..36 (6-connected,
     delete whole components only; teeth and other labels are untouched):
       - maxilla 33: keep only the largest component if it has at least --maxilla-min-voxels
         voxels (default 10000), otherwise clear label 33 for the case;
       - mandible 34: keep only the largest component;
       - left canal 35: remove components smaller than --canal-left-min-voxels (default 1000);
       - right canal 36: keep only the largest component. This is fragment cleanup only:
         right canal overlap metrics drop and the label remains clinically unreliable.

The output is uint8 canonical36; its NIfTI geometry is copied unchanged from the fine input
(after checking it agrees with the coarse input within tolerance).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

TOOTH_LABELS = tuple(range(1, 33))
COARSE_NON_TOOTH_TO_CANONICAL36 = {2: 33, 3: 34, 4: 35, 5: 36}
COARSE_ALLOWED = frozenset(range(6))
DEFAULT_MAXILLA_MIN_VOXELS = 10000
DEFAULT_CANAL_LEFT_MIN_VOXELS = 1000
NON_TOOTH_RULES = {
    33: ("keep_largest_component_if_at_least_min_voxels", "maxilla_min_voxels"),
    34: ("keep_largest_component", None),
    35: ("remove_components_smaller_than_min_voxels", "canal_left_min_voxels"),
    36: ("keep_largest_component", None),
}


def _positive_int(value, name):
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def clean_non_tooth_components(unified, maxilla_min_voxels=DEFAULT_MAXILLA_MIN_VOXELS, canal_left_min_voxels=DEFAULT_CANAL_LEFT_MIN_VOXELS, connectivity=1):
    """In-place cleanup of canonical labels 33..36; returns per-label stats. Teeth 1..32 are untouched."""
    structure = ndimage.generate_binary_structure(3, connectivity)
    thresholds = {
        "maxilla_min_voxels": _positive_int(maxilla_min_voxels, "maxilla_min_voxels"),
        "canal_left_min_voxels": _positive_int(canal_left_min_voxels, "canal_left_min_voxels"),
    }
    stats = {}
    for label in COARSE_NON_TOOTH_TO_CANONICAL36.values():
        rule, threshold_name = NON_TOOTH_RULES[label]
        entry = {
            "rule": rule,
            "min_voxels": thresholds.get(threshold_name) if threshold_name else None,
            "input_components": 0,
            "kept_components": 0,
            "removed_components": 0,
            "removed_voxels": 0,
            "cleared": False,
        }
        mask = unified == label
        if not mask.any():
            stats[str(label)] = entry
            continue
        labelled, count = ndimage.label(mask, structure=structure)
        sizes = np.bincount(labelled.ravel(), minlength=count + 1)
        sizes[0] = 0
        keep = np.zeros(count + 1, dtype=bool)
        if label == 33:
            largest = int(sizes.argmax())
            if int(sizes[largest]) >= thresholds["maxilla_min_voxels"]:
                keep[largest] = True
        elif label == 35:
            keep[sizes >= thresholds["canal_left_min_voxels"]] = True
        else:
            keep[int(sizes.argmax())] = True
        keep[0] = False
        remove = ~keep
        remove[0] = False
        removed_ids = np.flatnonzero(remove)
        if len(removed_ids):
            unified[remove[labelled]] = 0
        kept = int(count - len(removed_ids))
        entry.update(
            input_components=int(count),
            kept_components=kept,
            removed_components=int(len(removed_ids)),
            removed_voxels=int(sizes[removed_ids].sum()) if len(removed_ids) else 0,
            cleared=bool(kept == 0),
        )
        stats[str(label)] = entry
    return stats


def _load_clean_prediction():
    path = Path(__file__).resolve().parent / "23_postprocess_tooth_predictions.py"
    spec = importlib.util.spec_from_file_location("tooth_postprocess", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.clean_prediction


clean_prediction = _load_clean_prediction()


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
    for key in ("spacing_xyz", "origin_xyz", "direction"):
        if not np.allclose(reference[key], candidate[key], rtol=0.0, atol=atol):
            return False
    return True


def _validate_integer_labels(array, allowed, name, path):
    if array.ndim != 3 or not array.size:
        raise ValueError(f"{name} prediction must be a non-empty 3D volume: {path}")
    if array.dtype.kind not in "ui":
        raise ValueError(f"{name} prediction must have integer dtype, got {array.dtype}: {path}")
    labels = np.unique(array)
    illegal = sorted(set(int(v) for v in labels) - set(allowed))
    if illegal:
        raise ValueError(f"{name} prediction has labels outside {sorted(allowed)}: {illegal} ({path})")


def compose_arrays(coarse, fine, min_component_voxels=500, maxilla_min_voxels=DEFAULT_MAXILLA_MIN_VOXELS, canal_left_min_voxels=DEFAULT_CANAL_LEFT_MIN_VOXELS):
    """Compose validated integer label arrays; pure function, does not mutate inputs."""
    if min_component_voxels < 1:
        raise ValueError("min_component_voxels must be positive")
    maxilla_min_voxels = _positive_int(maxilla_min_voxels, "maxilla_min_voxels")
    canal_left_min_voxels = _positive_int(canal_left_min_voxels, "canal_left_min_voxels")
    coarse = np.asarray(coarse)
    fine = np.asarray(fine)
    _validate_integer_labels(coarse, COARSE_ALLOWED, "coarse", "<array>")
    _validate_integer_labels(fine, range(33), "fine", "<array>")
    if coarse.shape != fine.shape:
        raise ValueError(f"coarse/fine shape mismatch: {coarse.shape} vs {fine.shape}")

    cleaned, cleaning = clean_prediction(fine.astype(np.uint8, copy=False), min_component_voxels, 1)
    cleaned = cleaned.astype(np.uint8, copy=False)
    fine_mask = cleaned != 0

    mapped = np.zeros(coarse.shape, dtype=np.uint8)
    coarse_counts = {}
    for source in range(6):
        count = int(np.count_nonzero(coarse == source))
        coarse_counts[str(source)] = count
    for source, target in COARSE_NON_TOOTH_TO_CANONICAL36.items():
        mapped[coarse == source] = target

    overlap_mapped_non_tooth = mapped != 0
    overlap_by_target = {}
    for target in COARSE_NON_TOOTH_TO_CANONICAL36.values():
        overlap_by_target[str(target)] = int(np.count_nonzero((mapped == target) & fine_mask))
    overlap_total = int(np.count_nonzero(overlap_mapped_non_tooth & fine_mask))

    unified = mapped
    unified[fine_mask] = cleaned[fine_mask]
    non_tooth_cleaning = clean_non_tooth_components(unified, maxilla_min_voxels, canal_left_min_voxels)

    coarse_teeth = coarse == 1
    coarse_teeth_total = int(np.count_nonzero(coarse_teeth))
    coarse_teeth_overlap_fine = int(np.count_nonzero(coarse_teeth & fine_mask))
    coarse_teeth_uncovered = coarse_teeth_total - coarse_teeth_overlap_fine
    raw_fine_fg = int(np.count_nonzero(fine))
    clean_fine_fg = int(np.count_nonzero(fine_mask))
    stats = {
        "fine_cleaning": cleaning,
        "raw_fine_foreground_voxels": raw_fine_fg,
        "cleaned_fine_foreground_voxels": clean_fine_fg,
        "raw_fine_predicted_labels": [int(v) for v in np.unique(fine) if int(v) != 0],
        "cleaned_fine_predicted_labels": [int(v) for v in np.unique(cleaned) if int(v) != 0],
        "coarse_source_voxels": coarse_counts,
        "coarse_merged_teeth_discarded_voxels": coarse_teeth_total,
        "coarse_merged_teeth_covered_by_cleaned_fine_voxels": coarse_teeth_overlap_fine,
        "coarse_merged_teeth_uncovered_mapped_to_background_voxels": coarse_teeth_uncovered,
        "fine_overrides_coarse_non_tooth_voxels": overlap_total,
        "fine_overrides_coarse_non_tooth_by_canonical_label": overlap_by_target,
        "maxilla_min_voxels": maxilla_min_voxels,
        "canal_left_min_voxels": canal_left_min_voxels,
        "non_tooth_cleaning": non_tooth_cleaning,
        "non_tooth_fragment_voxels_removed": int(sum(item["removed_voxels"] for item in non_tooth_cleaning.values())),
        "unified_foreground_voxels": int(np.count_nonzero(unified)),
        "output_present_labels": [int(v) for v in np.unique(unified) if int(v) != 0],
    }
    return unified, stats


def _read_prediction(path):
    """Read via an ASCII staging copy when needed (SimpleITK cannot open Unicode paths)."""
    path = Path(path)
    if str(path).isascii():
        image = sitk.ReadImage(str(path))
        return sitk.GetArrayFromImage(image), geometry_signature(image)
    with tempfile.TemporaryDirectory(prefix="unified36_read_") as tmp:
        staged = Path(tmp) / "prediction.nii.gz"
        shutil.copyfile(path, staged)
        image = sitk.ReadImage(str(staged))
        return sitk.GetArrayFromImage(image), geometry_signature(image)


def _write_nifti(path, array, reference_geometry, compress=True):
    """Copy geometry to a fresh uint8 image and write atomically via an ASCII-safe stage."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(np.ascontiguousarray(array.astype(np.uint8, copy=False)))
    image.SetSpacing(tuple(reference_geometry["spacing_xyz"]))
    image.SetOrigin(tuple(reference_geometry["origin_xyz"]))
    image.SetDirection(tuple(reference_geometry["direction"]))
    tmp_dst = path.with_name(path.name[:-7] + ".partial.nii.gz") if path.name.endswith(".nii.gz") else path.with_name(path.name + ".partial.nii.gz")
    try:
        if str(tmp_dst).isascii():
            sitk.WriteImage(image, str(tmp_dst), bool(compress))
            os.replace(tmp_dst, path)
        else:
            with tempfile.TemporaryDirectory(prefix="unified36_write_") as tmp:
                staged = Path(tmp) / "output.nii.gz"
                sitk.WriteImage(image, str(staged), bool(compress))
                shutil.copyfile(staged, tmp_dst)
            os.replace(tmp_dst, path)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink()


def compose_one(coarse_path, fine_path, output_path, min_component_voxels=500, overwrite=False, maxilla_min_voxels=DEFAULT_MAXILLA_MIN_VOXELS, canal_left_min_voxels=DEFAULT_CANAL_LEFT_MIN_VOXELS):
    coarse_path, fine_path, output_path = Path(coarse_path), Path(fine_path), Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists (use --overwrite): {output_path}")
    coarse, coarse_geometry = _read_prediction(coarse_path)
    fine, fine_geometry = _read_prediction(fine_path)
    if not geometry_matches(coarse_geometry, fine_geometry):
        raise ValueError(f"coarse/fine geometry mismatch for {fine_path.name}: {coarse_geometry} vs {fine_geometry}")
    unified, stats = compose_arrays(coarse, fine, min_component_voxels, maxilla_min_voxels=maxilla_min_voxels, canal_left_min_voxels=canal_left_min_voxels)
    _write_nifti(output_path, unified, fine_geometry)
    report = {
        "case_file": output_path.name,
        "coarse_input": coarse_path.name,
        "fine_input": fine_path.name,
        "min_component_voxels": int(min_component_voxels),
        "connected_components": "6-neighbourhood (connectivity=1)",
        "priority": "cleaned fine teeth 1..32 override coarse 33..36; coarse label 1 discarded",
        "geometry": fine_geometry,
        "geometry_matches_coarse_and_fine": True,
        "output_dtype": "uint8",
        "output_file_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "output_array_sha256": hashlib.sha256(np.ascontiguousarray(unified).tobytes()).hexdigest(),
        **stats,
    }
    return report


def _worker(task):
    return compose_one(*task)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coarse", type=Path, required=True, help="Raw coarse 0..5 .nii.gz file or directory")
    parser.add_argument("--fine", type=Path, required=True, help="Raw fine 0..32 .nii.gz file or directory")
    parser.add_argument("--output", type=Path, required=True, help="Output .nii.gz for file inputs, or directory for directory inputs")
    parser.add_argument("--min-component-voxels", type=int, default=500)
    parser.add_argument("--maxilla-min-voxels", type=int, default=DEFAULT_MAXILLA_MIN_VOXELS)
    parser.add_argument("--canal-left-min-voxels", type=int, default=DEFAULT_CANAL_LEFT_MIN_VOXELS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.min_component_voxels < 1:
        parser.error("--min-component-voxels must be positive")
    if args.maxilla_min_voxels < 1:
        parser.error("--maxilla-min-voxels must be positive")
    if args.canal_left_min_voxels < 1:
        parser.error("--canal-left-min-voxels must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.coarse.exists() or not args.fine.exists():
        parser.error("--coarse and --fine inputs must exist")

    if args.coarse.is_file() and args.fine.is_file():
        out = args.output
        if out.is_dir() or str(args.output).endswith(("/", "\\")):
            out = out / args.fine.name
        report = compose_one(args.coarse, args.fine, out, args.min_component_voxels, args.overwrite, args.maxilla_min_voxels, args.canal_left_min_voxels)
        reports = [report]
    elif args.coarse.is_dir() and args.fine.is_dir():
        coarse_files = {p.name: p for p in args.coarse.glob("*.nii.gz") if p.is_file()}
        fine_files = {p.name: p for p in args.fine.glob("*.nii.gz") if p.is_file()}
        if not coarse_files or not fine_files:
            parser.error("Both prediction directories must contain .nii.gz files")
        missing_fine = sorted(set(coarse_files) - set(fine_files))
        missing_coarse = sorted(set(fine_files) - set(coarse_files))
        if missing_fine or missing_coarse:
            parser.error(
                f"Case sets differ: missing fine={missing_fine[:5]} ({len(missing_fine)}), "
                f"missing coarse={missing_coarse[:5]} ({len(missing_coarse)})"
            )
        names = sorted(coarse_files)
        out_dir = args.output
        out_dir.mkdir(parents=True, exist_ok=True)
        tasks = []
        for name in names:
            target = out_dir / name
            if target.exists() and not args.overwrite:
                raise FileExistsError(f"Output exists (use --overwrite): {target}")
            tasks.append((coarse_files[name], fine_files[name], target, args.min_component_voxels, args.overwrite, args.maxilla_min_voxels, args.canal_left_min_voxels))
        reports = []
        if args.workers == 1:
            for i, task in enumerate(tasks, 1):
                reports.append(_worker(task))
                if not args.quiet and (i % 5 == 0 or i == len(tasks)):
                    print(f"composed {i}/{len(tasks)}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_worker, task) for task in tasks]
                for i, future in enumerate(as_completed(futures), 1):
                    reports.append(future.result())
                    if not args.quiet and (i % 5 == 0 or i == len(tasks)):
                        print(f"composed {i}/{len(tasks)}", flush=True)
            reports.sort(key=lambda r: r["case_file"])
    else:
        parser.error("--coarse and --fine must both be files or both be directories")

    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "oral-unified36-composition-v1",
            "label_semantics": {
                "background": 0,
                "teeth": "1..32 = FDI 11..18, 21..28, 31..38, 41..48 (fine, cleaned)",
                "maxilla": 33, "mandible": 34,
                "canal_left": 35, "canal_right": 36,
            },
            "coarse_to_canonical36": {str(k): v for k, v in COARSE_NON_TOOTH_TO_CANONICAL36.items()},
            "rules": [
                "fine: per FDI retain largest 6-connected component; clear label if largest < min_component_voxels",
                "coarse: remap 2..5 -> 33..36",
                "fine cleaned labels override coarse on overlap",
                "coarse merged-teeth label 1 entirely discarded; uncovered voxels become background",
                "uint8 output; geometry copied from fine after agreement check; no resampling/morphology/smoothing",
            ],
            "case_count": len(reports),
            "cases": reports,
        }
        args.report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(f"Done: {len(reports)} case(s); wrote {args.output}")


if __name__ == "__main__":
    main()
