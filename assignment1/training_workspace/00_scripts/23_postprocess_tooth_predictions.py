#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Enforce one connected anatomical object per predicted FDI tooth label.

For each predicted FDI label, only the largest 6-connected component is retained; a
label whose largest component is below --min-component-voxels is cleared entirely.
Small detached islands and larger duplicate/mislabeled lobes are reset to background.
No probability threshold, resampling, or morphology is applied, and NIfTI geometry is
copied unchanged. At 0.3 mm isotropic spacing, the default 500 voxels = 13.5 mm^3.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import shutil
import tempfile

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

TOOTH_LABELS = range(1, 33)


def clean_prediction(pred, min_component_voxels=500, connectivity=1):
    structure = ndimage.generate_binary_structure(3, connectivity)
    cleaned = pred.copy()
    stats = {"components_removed": 0, "voxels_removed": 0, "labels_cleared": 0}
    for label in TOOTH_LABELS:
        mask = pred == label
        if not mask.any():
            continue
        # Label only the tooth's bounding box: outside is background, so connectivity is unchanged.
        zs = np.flatnonzero(mask.any(axis=(1, 2)))
        ys = np.flatnonzero(mask.any(axis=(0, 2)))
        xs = np.flatnonzero(mask.any(axis=(0, 1)))
        z0, z1 = int(zs[0]), int(zs[-1]) + 1
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        x0, x1 = int(xs[0]), int(xs[-1]) + 1
        labelled, count = ndimage.label(mask[z0:z1, y0:y1, x0:x1], structure=structure)
        sizes = np.bincount(labelled.ravel(), minlength=count + 1)
        sizes[0] = 0
        largest = int(sizes.argmax())
        keep = np.zeros(count + 1, dtype=bool)
        if sizes[largest] >= min_component_voxels:
            keep[largest] = True
        else:
            stats["labels_cleared"] += 1
        remove = ~keep
        remove[0] = False
        removed_ids = np.flatnonzero(remove)
        if not len(removed_ids):
            continue
        cleaned[z0:z1, y0:y1, x0:x1][remove[labelled]] = 0
        stats["components_removed"] += int(len(removed_ids))
        stats["voxels_removed"] += int(sizes[removed_ids].sum())
    return cleaned, stats


def _has_non_ascii(path):
    return not str(path).isascii()


def _process_ascii_paths(src, dst, min_component_voxels, connectivity):
    image = sitk.ReadImage(str(src))
    pred = sitk.GetArrayFromImage(image)
    if pred.size and pred.min() < 0:
        raise ValueError(f"Negative labels found in {src}")
    labels = np.unique(pred)
    if np.any(~np.isin(labels, np.arange(0, 33))):
        raise ValueError(f"Labels outside 0..32 found in {src}: {labels}")
    cleaned, stats = clean_prediction(pred, min_component_voxels, connectivity)
    output = sitk.GetImageFromArray(cleaned)
    output.CopyInformation(image)
    sitk.WriteImage(output, str(dst), True)
    return stats


def process_file(args):
    src, dst, min_component_voxels, connectivity = args
    if not (_has_non_ascii(src) or _has_non_ascii(dst)):
        return src.stem, _process_ascii_paths(src, dst, min_component_voxels, connectivity)
    # SimpleITK cannot open non-ASCII Windows paths; stage bytes through an ASCII temp dir.
    with tempfile.TemporaryDirectory(prefix="tooth_postprocess_") as tmp:
        staged_src = Path(tmp) / "input.nii.gz"
        staged_dst = Path(tmp) / "output.nii.gz"
        shutil.copyfile(src, staged_src)
        stats = _process_ascii_paths(staged_src, staged_dst, min_component_voxels, connectivity)
        shutil.copyfile(staged_dst, dst)
    return src.stem, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Prediction .nii.gz or folder of predictions")
    parser.add_argument("output", type=Path, help="Output .nii.gz (file input) or folder (folder input)")
    parser.add_argument("--min-component-voxels", type=int, default=500)
    parser.add_argument("--connectivity", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.min_component_voxels < 1:
        parser.error("--min-component-voxels must be positive")

    if args.input.is_file():
        if args.output.exists() and args.output.is_dir():
            parser.error("Output must be a file path for a single input file")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        name, stats = process_file((args.input, args.output, args.min_component_voxels, args.connectivity))
        print(f"{name}: removed {stats['components_removed']} components / {stats['voxels_removed']} voxels")
        return

    files = sorted(args.input.glob("*.nii.gz"))
    if not files:
        parser.error(f"No .nii.gz predictions in {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = [
        (src, args.output / src.name, args.min_component_voxels, args.connectivity)
        for src in files
    ]
    totals = {"components_removed": 0, "voxels_removed": 0, "labels_cleared": 0}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(process_file, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            name, stats = future.result()
            for key in totals:
                totals[key] += stats[key]
            if i % 10 == 0 or i == len(files):
                print(f"finished {i}/{len(files)}", flush=True)
    print(
        f"Done: {len(files)} predictions -> {args.output}; removed {totals['components_removed']} "
        f"components / {totals['voxels_removed']} voxels; {totals['labels_cleared']} label-case masks cleared"
    )


if __name__ == "__main__":
    main()
