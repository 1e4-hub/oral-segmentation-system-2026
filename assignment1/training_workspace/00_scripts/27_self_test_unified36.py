# -*- coding: utf-8 -*-
"""Synthetic regression checks for scripts 25 (compose) and 26 (evaluate).

Run from any directory with an environment providing numpy + SimpleITK:
    python 27_self_test_unified36.py
Uses tiny hand-built arrays only; no patient data and no GPU/model needed.
"""
import hashlib
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

scripts = Path(__file__).resolve().parent
def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, str(scripts / filename))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
c = load("compose25", "25_compose_unified36.py")
e = load("eval26", "26_evaluate_unified36_predictions.py")

shape = (10, 12, 14)
coarse = np.zeros(shape, dtype=np.uint8)
coarse[0, 0, 0] = 1
coarse[1, 1, 1:4] = 1
coarse[2, 2, 2:5] = 2
coarse[3, 3, 3:6] = 3
coarse[4, 4, 4:7] = 4
coarse[5, 5, 5:8] = 5
fine = np.zeros(shape, dtype=np.uint8)
fine[2, 2, 2:5] = 1
fine[6:8, 6:8, 6:8] = 2
fine[0, 0, 5] = 2
fine[9, 9, 9] = 2
fine[0, 9, 0:2] = 3
fine[3, 3, 3:7] = 4
fine[1, 1, 1:3] = 4
u, s = c.compose_arrays(coarse, fine, min_component_voxels=3)
assert u.dtype == np.uint8 and u.shape == shape
assert set(int(v) for v in np.unique(u)) == {0, 1, 2, 4, 35, 36}, np.unique(u)
assert np.array_equal(u == 1, fine == 1)
expected_tooth2 = fine == 2
expected_tooth2[0, 0, 5] = False
expected_tooth2[9, 9, 9] = False
assert np.array_equal(u == 2, expected_tooth2)
assert not expected_tooth2[0, 0, 5] and not expected_tooth2[9, 9, 9]
assert np.array_equal(u == 3, np.zeros(shape, bool))  # tiny only label cleared
expected_tooth4 = np.zeros(shape, dtype=bool)
expected_tooth4[3, 3, 3:7] = True  # only largest component survives; detached [1,1,1:3] is removed
assert np.array_equal(u == 4, expected_tooth4)
assert u[0, 0, 5] == 0 and u[9, 9, 9] == 0  # detached tooth2 islands removed
assert u[1, 1, 1:3].tolist() == [0, 0]       # detached tooth4 island cleared
assert u[0, 0, 0] == 0                       # coarse label1 uncovered -> background, never reassigned
assert u[2, 2, 2:5].tolist() == [1, 1, 1]  # fine overrides coarse maxilla everywhere it existed
assert u[3, 3, 3:7].tolist() == [4, 4, 4, 4]  # overlaps mandible + extends onto background
assert np.count_nonzero(u == 34) == 0   # all 3 coarse mandible voxels were overridden by tooth4
assert np.count_nonzero(u == 33) == 0   # all 3 coarse maxilla voxels were overridden by tooth1
assert u[4, 4, 4:7].tolist() == [35, 35, 35]
assert u[5, 5, 5:8].tolist() == [36, 36, 36]
assert s["coarse_merged_teeth_discarded_voxels"] == 4
assert s["coarse_merged_teeth_uncovered_mapped_to_background_voxels"] == 4
assert s["coarse_merged_teeth_covered_by_cleaned_fine_voxels"] == 0
assert s["fine_overrides_coarse_non_tooth_voxels"] == 6
assert s["fine_overrides_coarse_non_tooth_by_canonical_label"] == {"33": 3, "34": 3, "35": 0, "36": 0}
assert s["fine_cleaning"] == {"components_removed": 4, "voxels_removed": 6, "labels_cleared": 1}, s["fine_cleaning"]

for bad_coarse, bad_fine in [(np.array([[[6]]], dtype=np.uint8), np.zeros((1,1,1),np.uint8)), (np.zeros((1,1,1),np.uint8), np.array([[[33]]], dtype=np.uint8))]:
    try:
        c.compose_arrays(bad_coarse, bad_fine); raise AssertionError("invalid labels accepted")
    except ValueError:
        pass
for bad_dtype in (np.float32, np.bool_):
    try:
        c.compose_arrays(np.zeros((1,1,1),bad_dtype), np.zeros((1,1,1),np.uint8)); raise AssertionError("float/bool accepted")
    except ValueError:
        pass
try:
    c.compose_arrays(np.zeros((2,2,2),np.uint8), np.zeros((2,2,3),np.uint8)); raise AssertionError("shape mismatch accepted")
except ValueError:
    pass

with tempfile.TemporaryDirectory(prefix="unified36_selftest_") as tmp_root:
    td = Path(tmp_root)
    affine_geom = ((0.3, 0.4, 0.5), (12.5, -3.25, 7.0), (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    def write(path, arr, shift=0.0):
        im = sitk.GetImageFromArray(arr.astype(np.uint8)); sp, orig, direction = affine_geom
        im.SetSpacing(sp); im.SetOrigin((orig[0]+shift, orig[1], orig[2])); im.SetDirection(direction)
        sitk.WriteImage(im, str(path), True)
    write(td/"c.nii.gz", coarse)
    write(td/"f.nii.gz", fine)
    r1 = c.compose_one(td/"c.nii.gz", td/"f.nii.gz", td/"o1.nii.gz", min_component_voxels=3)
    r2 = c.compose_one(td/"c.nii.gz", td/"f.nii.gz", td/"o2.nii.gz", min_component_voxels=3)
    assert r1["output_file_sha256"] == r2["output_file_sha256"]
    assert r1["output_array_sha256"] == r2["output_array_sha256"]
    im = sitk.ReadImage(str(td/"o1.nii.gz")); geom = c.geometry_signature(im)
    assert c.geometry_matches(r1["geometry"], geom)
    got = sitk.GetArrayFromImage(im)
    assert np.array_equal(got, u) and im.GetPixelID() == sitk.sitkUInt8
    assert r1["output_array_sha256"] == __import__("hashlib").sha256(np.ascontiguousarray(u).tobytes()).hexdigest()
    write(td/"c_bad.nii.gz", coarse, shift=0.1)
    try:
        c.compose_one(td/"c_bad.nii.gz", td/"f.nii.gz", td/"badout.nii.gz", min_component_voxels=3); raise AssertionError("geometry mismatch accepted")
    except ValueError:
        pass
    try:
        c.compose_one(td/"c.nii.gz", td/"f.nii.gz", td/"o1.nii.gz", min_component_voxels=3); raise AssertionError("existing output overwritten silently")
    except FileExistsError:
        pass

    # Evaluator on hand-checkable arrays.
    pr = np.zeros(shape,dtype=np.uint8); gt=np.zeros(shape,dtype=np.uint8)
    pr[0,0,0:3]=1; gt[0,0,0:2]=1           # label1: tp2 p3 r2 dice .8
    pr[1,1,0:2]=2                            # label2: GT absent, pred present -> standard Dice 0
    pr[2,2,0:2]=33; gt[2,2,0:4]=33         # maxilla: tp2 p2 r4 dice 2/3
    pr[3,3,0:4]=34; gt[3,3,0:2]=34         # mandible: tp2 p4 r2 dice 2/3
    pd = td/"pred"; gd=td/"gt"; pd.mkdir(); gd.mkdir()
    write(pd/"case.nii.gz", pr); write(gd/"case.nii.gz", gt)
    res = e.analyze_case(pd/"case.nii.gz", gd/"case.nii.gz", "case")
    rep = e.summarize({"case": res})
    r1m = rep["per_label"]["1"]; r2m = rep["per_label"]["2"]; r3m = rep["per_label"]["3"]
    assert abs(r1m["Dice_mean_standard"] - 0.8) < 1e-12 and abs(r1m["micro_Dice"] - 0.8) < 1e-12
    assert r2m["Dice_mean_standard"] == 0.0 and r2m["absent_GT_correct_empty_rate"] == 0.0 and r2m["GT_absent_cases"] == 1
    assert r3m["GT_absent_cases"] == 1 and r3m["absent_GT_correct_empty_rate"] == 1.0 and r3m["Dice_mean_standard"] is None
    assert abs(rep["per_label"]["33"]["Dice_mean_standard"] - 2/3) < 1e-12
    assert abs(rep["per_label"]["34"]["Dice_mean_standard"] - 2/3) < 1e-12
    assert abs(rep["teeth_1_32"]["Dice_mean_standard_with_fp_cases"] - 0.4) < 1e-12
    assert abs(rep["teeth_1_32"]["Dice_present_only_by_label"]["tooth_11"] - 0.8) < 1e-12
    assert rep["teeth_1_32"]["absent_GT_case_label_pairs_total"] == 31
    assert rep["teeth_1_32"]["absent_GT_false_positive_case_label_pairs"] == 1
    # aggregate micro counts all predicted tooth voxels incl FP on GT-absent labels: tp=2, p=3+2, r=2 ->4/7
    assert abs(rep["teeth_1_32"]["micro_Dice"] - 4/7) < 1e-12, rep["teeth_1_32"]["micro_Dice"]
    wrong = td/"wrongg"; wrong.mkdir(); write(wrong/"case.nii.gz", gt, shift=0.2)
    err = e.analyze_case(wrong/"case.nii.gz", gd/"case.nii.gz", "case")
    assert err["checks"]["geometry_mismatch"] is True
print("UNIT_TESTS_OK")
