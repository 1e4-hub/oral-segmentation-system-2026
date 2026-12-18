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
u, s = c.compose_arrays(coarse, fine, min_component_voxels=3, maxilla_min_voxels=1, canal_left_min_voxels=1)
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

# Non-tooth fragment cleanup: maxilla gated largest, mandible/largest, canals by size. Inputs are not mutated.
coarse2 = np.zeros((30, 30, 40), dtype=np.uint8)
fine2 = np.zeros_like(coarse2)
coarse2[0:3, 0:3, 0:3] = 2       # maxilla main 27 vox
coarse2[5:6, 5:6, 5:6] = 2       # maxilla isolated speck
coarse2[10:20, 0:2, 0:2] = 3     # mandible main 40 vox
coarse2[29, 29, 0:3] = 3         # mandible detached island
coarse2[20:23, 20:23, 20:23] = 4 # left canal component 27 vox
coarse2[25:27, 25:27, 25:28] = 4 # left canal second component 12 vox
coarse2[19, 19, 19] = 4          # left canal tiny fragment
coarse2[1:2, 25:27, 25:27] = 5   # right canal main 4 vox
coarse2[8, 25, 25] = 5           # right canal detached speck
u2, s2 = c.compose_arrays(coarse2, fine2, min_component_voxels=500, maxilla_min_voxels=10, canal_left_min_voxels=20)
assert np.count_nonzero(u2 == 33) == 27 and u2[5, 5, 5] == 0
assert np.count_nonzero(u2 == 34) == 40 and u2[29, 29, 0] == 0
assert np.count_nonzero(u2 == 35) == 27 and u2[25, 25, 25] == 0 and u2[19, 19, 19] == 0
assert np.count_nonzero(u2 == 36) == 4 and u2[8, 25, 25] == 0
assert s2["non_tooth_cleaning"]["33"]["rule"] == "keep_largest_component_if_at_least_min_voxels"
assert s2["non_tooth_cleaning"]["34"]["input_components"] == 2 and s2["non_tooth_cleaning"]["34"]["kept_components"] == 1
assert s2["non_tooth_cleaning"]["35"]["input_components"] == 3 and s2["non_tooth_cleaning"]["35"]["kept_components"] == 1
assert s2["non_tooth_cleaning"]["36"]["input_components"] == 2 and s2["non_tooth_cleaning"]["36"]["kept_components"] == 1
assert s2["non_tooth_fragment_voxels_removed"] == 1 + 3 + 13 + 1
u3, s3 = c.compose_arrays(coarse2, fine2, min_component_voxels=500, maxilla_min_voxels=28, canal_left_min_voxels=20)
assert np.count_nonzero(u3 == 33) == 0 and s3["non_tooth_cleaning"]["33"]["cleared"] is True
assert np.count_nonzero(u3 == 34) == 40  # mandible is unaffected by maxilla threshold
assert np.count_nonzero(coarse2 == 2) == 28 and np.count_nonzero(coarse2 == 5) == 5  # inputs unchanged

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
    r1 = c.compose_one(td/"c.nii.gz", td/"f.nii.gz", td/"o1.nii.gz", min_component_voxels=3, maxilla_min_voxels=1, canal_left_min_voxels=1)
    r2 = c.compose_one(td/"c.nii.gz", td/"f.nii.gz", td/"o2.nii.gz", min_component_voxels=3, maxilla_min_voxels=1, canal_left_min_voxels=1)
    assert r1["output_file_sha256"] == r2["output_file_sha256"]
    assert r1["output_array_sha256"] == r2["output_array_sha256"]
    im = sitk.ReadImage(str(td/"o1.nii.gz")); geom = c.geometry_signature(im)
    assert c.geometry_matches(r1["geometry"], geom)
    got = sitk.GetArrayFromImage(im)
    assert np.array_equal(got, u) and im.GetPixelID() == sitk.sitkUInt8
    assert r1["output_array_sha256"] == __import__("hashlib").sha256(np.ascontiguousarray(u).tobytes()).hexdigest()
    write(td/"c_bad.nii.gz", coarse, shift=0.1)
    try:
        c.compose_one(td/"c_bad.nii.gz", td/"f.nii.gz", td/"badout.nii.gz", min_component_voxels=3, maxilla_min_voxels=1, canal_left_min_voxels=1); raise AssertionError("geometry mismatch accepted")
    except ValueError:
        pass
    try:
        c.compose_one(td/"c.nii.gz", td/"f.nii.gz", td/"o1.nii.gz", min_component_voxels=3, maxilla_min_voxels=1, canal_left_min_voxels=1); raise AssertionError("existing output overwritten silently")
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
