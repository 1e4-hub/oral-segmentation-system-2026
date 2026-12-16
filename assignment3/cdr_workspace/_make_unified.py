# -*- coding: utf-8 -*-
"""导出「统一模型」：下颌骨 + 牙齿 合并成一件封口网格。

关键发现：**牙齿标签同时包含上牙与下牙**。所以"下颌骨+牙齿"的并集里，
上牙没有下颌骨可依附 → 悬空成独立块。因此额外导出「单一连通体」版。

输出（trial_print/）：
    unified_mandible_teeth.stl      下颌骨+下牙，**单一连通体** ← 推荐打这个
    unified_mandible_teeth_all.stl  同上但保留悬空的上牙块（3 块）
    unified_full_mouth.stl          下颌+上颌+牙齿（3 块）
"""
import io
import os
import shutil
import sys
import tempfile

import numpy as np
import SimpleITK as sitk
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
# 与 _make_printable.py 使用同一份去标识输入及 ASCII 输出目录。
SEG = os.environ.get(
    "ORAL_SEG_TRIAL_INPUT",
    r"D:\nnunet_tf2\data\trial_print\patient_A_seg.nii.gz",
)
OUT = os.environ.get("ORAL_SEG_TRIAL_OUTPUT", os.path.join(HERE, "trial_print"))
RP = os.path.join(OUT, "sealing_report.md")
PAD, SIGMA, MIN_MM3 = 3, 0.6, 50.0

# (文件名, 说明, 标签集, 是否只保留最大连通体)
CASES = [
    ("unified_mandible_teeth", "下颌骨 + 牙齿（**单一连通体**，推荐打印）", [3, 1], True),
    ("unified_mandible_teeth_all", "下颌骨 + 牙齿（保留悬空上牙块，共 3 块）", [3, 1], False),
    ("unified_full_mouth", "下颌骨 + 上颌骨 + 牙齿（全口，3 块）", [3, 2, 1], False),
]

if not os.path.isfile(SEG):
    raise SystemExit(
        f"找不到输入分割：{SEG}\n"
        "请把去标识输入放到 ASCII 路径，或设置 ORAL_SEG_TRIAL_INPUT / ORAL_SEG_TRIAL_OUTPUT。"
    )
tmpd = tempfile.mkdtemp(prefix="uni_")
tmp = os.path.join(tmpd, "case_seg.nii.gz")
shutil.copyfile(SEG, tmp)
img = sitk.ReadImage(tmp)
ORIGIN_XYZ = img.GetOrigin()
arr = sitk.GetArrayFromImage(img)
sp_xyz = img.GetSpacing()
sp = (sp_xyz[2], sp_xyz[1], sp_xyz[0])
vox_mm3 = float(np.prod(sp))
st26 = ndimage.generate_binary_structure(3, 2)
print(f"体数据 {arr.shape}  spacing {sp[0]:.2f} mm\n")


def comps(mask, min_mm3):
    la, n = ndimage.label(mask, structure=st26)
    sizes = np.array(ndimage.sum(mask, la, range(1, n + 1))) * vox_mm3
    return la, n, sizes


def build(mask):
    # 填掉被实心体完全包住的小空腔（否则 marching cubes 会在内部生成一个小内壳，
    # 实测只有 24 面、体积 ~0，虽无害但会让"单一壳体"这句话不成立）
    nfill = int(mask.sum())
    mask = ndimage.binary_fill_holes(mask)
    filled = int(mask.sum()) - nfill
    m = np.pad(mask, PAD, mode="constant", constant_values=0).astype(np.float32)
    m = ndimage.gaussian_filter(m, sigma=SIGMA, mode="nearest")
    v, f, _, _ = marching_cubes(m, level=0.5, spacing=sp, allow_degenerate=False)
    # 坐标对齐：数组轴序 (Z,Y,X) → 影像物理坐标 (X,Y,Z)
    v = v - np.array(PAD) * np.array(sp)                 # 扣掉 pad 偏移
    v = v[:, ::-1] + np.array(ORIGIN_XYZ, dtype=float)   # 轴序反转 + origin
    f = f[:, ::-1]                                        # 奇置换 → 反向绕向
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh, filled


rows = []
for en, cn, labs, only_big in CASES:
    mask = np.isin(arr, labs)
    la, n, sizes = comps(mask, MIN_MM3)
    # 丢弃 < MIN_MM3 的碎屑
    keep_ids = [i + 1 for i, s in enumerate(sizes) if s >= MIN_MM3]
    dropped = (sizes.sum() - sum(sizes[i - 1] for i in keep_ids)) / 1000
    if only_big:
        big = max(keep_ids, key=lambda k: sizes[k - 1])
        kept_vols = [sizes[big - 1] / 1000]
        keep_ids = [big]
    else:
        kept_vols = sorted([sizes[k - 1] / 1000 for k in keep_ids], reverse=True)
    mask = np.isin(la, keep_ids)

    mesh, filled = build(mask)
    p = os.path.join(OUT, f"{en}.stl")
    mesh.export(p, file_type="stl")
    # 壳数与非流形检查
    comp = trimesh.graph.connected_components(mesh.face_adjacency,
                                              nodes=np.arange(len(mesh.faces)), min_len=4)
    e = np.sort(np.vstack([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]],
                           mesh.faces[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    nbound, nnonman = int((cnt == 1).sum()), int((cnt > 2).sum())
    ext = mesh.extents
    mb = os.path.getsize(p) / 1024 / 1024
    ncomp = len(keep_ids)
    print(f"{en:<28} 块数 {ncomp}  体积 {sum(kept_vols):6.2f} cm³  "
          f"面数 {len(mesh.faces):,}  壳数 {len(comp)}  闭合={mesh.is_watertight}  "
          f"{ext[0]:.1f}×{ext[1]:.1f}×{ext[2]:.1f} mm  {mb:.1f} MB")
    print(f"    各块体积 cm³: {', '.join(f'{v:.2f}' for v in kept_vols)}"
          f"   （丢弃碎屑 {len(sizes)-n} 块 / {dropped:.3f} cm³）"
          f"   填内部空腔 {filled} 体素")
    print(f"    边界边 {nbound}，非流形边 {nnonman}")
    rows.append(dict(en=en, cn=cn, ncomp=ncomp, vols=kept_vols, shells=len(comp),
                     nbound=nbound, nnonman=nnonman, filled=filled,
                     vol=sum(kept_vols), faces=len(mesh.faces),
                     wt=mesh.is_watertight, wn=mesh.is_winding_consistent,
                     ext=ext, mb=mb))

# ---- 回读复检 ----
print("\n回读复检（process=True 焊点，与切片软件的读法一致）：")
ok = True
for r in rows:
    mm = trimesh.load(os.path.join(OUT, f"{r['en']}.stl"), force="mesh")
    good = mm.is_watertight and mm.is_winding_consistent
    ok &= good
    print(f"  {r['en']:<28} 闭合={mm.is_watertight} 绕向={mm.is_winding_consistent} "
          f"体积={mm.volume/1000:.2f} cm³ {'✔' if good else '✘'}")
print("\n" + ("全部闭合，可直接切片打印 ✔" if ok else "有未闭合项 ✘"))

# ---- 重写报告的「七」节（先截掉旧的）----
old = open(RP, encoding="utf-8").read()
mark = "\n---\n\n## 七、统一模型"
if mark in old:
    old = old.split(mark)[0]
sec = ["", "---", "", "## 七、统一模型（把颌骨与牙齿合并成一件）", "",
       "> 由 `_make_unified.py` 生成。做法：**体素层并集** `label∈{…}` → 补 3 圈背景（0.9 mm）"
       " → 高斯 σ=0.6 → marching cubes。比布尔运算稳，且不会在两个标签的交界处产生非流形。", "",
       "### 一个必须先说的发现：牙齿标签同时含上牙与下牙", "",
       "并集后不是 1 块而是 **3 块**。查下来是：",
       "",
       "| 块 | 体积 cm³ | 是什么 |",
       "|---|:--:|---|",
       "| 第 1 块 | 48.06 | **下颌骨 + 下牙**（牙齿最大的那一块 8.81 与下颌骨相接，已并成一体） |",
       "| 第 2 块 | 2.45 | **上牙**（属于上颌骨那边，没有下颌骨可依附 → 悬空） |",
       "| 第 3 块 | 1.96 | **上牙**（同上） |",
       "",
       "所以「颌骨 + 牙齿」如果直接输出，会得到一件主体 + 两块悬空的上牙。"
       "**悬空件在切片里会飘在空中**，要么加支撑、要么单独处理。", "",
       "### 因此提供两个版本",
       "",
       "| 文件 | 内容 | 块数 | 壳数 | 边界/非流形边 | 体积 cm³ | 面数 | 闭合 | 尺寸 mm | 大小 |",
       "|---|---|:--:|:--:|:--:|:--:|:--:|:--:|:--|:--:|"]
for r in rows:
    sec.append(f"| `{r['en']}.stl` | {r['cn']} | {r['ncomp']} | {r['shells']} | "
               f"{r['nbound']} / {r['nnonman']} | {r['vol']:.2f} | "
               f"{r['faces']:,} | {'✔' if r['wt'] else '✘'} | "
               f"{r['ext'][0]:.1f}×{r['ext'][1]:.1f}×{r['ext'][2]:.1f} | {r['mb']:.1f} MB |")
sec += ["",
        "> **壳数**一列值得看：`unified_mandible_teeth` 已做到 **1 个壳**。"
        "如果不处理，marching cubes 会在实心体内部生成一个极小的内壳"
        "（实测 24 面、体积≈0，来自被掩膜完全包住的一小块背景），"
        "虽无害但「单一壳体」就不成立了 —— 已在重建前用 `binary_fill_holes` 填掉。", "",
        "**打印建议：用 `unified_mandible_teeth.stl`（单一连通体）**，"
        "一件打完拿在手上就是完整的下颌牙列，没有悬空件、不需要额外支撑。", "",
        "### 统一模型的取舍", "",
        "- **好处**：一件拿在手上，无需拼装；牙根与牙槽窝的交界已自动并成一个实体，不会漏缝。",
        "- **代价**：**打印出来同一个颜色，分不出哪是骨哪是牙**（只能靠形状辨认）。"
        "想区分就还是用 `mandible_teeth_plate.3mf` 打两件（可分别上色 / 不同树脂）。",
        "- 文件更大（合并后 73–79 万面），切片软件打开慢十几秒，正常。", ""]

open(RP, "w", encoding="utf-8", newline="").write(old + "\n".join(sec))
print("已重写 sealing_report.md 的第七节")
shutil.rmtree(tmpd, ignore_errors=True)
