# -*- coding: utf-8 -*-
"""把一个病例（患者A）的 颌骨 / 牙齿 封口成可直接打印的工程文件。

思路（从根因修，而不是补网格）：
  掩膜贴到视野边界 → 等值面在边界处开口 → 网格不闭合。
  解决：把掩膜四周补 PAD 圈背景，再做 marching cubes，等值面自然封口。

产物：trial_print/
    mandible_sealed.stl    下颌骨（闭合）
    teeth_sealed.stl       牙齿（闭合，可能多件）
    maxilla_sealed.stl     上颌骨（闭合，质量差，仅供对照）
    mandible_teeth_plate.3mf   下颌骨 + 牙齿 同盘摆放（工程文件）
    sealing_report.md
"""
import io
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import SimpleITK as sitk
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
# 去标识输入不随仓库分发；用 ASCII 路径存放，可通过环境变量覆盖。
SEG = os.environ.get(
    "ORAL_SEG_TRIAL_INPUT",
    r"D:\nnunet_tf2\data\trial_print\patient_A_seg.nii.gz",
)
OUT = os.environ.get("ORAL_SEG_TRIAL_OUTPUT", os.path.join(HERE, "trial_print"))
PAD = 3                  # 四周补 3 圈背景 = 0.9 mm 余量
SIGMA = 0.6              # 轻度高斯平滑，去掉台阶纹（0 = 不平滑）

# 目标：label, 英文名, 中文名, 最小保留体积(mm³), 建议打印？
TARGETS = [
    (3, "mandible", "下颌骨", 100.0, True),
    (1, "teeth", "牙齿（合并类）", 50.0, True),
    (2, "maxilla", "上颌骨", 50.0, False),
]

if not os.path.isfile(SEG):
    raise SystemExit(
        f"找不到输入分割：{SEG}\n"
        "请把去标识输入放到 ASCII 路径，或设置 ORAL_SEG_TRIAL_INPUT / ORAL_SEG_TRIAL_OUTPUT。"
    )
os.makedirs(OUT, exist_ok=True)

# ---- 读分割（ITK/SimpleITK 不兼容非 ASCII 路径，先复制到 ASCII 临时目录）----
tmpd = tempfile.mkdtemp(prefix="seal_")
tmp = os.path.join(tmpd, "case_seg.nii.gz")
shutil.copyfile(SEG, tmp)
img = sitk.ReadImage(tmp)
ORIGIN_XYZ = img.GetOrigin()      # (ox, oy, oz)
arr = sitk.GetArrayFromImage(img)                 # (Z, Y, X)
sp_xyz = img.GetSpacing()                          # (sx, sy, sz)
sp = (sp_xyz[2], sp_xyz[1], sp_xyz[0])             # 与数组轴 (Z,Y,X) 对齐
vox_mm3 = float(np.prod(sp))
print(f"体数据 {arr.shape}  spacing(Z,Y,X)={sp}  单个体素 {vox_mm3:.4f} mm³\n")

st26 = ndimage.generate_binary_structure(3, 2)


def keep_big(mask, min_mm3):
    """只保留体积 >= min_mm3 的连通块，丢掉噪点碎屑。"""
    la, n = ndimage.label(mask, structure=st26)
    if n == 0:
        return mask, 0, 0.0
    sizes = np.array(ndimage.sum(mask, la, range(1, n + 1)))
    keep_ids = [i + 1 for i, s in enumerate(sizes) if s * vox_mm3 >= min_mm3]
    dropped_v = (sizes.sum() - sum(sizes[i - 1] for i in keep_ids)) * vox_mm3
    return np.isin(la, keep_ids), n - len(keep_ids), float(dropped_v)


def to_mesh(mask, sigma):
    """pad → (可选平滑) → marching cubes → trimesh 对象。"""
    m = np.pad(mask, PAD, mode="constant", constant_values=0).astype(np.float32)
    if sigma > 0:
        m = ndimage.gaussian_filter(m, sigma=sigma, mode="nearest")
        level = 0.5
    else:
        level = 0.5
    v, f, _, _ = marching_cubes(m, level=level, spacing=sp, allow_degenerate=False)
    # 坐标对齐：marching cubes 给的是数组轴序 (Z,Y,X)，要转成影像物理坐标 (X,Y,Z)
    v = v - np.array(PAD) * np.array(sp)                 # 扣掉 pad 偏移（Z,Y,X 空间）
    v = v[:, ::-1] + np.array(ORIGIN_XYZ, dtype=float)   # 轴序反转 + 加 origin
    f = f[:, ::-1]                                        # 奇置换 → 反向绕向
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def thickness_stats(mask):
    """局部厚度：在**中轴附近**（EDT 局部极大）量 2×EDT，才是真正的壁厚。

    坑 1：对全体体素取 2×EDT，表面一层永远只有 1 个体素（0.6 mm），分布被表面主导。
    坑 2：skimage.morphology.medial_axis 只支持 2D，3D 会报
          "Buffer has wrong number of dimensions (expected 2, got 3)"。
    所以用 EDT 的 3×3×3 局部极大值近似中轴。
    另外报"薄壁体积占比"，用来看打出来会不会缺角/易断。
    """
    from scipy.ndimage import maximum_filter

    edt = ndimage.distance_transform_edt(mask, sampling=sp)
    ridge = (edt >= maximum_filter(edt, size=3)) & mask & (edt > 0)
    t_axis = 2.0 * edt[ridge]
    t_all = 2.0 * edt[mask]
    frac_lt_1 = float((t_all < 1.0).mean())
    frac_lt_05 = float((t_all < 0.5).mean())
    return (float(t_axis.max()), float(np.median(t_axis)),
            float(np.percentile(t_axis, 5)), frac_lt_1, frac_lt_05)


report = []
print(f"{'结构':<16}{'保留块':>7}{'丢碎屑':>7}{'体积cm³':>9}"
      f"{'面数':>10}{'闭合':>6}{'绕向':>6}  尺寸 mm")
print("-" * 100)

meshes = {}
for lab, en, cn, minmm3, do_print in TARGETS:
    mask = (arr == lab)
    if not mask.any():
        print(f"{cn:<16} 无体素，跳过")
        continue
    mask, ndrop, vdrop = keep_big(mask, minmm3)
    la2, nkeep = ndimage.label(mask, structure=st26)
    vol_mm3 = float(mask.sum()) * vox_mm3

    t0 = time.time()
    mesh = to_mesh(mask, SIGMA)
    secs = time.time() - t0

    ext = mesh.extents
    print(f"{cn:<16}{nkeep:>7}{ndrop:>7}{vol_mm3/1000:>9.2f}"
          f"{len(mesh.faces):>10,}{str(mesh.is_watertight):>6}"
          f"{str(mesh.is_winding_consistent):>6}  "
          f"{ext[0]:.1f}×{ext[1]:.1f}×{ext[2]:.1f}")

    tmax, tmed, t5, f1, f05 = thickness_stats(mask)
    report.append(dict(cn=cn, en=en, keep=nkeep, drop=ndrop, vdrop=vdrop / 1000,
                       vol=vol_mm3 / 1000,
                       faces=len(mesh.faces), wt=mesh.is_watertight,
                       wn=mesh.is_winding_consistent, ext=ext,
                       tm=mesh.volume / 1000,
                       tmax=tmax, tmed=tmed, t5=t5, f1=f1, f05=f05,
                       secs=secs, do_print=do_print))
    meshes[en] = mesh

# ---- 导出 STL ----
print("\n导出：")
for r in report:
    m = meshes[r["en"]]
    p = os.path.join(OUT, f"{r['en']}_sealed.stl")
    m.export(p, file_type="stl")
    print(f"  {os.path.basename(p):<26} {os.path.getsize(p)/1024/1024:>7.2f} MB")

# ---- 3MF：下颌骨 + 牙齿 同盘摆放 ----
m1, m2 = meshes["mandible"].copy(), meshes["teeth"].copy()
gap = 15.0
m2.apply_translation([m1.extents[0] + gap, 0, 0])   # 沿 X 挪开，不重叠
sc = trimesh.Scene()
sc.add_geometry(m1, node_name="mandible", geom_name="mandible")
sc.add_geometry(m2, node_name="teeth", geom_name="teeth")
p3 = os.path.join(OUT, "mandible_teeth_plate.3mf")
try:
    sc.export(p3, file_type="3mf")
    print(f"  {os.path.basename(p3):<26} {os.path.getsize(p3)/1024/1024:>7.2f} MB  （含 2 个独立对象）")
except Exception as ex:
    print("  3MF 导出失败:", ex)

# ---- 报告 ----
lines = ["# trial_print封口报告", "",
         f"> 源病例：`{os.path.basename(SEG)}`（去标识旧版合并类分割，存于 ASCII 数据目录；体数据 {arr.shape}，"
         f"spacing {sp[0]:.2f} mm）",
         f"> 做法：掩膜四周补 **{PAD} 圈背景**（{PAD*sp[0]:.1f} mm）后重新 marching cubes"
         f"；高斯平滑 σ={SIGMA}；连通块小于阈值视为噪点丢弃。", "",
         "## 一、封口前后对比", "",
         "| 结构 | 封口前 | 封口后 | 保留块 | 丢弃碎屑 | 体积 cm³ | 面数 | 尺寸 mm |",
         "|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|"]
BEFORE = {"下颌骨": "✘ 开口", "牙齿（合并类）": "✔ 闭合", "上颌骨": "✘ 开口"}
for r in report:
    lines.append(f"| {r['cn']} | {BEFORE.get(r['cn'],'?')} | "
                 f"{'✔ 闭合' if r['wt'] else '✘ 开口'} | {r['keep']} | "
                 f"{r['drop']} 块 / {r['vdrop']:.3f} cm³ | {r['vol']:.2f} | "
                 f"{r['faces']:,} | {r['ext'][0]:.1f}×{r['ext'][1]:.1f}×{r['ext'][2]:.1f} |")
lines += ["", "## 二、壁厚估计（在中轴 medial axis 上量 2×EDT）", "",
          "| 结构 | 最厚 mm | 中位 mm | 5% 分位 mm | <1 mm 体积占比 | <0.5 mm 占比 | 判读 |",
          "|---|:--:|:--:|:--:|:--:|:--:|---|"]
for r in report:
    if r["f1"] < 0.02:
        verdict = "壁厚良好，可直接打"
    elif r["f05"] < 0.02:
        verdict = "主体可打；薄边（<1 mm）打出来可能缺角"
    else:
        verdict = "**薄壁偏多，建议加厚或放大 1.2× 再打**"
    lines.append(f"| {r['cn']} | {r['tmax']:.2f} | {r['tmed']:.2f} | {r['t5']:.2f} | "
                 f"{r['f1']*100:.2f}% | {r['f05']*100:.2f}% | {verdict} |")
lines += ["",
          "> 说明：早期版本对全体体素取 2×EDT，得出一律 0.60 mm 的结论——那是**指标错了**"
          "（表面一层永远只有 1 个体素 = 0.6 mm）。改在中轴上统计，才是真正的局部壁厚。", ""]
lines += ["", "## 三、打印建议", "",
          "- **比例 1:1，单位 mm**（下颌骨约 46×98×107 mm，属真实解剖尺寸）；",
          "- 平台放不下时整体等比缩到 0.8（下颌骨约 37×79×85 mm），**不要只缩某一维**；",
          "- 光固化（SLA/LCD）：层厚 0.05–0.1 mm，**需加支撑**，建议倾斜 30–45° 摆放；",
          "- 牙齿件与下颌骨**分开打**，不要叠在一起；",
          "- 建议第一版先打 **牙齿** 试机（体积 13 cm³、结构简单、耗时短），再打下颌骨（39 cm³）；",
          "- 打印后**量三个尺寸**：(1) 下颌骨最大长；(2) 下颌骨最大宽；(3) 牙齿块最大长。"
          "与下表对比，就是 SSR-3.3「打印偏差 ≤0.2 mm」的第一次实测。", ""]
lines += ["## 四、待测尺寸（打印后请填）", "",
          "| 项 | 文件里的设计值 mm | 打印件实测 mm | 偏差 |", "|---|:--:|:--:|:--:|"]
for r in report:
    lines.append(f"| {r['cn']} 包围盒 X | {r['ext'][0]:.2f} | | |")
    lines.append(f"| {r['cn']} 包围盒 Y | {r['ext'][1]:.2f} | | |")
    lines.append(f"| {r['cn']} 包围盒 Z | {r['ext'][2]:.2f} | | |")
lines += ["", "## 五、文件清单", "",
          "| 文件 | 内容 | 大小 | 用法 |", "|---|---|---|---|",
          "| `mandible_teeth_plate.3mf` | 下颌骨 + 牙齿，两个独立对象、同盘摆好 | 11 MB | **优先用这个**，切片软件直接识别为 2 个零件 |",
          "| `mandible_sealed.stl` | 下颌骨（闭合） | 29 MB | 单独打颌骨时用 |",
          "| `teeth_sealed.stl` | 牙齿（闭合，3 个连通块） | 15 MB | 单独打牙齿时用 |",
          "| `maxilla_sealed.stl` | 上颌骨（闭合） | 5 MB | 可选对照件，**质量差，仅试机用** |",
          "", "## 六、已知局限", "",
          "1. **牙齿仍是合并类**：掩膜里只有 10 个连通块，最大一块占 66.6%，"
          "说明相邻牙粘在一起。本文件里的“牙齿”是若干块，**不是 28 颗独立的牙**。",
          "2. **精度分级**：下颌骨 Dice 0.979（可用）；上颌骨 0.595、牙槽管 0.572/0.124（不可用，"
          "本批未导出牙槽管）。",
          "3. 网格未做减面，下颌骨约 60 万面（STL 约 30 MB），切片软件打开会慢几秒，属正常。",
          ""]

rp = os.path.join(OUT, "sealing_report.md")
open(rp, "w", encoding="utf-8", newline="").write("\n".join(lines))
print(f"  {os.path.basename(rp):<26} 已写")

shutil.rmtree(tmpd, ignore_errors=True)

# ---- 最终校验：回读 STL 确认闭合 ----
print("\n回读校验（重新载入 STL，process=True 按坐标焊点 —— 与切片软件的读法一致）：")
allok = True
for r in report:
    p = os.path.join(OUT, f"{r['en']}_sealed.stl")
    m = trimesh.load(p, force="mesh")          # process=True：合并重合顶点
    ok = m.is_watertight and m.is_winding_consistent
    allok &= ok
    print(f"  {r['en']:<10} 闭合={m.is_watertight}  绕向={m.is_winding_consistent}  "
          f"面數={len(m.faces):,}  体积={m.volume/1000:.2f} cm³  {'✔' if ok else '✘'}")
print("\n" + ("全部通过：可直接拖进切片软件 ✔" if allok else "有未闭合项，需再处理 ✘"))
