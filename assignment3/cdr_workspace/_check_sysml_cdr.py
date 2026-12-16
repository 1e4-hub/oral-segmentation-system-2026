# -*- coding: utf-8 -*-
"""CDR 版 .sysml 静态自检

检查项
  1  块注释 /* */ 配平
  2  { } 配平（忽略注释）
  3  单引号成对
  4  expose 引用是否都已声明
  5  allocate 两端是否都已声明
  6  12 个功能单元是否全部有物理承载
  7  4 个子系统与 PDR 的 4 个单元是否一一对应
  8  子系统需求 × 系统需求 矩阵：23 × 7，无空行无空列
  9  19 个活动名称是否与 PDR 逐字一致（基线核对）
  10 系统需求 / 利益攸关者需求正文与 PDR 逐字一致（基线核对）
  11 视图清单

用法：python _check_sysml_cdr.py [file]
"""
import io
import os
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "06_cdr_sysmlv2_model.sysml")
src = open(F, encoding="utf-8").read()
ok = True


def bad(msg):
    global ok
    ok = False
    print("  【问题】" + msg)


print("=" * 74)
print("文件:", os.path.basename(F))
print("=" * 74)

# ---- 1 注释 ----
o, c = src.count("/*"), src.count("*/")
print(f"\n[1] 块注释  /*={o}  */={c}  ->", "OK" if o == c else "【不配平】")
if o != c:
    bad("注释不配平")

body = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
bo, bc = body.count("{"), body.count("}")
q = body.count("'")
print(f"[2] 花括号  {{={bo}  }}={bc}  ->", "OK" if bo == bc else "【不配平】")
print(f"[3] 单引号  '={q}  ->", "OK（偶数）" if q % 2 == 0 else "【奇数，有未闭合名称】")
if bo != bc or q % 2:
    bad("括号/引号不配平")

# ---- 声明集合 ----
decl = set()
PAT = [
    r"requirement\s*<'[^']*'>\s*'([^']+)'",
    r"\bpart\s+def\s+'([^']+)'",
    r"\bpart\s+'([^']+)'",
    r"\binterface\s+def\s+'([^']+)'",
    r"\bconnection\s+'([^']+)'",
    r"\b(?:perform\s+)?action\s+'([^']+)'",
    r"\bitem\s+def\s+'([^']+)'",
    r"\bitem\s+'([^']+)'",
    r"\bport\s+'([^']+)'",
    r"\ballocation\s+'([^']+)'",
    r"\bdependency\s+'([^']+)'",
    r"\bpackage\s+'([^']+)'",
    r"\bview\s+'([^']+)'",
]
for p in PAT:
    decl |= set(re.findall(p, body))
print(f"\n[4] 声明元素数: {len(decl)}")

# ---- 4 expose ----
ex = re.findall(r"expose\s+(.+?);", body)
miss = []
for e in ex:
    for nm in re.findall(r"'([^']+)'", e):
        if nm not in decl:
            miss.append((nm, e.strip()[:60]))
print(f"[5] expose 语句 {len(ex)} 条 ->", "引用全部已声明 OK" if not miss else "")
for nm, e in miss:
    bad(f"expose 引用未声明元素 '{nm}'  <- {e}")


def last_seg(path):
    parts = re.findall(r"'([^']+)'", path)
    return parts[-1] if parts else ""


# ---- 5 allocate ----
alloc = re.findall(
    r"allocate\s+((?:'[^']+'::)*'[^']+')\s+to\s+((?:'[^']+'::)*'[^']+')", body)
print(f"\n[6] allocation {len(alloc)} 条")
abad = []
for a, b in alloc:
    if last_seg(a) not in decl:
        abad.append(("源", last_seg(a)))
    if last_seg(b) not in decl:
        abad.append(("目标", last_seg(b)))
if abad:
    for k, nm in abad:
        bad(f"allocation {k}端未声明: '{nm}'")
else:
    print("    allocation 两端全部已声明 OK")

# ---- 6 功能单元物理承载 ----
FU = sorted({x for x in decl if re.fullmatch(r"FU\d\.\d_[^']+", x)})
covered = {last_seg(a) for a, b in alloc if re.fullmatch(r"FU\d\.\d_[^']+", last_seg(a))}
print(f"\n[7] 功能单元 {len(FU)} 个，有物理承载 {len(covered)} 个")
if len(FU) != 12:
    bad(f"功能单元应为 12 个，实际 {len(FU)}")
for f in FU:
    if f not in covered:
        bad(f"功能单元未分配物理承载: {f}")
if not [f for f in FU if f not in covered]:
    print("    12 个功能单元全部有物理承载 OK")

# ---- 7 子系统 ----
SS = sorted({x for x in decl if re.fullmatch(r"SS\d_[^']+", x)})
print(f"\n[8] 子系统 {len(SS)} 个:")
for s in SS:
    n = len([a for a, b in alloc if last_seg(b) == s])
    print("     -", s, f"（另有 {n} 条活动/环境类 allocation）")
if len(SS) != 4:
    bad(f"子系统应为 4 个，实际 {len(SS)}")

# ---- 8 子系统需求矩阵 ----
print("\n[9] 子系统需求 × 系统需求 矩阵")
SYSREQ = ["可打印需求", "精准需求", "效率需求", "自动化需求",
          "分元素存储需求", "图像清晰度需求", "尺寸需求"]
ssr_pairs = re.findall(r"requirement\s*<'(SSR-[^']+)'>\s*'([^']+)'", body)
ssr = [c for c, _ in ssr_pairs]
SSR_NAME = dict(ssr_pairs)
trace = re.findall(
    r"dependency\s+'追溯'\s+from\s+'([^']+)'\s+to\s+[^\n;]*'([^']+)'\s*;", body)
mat = {s: set() for s in ssr}
for s, r in trace:
    if s in mat and r in SYSREQ:
        mat[s].add(r)
print(f"    子系统需求 {len(ssr)} 条 × 系统需求 {len(SYSREQ)} 条；追溯边 {len(trace)} 条")
hdr = "    " + "".ljust(12) + "".join(x[:4].ljust(6) for x in SYSREQ)
print(hdr)
for s in ssr:
    print("    " + s.ljust(10) + "".join(("●" if r in mat[s] else "·").ljust(6) for r in SYSREQ))
if len(ssr) != 23:
    bad(f"子系统需求应为 23 条，实际 {len(ssr)}")
cols = {r: [s for s in ssr if r in mat[s]] for r in SYSREQ}
print("    覆盖数: " + "  ".join(f"{r[:4]}={len(v)}" for r, v in cols.items()))
empty_rows = [s for s in ssr if not mat[s]]
empty_cols = [r for r in SYSREQ if not cols[r]]
if empty_rows:
    bad(f"空行（无系统需求来源）: {empty_rows}")
if empty_cols:
    bad(f"空列（无子系统需求承接）: {empty_cols}")
if not empty_rows and not empty_cols:
    print("    无空行、无空列 OK")

# ---- 9 活动名核对 ----
print("\n[10] 活动名称与 PDR 逐字核对")
ACT_PDR = ["张开口腔", "关闭口腔", "采集口内影像", "传输影像至系统", "校验影像完整性",
           "统计影像覆盖范围", "判定数据是否充分", "重采样与体素归一化", "拼接整体口腔影像",
           "载入分割模型", "推理输出元素掩膜", "后处理与冲突消解", "获取图像与模型",
           "选择目标模型", "解析选择条件", "抽取目标元素网格", "转换为可打印格式",
           "校验封闭性与尺寸", "输出至3D打印机"]
ACT_CDR = ACT_PDR + ["人工修正掩膜"]      # V20 是 CDR 新增
lack = [a for a in ACT_PDR if a not in decl]
print(f"    PDR 的 19 个活动（须逐字保留）: {19 - len(lack)}/19", "OK" if not lack else "")
lack2 = [a for a in ACT_CDR if a not in decl]
print(f"    CDR 20 个活动（含新增 V20）: {20 - len(lack2)}/20", "OK" if not lack2 else "")
if lack2:
    bad(f"活动名称缺失: {lack2}")
if lack:
    bad(f"活动名称缺失: {lack}")

# ---- 10 需求正文核对 ----
print("\n[11] 需求正文与 SRR/PDR 逐字核对")
REQ_DOC = {
    "接触需求": "提取影像时无接触",
    "操作需求": "操作全过程尽可能自动化完成",
    "图像质量需求": "图像清晰度高",
    "分割需求": "分割准确度高，耗时短",
    "交互需求": "可实现三维模型各元素单独显示或隐藏",
    "结果产出需求": "可3D打印出实物模型",
    "可打印需求": "可生成能被3D打印机识别的数据",
    "精准需求": "可精准分割口腔影像",
    "效率需求": "可快速分割口腔影像",
    "自动化需求": "可自动完成口腔影像的分割以及三维模型的生成",
    "分元素存储需求": "可将三维模型中各元素数据单独存储",
    "图像清晰度需求": "可生成高清图像",
    "尺寸需求": "口扫仪尖端的横截面尺寸不超过1cm×1cm",
}
norm = re.sub(r"\s+", "", src)
badreq = [k for k, v in REQ_DOC.items() if v not in norm]
print(f"    13 条需求正文: {13 - len(badreq)}/13", "OK" if not badreq else "")
if badreq:
    bad(f"需求正文缺失或不一致: {badreq}")

# ---- 10b 原型范围 ----
print("\n[11] 原型范围（见 08_prototype_scope_and_system_tailoring.md）")
PROTO = sorted({x for x in decl if re.fullmatch(r"P\d_[^']+", x)})
palloc = [(last_seg(a), last_seg(b)) for a, b in alloc if last_seg(b) in PROTO]
print(f"    原型模块 {len(PROTO)} 个: " + "、".join(p.split("_")[1] for p in PROTO))
if len(PROTO) != 8:
    bad(f"原型模块应为 8 个 P1–P8，实际 {len(PROTO)}")
inP = {a for a, b in palloc}
print(f"    进入原型的功能单元 {len(inP)} / 12")
KEEP = {"FU1.1_采集控制单元", "FU3.3_打印执行单元"}
extra = inP - {f for f in FU}
miss = KEEP & inP
if miss:
    bad(f"设计保留的功能单元不应进原型: {miss}")
out_of_scope = sorted(set(FU) - inP)
print(f"    设计保留（不进原型）: " + "、".join(o.split('_')[1] for o in out_of_scope))
if set(out_of_scope) != KEEP:
    bad(f"设计保留应为 FU1.1 / FU3.3，实际 {out_of_scope}")

# ---- 11 视图 ----
views = re.findall(r"view\s+'([^']+)'\s*:", body)
print(f"\n[12] 视图 {len(views)} 张:")
for v in views:
    t = re.search(r"view\s+'" + re.escape(v) + r"'\s*:\s*([^\s{;]+)", body)
    print("     -", v, f"（{t.group(1).split('::')[-1]}）" if t else "")

print("\n" + "=" * 74)
print("自检结果:", "全部通过 OK" if ok else "存在问题，请按上面【问题】逐条修")
print("=" * 74)
sys.exit(0 if ok else 1)
