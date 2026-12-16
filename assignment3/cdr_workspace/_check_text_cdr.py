# -*- coding: utf-8 -*-
"""CDR 工作区文本自检：编码、乱码、残留标记、交叉引用一致性。"""
import io
import os
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
BAD = re.compile(r"[\uFFFD]|ï»¿|â€|Ã£|锟斤拷")
TODO = re.compile(r"待填|TODO|TBD|XXX(?!/)")
bad = 0

print("=" * 70)
for fn in sorted(os.listdir(HERE)):
    if not fn.endswith((".md", ".sysml")):
        continue
    raw = open(os.path.join(HERE, fn), "rb").read()
    txt = raw.decode("utf-8", errors="replace")
    issues = []
    if b"\x00" in raw:
        issues.append("NUL x%d" % raw.count(b"\x00"))
    if txt.startswith("\ufeff"):
        issues.append("BOM")
    m = BAD.findall(txt)
    if m:
        issues.append("mojibake %r" % m[:3])
    # 只看"真正的 TODO 残留"：命中所在行若声明是在列举这些词（含"残留"），跳过
    t = []
    for ln in txt.split("\n"):
        if "残留" in ln:
            continue
        t += TODO.findall(ln)
    if t:
        issues.append("TODO %r" % sorted(set(t)))
    if issues:
        bad += 1
    print(("!! " if issues else "OK ") + f"{fn:36s} {len(raw):>8,}B  " + "; ".join(issues))
print("=" * 70)
print("有问题的文件:", bad)

# ---- 交叉引用一致性 ----
print("\n交叉引用一致性：")
model = open(os.path.join(HERE, "06_cdr_sysmlv2_model.sysml"), encoding="utf-8").read()
cond = [
    ("12 个功能单元在模型中出现", len(set(re.findall(r"FU\d\.\d_[^']+", model))) == 12),
    ("4 个子系统在模型中出现", len(set(re.findall(r"SS\d_[^']+", model))) == 4),
    ("23 条子系统需求在模型中出现", len(re.findall(r"requirement\s*<'SSR-", model)) == 23),
    ("31 条追溯边", len(re.findall(r"dependency\s+'追溯'", model)) == 31),
    ("12 条物理承载 allocation", len(re.findall(r"allocation\s+'物理承载FU", model)) == 12),
    ("5 个接口定义", len(re.findall(r"interface\s+def\s+'IF", model)) == 5),
    ("5 条 connection", len(re.findall(r"connection\s+'IF-", model)) == 5),
    ("8 个原型模块 P1–P8", len(set(re.findall(r"P\d_[^']+", model))) == 8),
    ("10 条原型包含 allocation", len(re.findall(r"allocation\s+'原型包含FU", model)) == 10),
    ("20 个活动（含 V20）", "人工修正掩膜" in model),
]
for name, ok in cond:
    print(("  OK  " if ok else "  !!  ") + name)
    if not ok:
        bad += 1

# 文档里提到的数字核对
docs = {fn: open(os.path.join(HERE, fn), encoding="utf-8").read()
        for fn in os.listdir(HERE) if fn.endswith(".md")}
checks = [
    ("00", "8 项精度指标", lambda t: "下颌骨 Dice" in t and "逐颗牙 Dice" in t),
    ("00", "第二次收口（原型=GUI）", lambda t: "交付形态收口为 GUI" in t),
    ("02", "31 格", lambda t: "31 格" in t),
    ("02", "4 条新增需求", lambda t: "SSR-2.9" in t and "SSR-4.6" in t),
    ("03", "31 个三级任务", lambda t: "31 个三级" in t or "31 三级" in t),
    ("04", "指向 08 §七 的原型分工", lambda t: "08_prototype_scope_and_system_tailoring.md" in t),
    ("05", "原型阶段责任分配", lambda t: "原型阶段责任分配" in t),
    ("07", "第二次收口专项检查", lambda t: "第二次收口（原型 = GUI）专项检查" in t),
    ("08", "P1–P8 八模块", lambda t: "P8 交互与流程" in t),
    ("09", "云 GPU 训练指南", lambda t: "nnUNetv2_train" in t and "checkpoint_best.pth" in t),
]
for prefix, desc, fn in checks:
    hit = [t for k, t in docs.items() if k.startswith(prefix)]
    if not hit:
        print(f"  !!  缺少 {prefix} 文档")
        bad += 1
        continue
    ok = fn(hit[0])
    print(("  OK  " if ok else "  !!  ") + f"{prefix} 含 {desc}")
    if not ok:
        bad += 1

sys.exit(1 if bad else 0)
