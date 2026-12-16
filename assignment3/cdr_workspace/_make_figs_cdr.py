# -*- coding: utf-8 -*-
"""CDR 八张图

L1_logical_architecture.png        4 子系统 + 12 功能单元
L2_subsystem_interfaces.png      4 子系统端口 + 5 条接口（内部块图）
L3_subsystem_activity.png      泳道 = 4 子系统 + 患者，20 个活动
L4_subsystem_requirements.png      23 条子系统需求按子系统分组
L5_requirements_traceability_matrix.png      23 × 7 矩阵（31 个关系格）
P1_physical_architecture.png        硬件 / 软件 / AI 算法 / 操作人员
P2_wbs_and_roles.png       31 个三级任务 + 4 人负载
G1_prototype_architecture.png       P1–P8 原型模块与四层架构
"""
import io
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

RGF = "C:/Windows/Fonts/msyh.ttc"
BDF = "C:/Windows/Fonts/msyhbd.ttc"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
_fc = {}


def F(s, b=False):
    k = (s, b)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(BDF if b else RGF, s, index=0)
    return _fc[k]


def wrap(d, t, f, w):
    out = []
    for p in t.split("\n"):
        cur = ""
        for ch in p:
            if d.textlength(cur + ch, font=f) <= w:
                cur += ch
            else:
                if cur:
                    out.append(cur)
                cur = ch
        out.append(cur)
    return out


def para(d, x, y, w, h, t, f, fill, lh=1.28, pad=6):
    lines = wrap(d, t, f, w - 2 * pad)
    lhp = f.size * lh
    sy = y + (h - lhp * len(lines)) / 2
    for i, ln in enumerate(lines):
        d.text((x + w / 2, sy + i * lhp), ln, font=f, fill=fill, anchor="ma")


def box(d, x, y, w, h, fill, oc, r=12, wid=3, t=None, f=None, tf=(32, 33, 36), lh=1.28):
    d.rounded_rectangle([x, y, x + w, y + h], radius=r, fill=fill, outline=oc, width=wid)
    if t:
        para(d, x, y, w, h, t, f or F(16), tf, lh=lh)


def head(d, p1, p2, c, s=13):
    a = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    d.polygon([p2,
               (p2[0] + s * math.cos(a + math.radians(152)), p2[1] + s * math.sin(a + math.radians(152))),
               (p2[0] + s * math.cos(a - math.radians(152)), p2[1] + s * math.sin(a - math.radians(152)))],
              fill=c)


def arrow(d, pts, c=(95, 99, 104), w=3, s=13):
    for i in range(len(pts) - 1):
        d.line([pts[i], pts[i + 1]], fill=c, width=w, joint="curve")
    head(d, pts[-2], pts[-1], c, s)


def title(d, t, sub=None):
    d.text((56, 26), t, font=F(34, True), fill=(11, 46, 111), anchor="la")
    d.line([(56, 80), (152, 80)], fill=(26, 115, 232), width=6)
    if sub:
        d.text((56, 94), sub, font=F(18), fill=(95, 99, 104), anchor="la")


# ---- 主题色 ----
BLUE = ("#E8F0FE", "#1A73E8", "#0B2E6F")
RED = ("#FDE7E9", "#D93025", "#8C1D18")
ORANGE = ("#FFF4E5", "#E8710A", "#8A4000")
PURPLE = ("#F3E8FD", "#8430CE", "#4A1259")
GREEN = ("#E6F4EA", "#137333", "#0D5223")
GREY = ("#F1F3F4", "#9AA0A6", "#3C4043")

SS = [
    ("SS1", "影像扫描子系统", "硬件 · 口内扫描仪", BLUE, ["FU1.1 采集控制", "FU1.2 影像传输", "FU1.3 完整性校验"]),
    ("SS2", "数据分析计算子系统", "计算主机 + AI 算法", RED,
     ["FU2.1 数据充分性判定", "FU2.2 重建与预处理", "FU2.3 智能分割", "FU2.4 元素提取与存储"]),
    ("SS3", "模型输出与打印子系统", "硬件 · 3D 打印机", ORANGE,
     ["FU3.1 打印文件生成", "FU3.2 可打印性校验", "FU3.3 打印执行"]),
    ("SS4", "屏幕渲染子系统", "显示器 + 交互", PURPLE, ["FU4.1 结果呈现", "FU4.2 交互选择"]),
]

SSR = [
    ("SS1 影像扫描", [("SSR-1.1", "非接触式采集", "尖端 ≤1cm×1cm"), ("SSR-1.2", "影像分辨率", "体素 ≤0.30 mm"),
                  ("SSR-1.3", "采集覆盖率", "≥95%"), ("SSR-1.4", "传输完整性", "失败率 <0.1%")], BLUE),
    ("SS2 数据分析计算", [("SSR-2.1", "数据充分性判定", "准确率 ≥95%"), ("SSR-2.2", "预处理一致性", "HU 偏差 <2%"),
                    ("SSR-2.3", "下颌骨分割精度", "Dice ≥0.975 / HD95 ≤4mm"),
                    ("SSR-2.4", "牙齿分割精度", "Dice ≥0.90 / HD95 ≤7mm"),
                    ("SSR-2.5", "逐颗牙分离", "单颗 Dice ≥0.85 / ≥28 颗"),
                    ("SSR-2.6", "单例处理时延", "≤40 s"), ("SSR-2.7", "分元素独立存储", "一元素一文件"),
                    ("SSR-2.8", "全流程无人值守", "连续 10 例"),
                    ("SSR-2.9", "结构与测量指标生成", "≤2 s / 字段 100%")], RED),
    ("SS3 模型输出与打印", [("SSR-3.1", "格式可识别", "3 款切片软件"), ("SSR-3.2", "网格水密流形", "非流形边 = 0"),
                     ("SSR-3.3", "打印尺寸精度", "偏差 ≤0.2 mm"), ("SSR-3.4", "单位与比例", "1:1 mm")], ORANGE),
    ("SS4 屏幕渲染", [("SSR-4.1", "分元素显隐", "≥28 项 / ≤200ms"), ("SSR-4.2", "选择交互正确性", "解析 100%"),
                  ("SSR-4.3", "渲染性能", "≥30 fps @百万面"),
                  ("SSR-4.4", "GUI 交互效率", "≤5 min / ≤12 次点击"),
                  ("SSR-4.5", "诊断参考与免责", "来源标签 + 常驻免责"),
                  ("SSR-4.6", "掩膜人工修正", "撤销≥20 步 / 重算≤5 s")], PURPLE),
]

SYSREQ = ["1.1 可打印", "1.2 精准", "1.3 效率", "1.4 自动化", "1.5 分元素存储", "1.6 图像清晰度", "2.1 尺寸"]
TRACE = {
    "SSR-1.1": [6], "SSR-1.2": [5], "SSR-1.3": [3, 5], "SSR-1.4": [3, 5],
    "SSR-2.1": [3], "SSR-2.2": [5], "SSR-2.3": [1], "SSR-2.4": [1],
    "SSR-2.5": [1, 4], "SSR-2.6": [2], "SSR-2.7": [4], "SSR-2.8": [3],
    "SSR-3.1": [0], "SSR-3.2": [0], "SSR-3.3": [0], "SSR-3.4": [0],
    "SSR-4.1": [4], "SSR-4.2": [3, 4], "SSR-4.3": [2],
    # CDR 第二次收口新增
    "SSR-2.9": [2, 4], "SSR-4.4": [2, 3], "SSR-4.5": [3, 4], "SSR-4.6": [1, 4],
}

# L5 的行序：按子系统分组 + 新增项紧邻同组
L5_ORDER = [
    ("SS1 影像扫描", ["SSR-1.1", "SSR-1.2", "SSR-1.3", "SSR-1.4"]),
    ("SS2 数据分析计算", ["SSR-2.1", "SSR-2.2", "SSR-2.3", "SSR-2.4", "SSR-2.5",
                    "SSR-2.6", "SSR-2.7", "SSR-2.8", "SSR-2.9"]),
    ("SS3 模型输出与打印", ["SSR-3.1", "SSR-3.2", "SSR-3.3", "SSR-3.4"]),
    ("SS4 屏幕渲染", ["SSR-4.1", "SSR-4.2", "SSR-4.3", "SSR-4.4", "SSR-4.5", "SSR-4.6"]),
]
L5_NAME = {}
for grp, reqs, col in SSR:
    for code, name, metric in reqs:
        L5_NAME[code] = (name, col)


# ===========================================================================
def fig_l1():
    W, H = 1900, 1080
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title(d, "图 L1　逻辑架构：4 个子系统 + 12 个功能单元",
          "对应 v1 的模块定义图；4 个子系统与 PDR 的 4 个功能单元一一对应，功能单元是分工与测试的最小单位")

    BW, GAP, TOP = 420, 40, 200
    x0 = (W - (4 * BW + 3 * GAP)) / 2
    for i, (sid, name, carrier, col, fus) in enumerate(SS):
        cx = x0 + i * (BW + GAP)
        d.rounded_rectangle([cx, TOP, cx + BW, TOP + 700], radius=16, fill="#FFFFFF", outline=col[1], width=3)
        d.rectangle([cx, TOP, cx + BW, TOP + 96], fill=col[1])
        d.text((cx + BW / 2, TOP + 24), sid, font=F(26, True), fill="white", anchor="ma")
        para(d, cx + 6, TOP + 50, BW - 12, 44, name, F(19, True), "white", lh=1.2, pad=2)
        d.text((cx + BW / 2, TOP + 112), carrier, font=F(15), fill=col[2], anchor="ma")
        y = TOP + 148
        for j, fu in enumerate(fus):
            box(d, cx + 16, y, BW - 32, 96, col[0], col[1], r=10, wid=2, t=fu, f=F(17, True), tf=col[2])
            y += 112
        d.text((cx + BW / 2, TOP + 640), f"{len(fus)} 个功能单元", font=F(16, True), fill=col[2], anchor="ma")

    # 主链
    ymid = TOP + 200
    for i, lab in enumerate(["IF-1 影像流", "IF-5 打印投递"]):
        a = x0 + (i if i == 0 else 1) * (BW + GAP) + BW
        b = x0 + (i + 1 if i == 0 else 2) * (BW + GAP)
        if i == 1:
            a = x0 + 1 * (BW + GAP) + BW + 12
            b = x0 + 2 * (BW + GAP) - 12
        arrow(d, [(a + 2, ymid), (b - 2, ymid)], (217, 48, 37), 4, 15)
        d.text(((a + b) / 2, ymid - 32), lab, font=F(14, True), fill=(217, 48, 37), anchor="ma")

    # SS2 ↔ SS4
    xs2 = x0 + 1 * (BW + GAP) + BW / 2
    xs4 = x0 + 3 * (BW + GAP) + BW / 2
    arrow(d, [(xs2 + 40, TOP + 706), (xs2 + 40, TOP + 760), (xs4, TOP + 760), (xs4, TOP + 706)],
          (132, 48, 206), 3, 12)
    d.text(((xs2 + xs4) / 2, TOP + 770), "IF-3 结果提交 / IF-4 选择（人机回路）",
           font=F(15, True), fill=(132, 48, 206), anchor="ma")

    # SS2 → SS1 重扫
    arrow(d, [(xs2 - 60, TOP - 6), (xs2 - 60, TOP - 56), (x0 + BW / 2, TOP - 56), (x0 + BW / 2, TOP - 6)],
          (217, 48, 37), 3, 12)
    d.text((xs2 - 48, TOP - 84), "IF-2 重扫指令（数据质量回路）", font=F(15, True), fill=(217, 48, 37), anchor="la")

    ry = TOP + 830
    d.text((56, ry), "三条主线的读法", font=F(20, True), fill=(11, 46, 111), anchor="la")
    notes = [
        "① 信息主线：SS1 扫描 →（IF-1）→ SS2 计算 →（IF-5）→ SS3 打印。一条直线，没有跨两段以上的连线。",
        "② 人机回路：SS2 出结果 →（IF-3）→ SS4 呈现 → 人选择 →（IF-4）→ SS2 提取。这条回路是逐颗牙选取的前提。",
        "③ 数据质量回路：SS2 判定不充分 →（IF-2）→ SS1 重扫（最多 3 次）。没有它，数据不够只能报错结束。",
        "④ 12 个功能单元 = 12 个可独立开发、独立测试、独立替换的最小单位；分工与 RACI 直接建在它上面。",
    ]
    for k, t in enumerate(notes):
        d.text((56, ry + 44 + k * 32), t, font=F(17), fill=(60, 64, 67), anchor="la")

    img.save(os.path.join(OUT, "L1_logical_architecture.png"))
    print("L1 ok", img.size)


# ===========================================================================
def fig_l2():
    W, H = 1900, 1180
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title(d, "图 L2　子系统接口（内部块图）",
          "4 个子系统各带端口；5 条接口连接端口。红=信息主线，紫=人机回路，橙=数据质量回路")

    BW, BH = 460, 190
    pos = {
        "SS1": (120, 240), "SS2": (720, 240), "SS3": (1320, 240),
        "SS4": (720, 700),
    }
    info = {
        "SS1": ("SS1 影像扫描", ["out  影像流输出", "in   重扫指令输入"], BLUE),
        "SS2": ("SS2 数据分析计算", ["in   影像流输入", "out  重扫指令输出", "out  结果提交输出",
                                "in   选择输入", "out  打印投递输出"], RED),
        "SS3": ("SS3 模型输出与打印", ["in   打印投递输入"], ORANGE),
        "SS4": ("SS4 屏幕渲染", ["in   结果提交输入", "out  选择输出"], PURPLE),
    }
    for k, (x, y) in pos.items():
        name, ports, col = info[k]
        box(d, x, y, BW, BH, col[0], col[1], r=14, wid=3)
        d.rectangle([x, y, x + BW, y + 46], fill=col[1])
        d.text((x + BW / 2, y + 23), name, font=F(19, True), fill="white", anchor="mm")
        for j, p in enumerate(ports):
            d.text((x + 16, y + 60 + j * 26), p, font=F(14), fill=col[2], anchor="la")

    def poly(lab, pts, col):
        arrow(d, pts, col, 3, 13)
        d.text((pts[0][0], pts[0][1] - 26), lab, font=F(14, True), fill=col, anchor="la")

    poly("IF-1 影像流", [(580, 300), (716, 300)], (217, 48, 37))
    poly("IF-5 打印投递", [(1180, 340), (1316, 340)], (217, 48, 37))
    arrow(d, [(1000, 434), (1000, 696)], (132, 48, 206), 3, 13)
    d.text((1008, 540), "IF-3 结果提交", font=F(14, True), fill=(132, 48, 206), anchor="la")
    arrow(d, [(880, 696), (880, 434)], (132, 48, 206), 3, 13)
    d.text((700, 540), "IF-4 选择", font=F(14, True), fill=(132, 48, 206), anchor="la")
    arrow(d, [(820, 236), (820, 150), (480, 150), (480, 236)], (230, 124, 0), 3, 12)
    d.text((500, 118), "IF-2 重扫指令", font=F(14, True), fill=(230, 124, 0), anchor="la")

    ty = 940
    d.text((56, ty), "五条接口的物理约定", font=F(20, True), fill=(11, 46, 111), anchor="la")
    rows = [
        ("IF-1", "SS1→SS2", "实际图像 + 图像数据量", "NIfTI/DICOM，0.30mm；元数据 JSON", "采集完成后 2s 内"),
        ("IF-2", "SS2→SS1", "判定结论", "枚举 + 原因码 + 缺失区域提示", "立即；最多 3 次"),
        ("IF-3", "SS2→SS4", "图像与模型", "体数据 + 逐颗牙掩膜 + 元素清单 JSON", "完成 1s 内；共享内存"),
        ("IF-4", "SS4→SS2", "选择", "元素类型 + FDI 牙位 + 布尔表达式", "人确认后立即"),
        ("IF-5", "SS2→SS3", "图像与模型（子集）", "STL/PLY，单位 mm，1:1", "完成 1s 内；文件投递"),
    ]
    cols = [("编号", 100), ("方向", 150), ("载体", 300), ("数据形式", 620), ("时序约束", 560)]
    x = 56
    for lab, w in cols:
        d.text((x, ty + 44), lab, font=F(15, True), fill=(95, 99, 104), anchor="la")
        x += w
    for i, r in enumerate(rows):
        x = 56
        yy = ty + 76 + i * 30
        for j, (v, w) in enumerate(zip(r, [c[1] for c in cols])):
            d.text((x, yy), v, font=F(15), fill=(32, 33, 36), anchor="la")
            x += w

    img.save(os.path.join(OUT, "L2_subsystem_interfaces.png"))
    print("L2 ok", img.size)


# ===========================================================================
def fig_l3():
    W, H = 2400, 1420
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title(d, "图 L3　子系统活动图：20 个活动按子系统分泳道",
          "对应 v1 的用例图 + 各用例活动图合并；V01–V19 与 PDR 逐字一致，V20 为 CDR 新增")

    LANES = [
        ("患者", ["V01 张开口腔", "V05 关闭口腔"], "#FDF0E6", "#C4501A", "#7A320B"),
        ("SS1 影像扫描", ["V02 采集口内影像", "V03 传输影像至系统", "V04 校验影像完整性"], BLUE[0], BLUE[1], BLUE[2]),
        ("SS2 数据分析计算", ["V06 统计影像覆盖范围", "V07 判定数据是否充分", "V08 重采样与体素归一化"], RED[0], RED[1], RED[2]),
        ("SS2（续）", ["V09 拼接整体口腔影像", "V10 载入分割模型", "V11 推理输出元素掩膜"], RED[0], RED[1], RED[2]),
        ("SS2（续）", ["V12 后处理与冲突消解", "V15 解析选择条件", "V16 抽取目标元素网格"], RED[0], RED[1], RED[2]),
        ("SS4 屏幕渲染", ["V13 获取图像与模型", "V14 选择目标模型", "V20 人工修正掩膜"],
         PURPLE[0], PURPLE[1], PURPLE[2]),
        ("SS3 3D打印", ["V17 转换为可打印格式", "V18 校验封闭性与尺寸", "V19 输出至3D打印机"], ORANGE[0], ORANGE[1], ORANGE[2]),
    ]
    CW, CH, GAPX = 300, 116, 56
    y = 170
    for lane, acts, f1, oc, tc in LANES:
        d.rectangle([56, y, W - 56, y + CH], fill="#FAFAFA", outline=(224, 227, 231), width=2)
        d.rectangle([56, y, 360, y + CH], fill=f1, outline=oc, width=2)
        para(d, 58, y, 300, CH, lane, F(17, True), tc, lh=1.25, pad=4)
        n = len(acts)
        span = n * CW + (n - 1) * GAPX
        x = 400 + max(0, (W - 56 - 400 - span) // 2)
        for k, a in enumerate(acts):
            bx = x + k * (CW + GAPX)
            box(d, bx, y + 12, CW, CH - 30, f1, oc, r=10, wid=2, t=a, f=F(15, True), tf=tc)
            if k:
                arrow(d, [(bx - GAPX + 4, y + CH / 2 - 3), (bx - 6, y + CH / 2 - 3)], oc, 3, 12)
        y += CH + 10

    d.text((400, y + 8), "两条回路：IF-2 判定不充分 → 回到 V02 重扫（最多 3 次）；IF-4 V14 选择 → 进入 V15 解析",
           font=F(17, True), fill=(217, 48, 37), anchor="la")
    notes = [
        "① V05 关闭口腔在 V04 校验之后发生：患者采集完即可离场，后续全由系统完成——这是 1.4 自动化需求的运行依据。",
        "② V10 载入分割模型可与 V09 拼接并行：载入 235 MB 权重约 3–5 s，不依赖影像就绪，是效率需求 1.3 的现成优化点。",
        "③ 泳道边界就是子系统边界：SS2 占三段（V06–V12、V15–V16），因为它被 SS4 的人机回路打断——这是设计，不是错误。",
        "④ V13/V14 由技术人员执行，但呈现与交互能力由 SS4 提供，故归 SS4 泳道；",
        "   V20 人工修正掩膜是 CDR 新增活动（PDR 的 V01–V19 一字未改），其产物经 IF-4 回流 SS2 重算网格。",
    ]
    for k, t in enumerate(notes):
        d.text((400, y + 44 + k * 30), t, font=F(16), fill=(60, 64, 67), anchor="la")

    img.save(os.path.join(OUT, "L3_subsystem_activity.png"))
    print("L3 ok", img.size)


# ===========================================================================
def fig_l4():
    TOP0, GAPY0 = 180, 14
    need = sum(62 + len(r) * 52 + GAPY0 for _, r, _ in SSR)
    W, H = 1900, TOP0 + need + 40
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title(d, "图 L4　子系统需求：23 条按子系统分组（含 CDR 第二次收口新增 4 条）",
          "对应 v1 的需求图；每条需求都带可验证的指标，并指回系统需求（见 L5）")

    TOP = 180
    CX, GAPY = 70, 14
    y = TOP
    for grp, reqs, col in SSR:
        h = 62 + len(reqs) * 52
        d.rounded_rectangle([CX, y, CX + 820, y + h], radius=12, fill=col[0], outline=col[1], width=3)
        d.text((CX + 20, y + 16), grp, font=F(20, True), fill=col[2], anchor="la")
        d.text((CX + 780, y + 18), f"{len(reqs)} 条", font=F(15, True), fill=col[1], anchor="ra")
        for j, (code, name, metric) in enumerate(reqs):
            yy = y + 58 + j * 52
            d.text((CX + 24, yy), code, font=F(15, True), fill=col[1], anchor="la")
            d.text((CX + 130, yy), name, font=F(16, True), fill=(32, 33, 36), anchor="la")
            d.text((CX + 380, yy), metric, font=F(14), fill=(95, 99, 104), anchor="la")
        y += h + GAPY

    # 右侧：系统需求与覆盖数
    RX = CX + 880
    d.rounded_rectangle([RX, TOP, RX + 880, TOP + 150], radius=12, fill="#F8FBFF", outline="#1A73E8", width=2)
    d.text((RX + 20, TOP + 16), "追溯覆盖情况（→ 系统需求）", font=F(18, True), fill=(11, 46, 111), anchor="la")
    cnt = [sum(1 for k, v in TRACE.items() if i in v) for i in range(7)]
    cw = 860 / 7
    for i, rq in enumerate(SYSREQ):
        cx = RX + 20 + i * cw
        para(d, cx, TOP + 52, cw, 40, rq, F(13, True), (11, 46, 111), lh=1.2, pad=2)
        d.text((cx + cw / 2, TOP + 108), str(cnt[i]), font=F(24, True), fill=(217, 48, 37), anchor="mm")
    d.text((RX + 20, TOP + 170), "覆盖数：无空列（7 条系统需求全部 ≥1 条子系统需求承接）",
           font=F(16), fill=(60, 64, 67), anchor="la")

    d.text((RX + 20, TOP + 214), "两条最值得讲的结论", font=F(19, True), fill=(11, 46, 111), anchor="la")
    notes = [
        "① 2.1 尺寸需求只有 SSR-1.1 一格，且它是全系统唯一的硬件型需求——",
        "     验法是查规格书/量样机，不能靠软件测试。CDR 明确把它写成扫描子系统的边界条件。",
        "② 1.4 自动化被 5 条子系统需求共同承接，是全系统最分散的一条：",
        "     采集自动、判定自动、异常回退、选择解析、端到端无人值守——它是横切关注点，不是某个模块的 KPI。",
        "③ 1.5 分元素存储跨界两个子系统：SS2 负责存成独立文件，SS4 负责能单独看见和选中。",
        "     存得住 ≠ 看得见，两半都要做。",
        "④ 紫色框里带「GUI / 诊断参考 / 掩膜修正」的三条是 CDR 第二次收口新增——",
        "     原型收口为 GUI 后，医师侧的可用性第一次变成可验收的需求。",
    ]
    for k, t in enumerate(notes):
        d.text((RX + 20, TOP + 254 + k * 30), t, font=F(16), fill=(60, 64, 67), anchor="la")

    img.save(os.path.join(OUT, "L4_subsystem_requirements.png"))
    print("L4 ok", img.size)


# ===========================================================================
def fig_l5():
    CW, CH, LW, HDR, TITLE = 168, 34, 300, 120, 176
    NROW = sum(len(v) for _, v in L5_ORDER)
    W = 56 + LW + 7 * CW + 56
    H = TITLE + HDR + NROW * CH + 170
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title(d, "图 L5　子系统需求 × 系统需求 追溯矩阵（23 × 7，31 格）",
          "对应 v1 的通用矩阵；无空行（每条子系统需求都有系统需求来源）、无空列（每条系统需求都有承接）")

    gx, gy = 56 + LW, TITLE + HDR
    for j, rq in enumerate(SYSREQ):
        cx = gx + j * CW
        d.rectangle([cx + 1, TITLE + 8, cx + CW - 1, TITLE + HDR - 6],
                    fill="#E8F0FE", outline="#1A73E8", width=2)
        para(d, cx + 2, TITLE + 12, CW - 4, HDR - 24, rq, F(13, True), (11, 46, 111), lh=1.2, pad=2)

    idx = 0
    for grp, codes in L5_ORDER:
        for code in codes:
            name, col = L5_NAME[code]
            cy = gy + idx * CH
            d.rectangle([56, cy, gx, cy + CH], fill=col[0], outline=(224, 227, 231), width=1)
            d.text((64, cy + CH / 2), code, font=F(13, True), fill=col[1], anchor="lm")
            d.text((148, cy + CH / 2), name, font=F(12, True), fill=(32, 33, 36), anchor="lm")
            for j in range(7):
                cx = gx + j * CW
                d.rectangle([cx, cy, cx + CW, cy + CH], fill="white", outline=(224, 227, 231), width=1)
                if j in TRACE[code]:
                    d.ellipse([cx + CW / 2 - 12, cy + CH / 2 - 12, cx + CW / 2 + 12, cy + CH / 2 + 12],
                              fill=(26, 115, 232))
            idx += 1

    cy = gy + NROW * CH
    d.rectangle([56, cy, gx, cy + 40], fill="#E8F0FE", outline="#1A73E8", width=2)
    d.text((56 + LW / 2, cy + 20), "覆盖数（每列）", font=F(14, True), fill=(11, 46, 111), anchor="mm")
    cnt = [sum(1 for k, v in TRACE.items() if i in v) for i in range(7)]
    for j in range(7):
        cx = gx + j * CW
        d.rectangle([cx, cy, cx + CW, cy + 40], fill="#F8FBFF", outline=(224, 227, 231), width=1)
        d.text((cx + CW / 2, cy + 20), str(cnt[j]), font=F(17, True),
               fill=(217, 48, 37) if cnt[j] >= 4 else (32, 33, 36), anchor="mm")

    ny = cy + 70
    d.text((56, ny), "读图：2.1 尺寸只有 1 格（硬件型，不可软件验证）；1.4 自动化 7 格、1.5 分元素存储 7 格——"
                     "两条都是跨子系统的横切关注点",
           font=F(16), fill=(60, 64, 67), anchor="la")
    d.text((56, ny + 30), "格子总数 31，平均每列 4.4 条子系统需求承接；23 条子系统需求（含收口新增 4 条）全部至少有一格。",
           font=F(16), fill=(60, 64, 67), anchor="la")
    d.text((56, ny + 60), "SSR-2.9 / 4.4 / 4.5 / 4.6 是原型收口为 GUI 后新增的四条——医师侧可用性第一次变成可验收需求。",
           font=F(16, True), fill=(132, 48, 206), anchor="la")

    img.save(os.path.join(OUT, "L5_requirements_traceability_matrix.png"))
    print("L5 ok", img.size)


# ===========================================================================
def fig_p1():
    W, H = 2000, 1120
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title(d, "图 P1　物理架构：硬件 / 软件 / AI 算法 / 操作人员",
          "12 个功能单元逐一落到承载形式；FU2.3 是唯一承载 AI 算法的单元，FU3.2 必须是确定性代码")

    COLS = [
        ("硬件", GREEN, ["HW_口内扫描仪  ← FU1.1", "HW_计算工作站   ← SS2 运行环境",
                       "HW_3D打印机    ← FU3.3", "HW_显示器      ← SS4 运行环境",
                       "HW_三维扫描仪  ← 仅用于 SSR-3.3 验证"]),
        ("软件", BLUE, ["SW_影像标准化与校验 ← FU1.2 / FU1.3", "SW_判定与预处理流水线 ← FU2.1 / FU2.2",
                      "SW_提取与落盘        ← FU2.4", "SW_打印链路          ← FU3.1 / FU3.2",
                      "SW_渲染与交互        ← FU4.1 / FU4.2"]),
        ("AI 算法", RED, ["AI_nnUNet分割器 ← FU2.3", "", "· nnU-Net v2.8.1 / PyTorch 2.11",
                       "· coarse 5 类（已训练）", "· fine 36 类（CDR 内训练）"]),
        ("操作人员", PURPLE, ["ACTOR_患者     ← V01 / V05", "ACTOR_技术人员 ← V13 / V14",
                         "", "· 纯物理配合，无数据接口", "· 在 SS4 界面操作"]),
    ]
    BW, GAP, TOP = 440, 36, 190
    x0 = (W - (4 * BW + 3 * GAP)) / 2
    for i, (grp, col, items) in enumerate(COLS):
        cx = x0 + i * (BW + GAP)
        d.rounded_rectangle([cx, TOP, cx + BW, TOP + 430], radius=14, fill="#FFFFFF", outline=col[1], width=3)
        d.rectangle([cx, TOP, cx + BW, TOP + 52], fill=col[1])
        d.text((cx + BW / 2, TOP + 26), grp, font=F(21, True), fill="white", anchor="mm")
        yy = TOP + 68
        for it in items:
            if not it:
                yy += 8
                continue
            if it.startswith("·"):
                d.text((cx + 20, yy), it, font=F(14), fill=(95, 99, 104), anchor="la")
                yy += 28
            else:
                d.rounded_rectangle([cx + 14, yy, cx + BW - 14, yy + 52], radius=8,
                                    fill=col[0], outline=col[1], width=2)
                para(d, cx + 16, yy, BW - 32, 52, it, F(14, True), col[2], lh=1.2, pad=2)
                yy += 60

    ry = TOP + 470
    d.text((56, ry), "四条设计纪律", font=F(20, True), fill=(11, 46, 111), anchor="la")
    notes = [
        "① AI 算法只放在\"输不准也有人确认\"的位置：分割结果必然要人看（SS4），所以可以是 AI；",
        "     \"能不能打印\"这种不能出错的判断（FU3.2 水密性）必须是确定性代码，绝不交给模型。",
        "② 硬件类功能单元（FU1.1 / FU3.3）我们不开发，但要负责选型、接口适配与验收——工作量集中在集成测试。",
        "③ 最紧的资源是显存：coarse 已用 7557/8151 MiB，fine 36 类输出通道更多，需降 patch 或降采样到 0.20 mm。",
        "④ 患者不进入数据流（只有时序前置约束）；技术人员的\"人的判断\"经 IF-4 变成结构化选择条件。",
    ]
    for k, t in enumerate(notes):
        d.text((56, ry + 44 + k * 32), t, font=F(17), fill=(60, 64, 67), anchor="la")

    img.save(os.path.join(OUT, "P1_physical_architecture.png"))
    print("P1 ok", img.size)


# ===========================================================================
def fig_p2():
    W, H = 2000, 1080
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title(d, "图 P2　原型分工：8 个模块 / 4 人负载（第二次收口后）",
          "关键路径：云上 fine 模型 → P3 进程内封装 → P7 逐颗着色。三步串行且只有一人能做，故李霁早 40%")

    PEOPLE = [
        ("李霁早", 40, ["P3 推理服务封装", "P4 元素提取", "云 GPU 训练 + 评测", "集成与端到端"], RED),
        ("陈怡臻", 26, ["P7 结果呈现", "P8 交互与流程", "（GUI 本体，主交付面）"], PURPLE),
        ("金梓冀", 16, ["P1 导入适配", "P6 导出与校验", "后端串联"], BLUE),
        ("郑东旭", 18, ["P2 预处理", "P5 诊断参考计算", "P3 独立测试"], GREEN),
    ]
    BW, GAP, TOP = 440, 36, 190
    x0 = (W - (4 * BW + 3 * GAP)) / 2
    for i, (name, load, tasks, col) in enumerate(PEOPLE):
        cx = x0 + i * (BW + GAP)
        d.rounded_rectangle([cx, TOP, cx + BW, TOP + 400], radius=14, fill="#FFFFFF", outline=col[1], width=3)
        d.rectangle([cx, TOP, cx + BW, TOP + 60], fill=col[1])
        d.text((cx + 20, TOP + 30), name, font=F(21, True), fill="white", anchor="lm")
        d.text((cx + BW - 20, TOP + 30), f"{load}%", font=F(21, True), fill="white", anchor="rm")
        # 负载条
        d.rectangle([cx + 16, TOP + 76, cx + BW - 16, TOP + 92], fill="#EEF1F4")
        d.rectangle([cx + 16, TOP + 76, cx + 16 + (BW - 32) * load / 100, TOP + 92], fill=col[1])
        yy = TOP + 112
        for t in tasks:
            d.text((cx + 20, yy), "· " + t, font=F(15), fill=(32, 33, 36), anchor="la")
            yy += 32
        d.text((cx + 20, TOP + 360), f"{len(tasks)} 项", font=F(14, True), fill=col[1], anchor="la")

    # 时间轴
    TY = TOP + 450
    d.text((56, TY), "原型试制阶段里程碑（12-14 → 12-25）", font=F(20, True), fill=(11, 46, 111), anchor="la")
    MS = [("12-14", "目标收口"), ("12-15", "逻辑架构"), ("12-16", "子系统需求"), ("12-17", "物理架构"),
          ("12-18", "fine 模型 ★"), ("12-19", "文档定稿"), ("12-20", "CDR 提交"), ("12-23", "原型联调"), ("12-25", "原型定版")]
    tw = (W - 112) / (len(MS) - 1)
    ymid = TY + 150
    d.line([(56, ymid), (W - 56, ymid)], fill=(200, 205, 211), width=4)
    for i, (dt, ev) in enumerate(MS):
        cx = 56 + i * tw
        crit = "★" in ev
        r = 12 if crit else 8
        d.ellipse([cx - r, ymid - r, cx + r, ymid + r],
                  fill=(217, 48, 37) if crit else (26, 115, 232), outline="white", width=2)
        d.text((cx, ymid - 34), dt, font=F(15, True), fill=(32, 33, 36), anchor="mm")
        para(d, cx - tw / 2 + 4, ymid + 18, tw - 8, 44, ev, F(14, True) if crit else F(14),
             (217, 48, 37) if crit else (60, 64, 67), lh=1.2, pad=2)

    d.text((56, TY + 250), "风险与预留调整点：fine 达不到 0.85 → 合并类 + 连通域逐颗裁剪（改报\"可独立选取 28 颗\"）；"
                           "显存不足 → 降 patch 或租云 GPU；李霁早超载 → FU2.4 移交郑东旭。",
           font=F(16), fill=(60, 64, 67), anchor="la")

    img.save(os.path.join(OUT, "P2_wbs_and_roles.png"))
    print("P2 ok", img.size)


def fig_g1():
    W, H = 1900, 1120
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title(d, "图 G1　GUI 原型架构：P1–P8",
          "交付主链：导入 → 预处理 → 分割 → 选择/修正 → 测量与导出")

    layers = [
        (145, "界面层", [
            ("P7 结果呈现", "三视图切片 · 3D · 分元素显隐", PURPLE),
            ("P8 交互与流程", "元素树 · 牙位选择 · 修正/撤销", PURPLE),
        ]),
        (340, "应用服务层", [
            ("异步任务与流程控制", "进度回调 · 取消 · 错误提示", BLUE),
        ]),
        (535, "算法与数据层", [
            ("P1 导入", "DICOM / NIfTI", BLUE),
            ("P2 预处理", "校验 · 重采样 · 归一化", GREEN),
            ("P3 推理", "nnU-Net · 标签数组", RED),
            ("P4 提取", "FDI · 分元素落盘", ORANGE),
            ("P5 测量", "几何参考 · 质量自检", GREEN),
            ("P6 导出", "STL / PLY · 网格校验", ORANGE),
        ]),
        (790, "模型资产层", [
            ("coarse 五类模型", "已有；用于首轮集成", RED),
            ("fine 逐颗牙模型", "待云训练与留出集评测", ORANGE),
        ]),
    ]

    for y, label, cards in layers:
        d.rounded_rectangle([72, y, 1828, y + 145], radius=16, fill="#F8F9FA",
                            outline="#DADCE0", width=2)
        d.text((96, y + 18), label, font=F(19, True), fill=(60, 64, 67), anchor="la")
        n = len(cards)
        gap = 18
        left, right = 260, 1800
        bw = (right - left - gap * (n - 1)) / n
        for i, (name, detail, col) in enumerate(cards):
            x = left + i * (bw + gap)
            d.rounded_rectangle([x, y + 28, x + bw, y + 122], radius=12,
                                fill=col[0], outline=col[1], width=3)
            d.text((x + bw / 2, y + 59), name, font=F(17, True),
                   fill=col[2], anchor="mm")
            para(d, x + 8, y + 70, bw - 16, 44, detail, F(13),
                 (60, 64, 67), lh=1.15, pad=2)

    for x in (560, 1340):
        arrow(d, [(x, 294), (x, 332)], BLUE[1], w=3, s=10)
        arrow(d, [(x, 489), (x, 527)], BLUE[1], w=3, s=10)
        arrow(d, [(x, 684), (x, 782)], BLUE[1], w=3, s=10)

    d.text((96, 1000),
           "注：fine 模型未验证前，GUI 使用 coarse 模型联调；上颌骨与牙槽管仅可视化，不承诺精度。",
           font=F(17), fill=(95, 99, 104), anchor="la")
    img.save(os.path.join(OUT, "G1_prototype_architecture.png"))
    print("G1 ok", img.size)


if __name__ == "__main__":
    fig_l1()
    fig_l2()
    fig_l3()
    fig_l4()
    fig_l5()
    fig_p1()
    fig_p2()
    fig_g1()
