# 上颌骨精度提升：分割训练数据来源调研

> 上游交接见工作区外的项目交接说明（本地未入库资料，不在仓库内建链）。
> 调研时间 2026-12-15。所有数字标注了来源；**未经本项目实测的第三方数字一律标"论文自述"**。
> 目标：解决实测里唯一一个"因病退出承诺"的短板 —— 上颌骨 Dice **0.5947** / HD95 65.48 mm。

---

## 0. 结论速览

| 方案 | 数据量 | 上颌骨 GT 增量 | 成本 | 判断 |
|---|---|---|---|---|
| **① DentVoxel**（figshare，8.4 GB） | 100 例 CBCT | **+100 例（100% 覆盖）** | 下载 8.4 GB，预处理约 1 h | **首选**。唯一明确保证视野覆盖上颌骨的公开集 |
| **② 用 DentalSegmentator 当教师做伪标签**（Zenodo，219 MB） | 自家 295 例无标注数据 | 视交叉验证结果 | 只需下载 219 MB + 跑推理 | **今天就能做**，零新数据成本 |
| **③ ToothFairy3**（需注册，CC BY-NC-SA） | 527 例（与 TF2 重叠 475 例，全新仅 52 例） | 增量小（见 §3.2） | 注册 + 约 15 GB | 做，但**别指望它一个人解决上颌** |
| ④ NasalSeg（Zenodo，214 MB） | 130 例 CT | 上颌**窦**，不是上颌骨 | 小 | 只作辅助，不改承诺 |

**推荐路径**：②（伪标签，先验代价最低）→ ①（DentVoxel 加 100 例真 GT）→ ③（同门升级，顺手做）。
**只有**在合成验证集上上颌骨 Dice ≥ 0.85 且 HD95 ≤ 10 mm、且有 GT 的验证例 ≥ 30 例时，才把上颌骨从"仅可视化"升级为"承诺"（§6 验收门）。

---

## 1. 先把病因钉死：是数据覆盖，不是算法容量

### 1.1 本项目实测（可复现）

用 `assignment1\training_workspace\00_scripts\15_maxilla_coverage.py` 逐例扫 `Dataset112_ToothFairy2\labelsTr`（469 例）：

| 子集（文件名前缀） | 例数 | 含上颌骨 label 33 | 占比 |
|---|---|---|---|
| **P**（下颌视野） | 417 | 124 | **29.7%** |
| **F**（大视野） | 52 | 50 | **96.2%** |
| 合计 | 469 | **174** | **37.1%** |

> 补充事实：ToothFairy2 一共 63 例 F 类，其中 52 例有影像、11 例无影像（所以可用例是 469 而不是 480）。

### 1.2 第三方独立印证（两篇论文都指着同一个问题）

- **DentVoxel 论文**（Sci Data 2026）原文：ToothFairy2 "Among the 480 scans, **only 63 were acquired with a larger FOV** that covers part or all of the maxillary dentition …, while the remaining cases include only the mandibular region."
  → 63/480 与我们数出来的 63 例 F 类**完全对上**，交叉验证通过。
- **ToothFairy3 论文**（MICCAI 2026）原文：现有公开基准 "**restrict the field-of-view to the lower jaw, thereby underrepresenting upper-jaw (maxillary) structures**"；实验结论是 "training on ToothFairy3 consistently yields better performance … **with the largest gains concentrated in maxillary structures**"。

### 1.3 一个被忽略的连带问题

我们的留出集 70 例里，**只有 23 例有上颌骨 GT**。所以 0.5947 本身置信区间就很宽 —— 加数据同时也在救**评价本身**，不只是救模型。

**结论**：这是"没拍到 / 没标"，不是"网络不够大"。加数据的收益远高于改结构（nnU-Net 自配置，patch `[80,160,192]`、batch 2 已是 8 GB 显存下的极限）。

---

## 2. 本次调研怎么做的（可复查）

- Zenodo REST API（8 组关键词，419 条候选，本地按 dental/cbct/maxilla 等词过滤）
- **DataCite API**（覆盖 Zenodo / figshare / Harvard Dataverse / Dryad / OSF）——DentVoxel 就是这样捞出来的
- Grand Challenge 挑战站 + 作者所在实验室数据站（`ditto.ing.unimore.it`）
- Europe PMC 全文检索（拿到 3 篇综述/数据论文的全文 XML）
- figshare / Zenodo 单条记录 API（拿许可、文件大小、文件清单）
- 综述：《The Fundamental Necessities of Comprehensive Dental Repositories…》Int Endod J 2027（PMC13863065）里的一张"公开牙科数据集清单"，是目前最全的一张表 —— 本文件 §4 的"查过但不解决上颌"主要靠它排除

证据文件已留档：`references_maxilla_data_sources\`（TF3 论文 PDF、DentVoxel 正文、DentalSegmentator 预印本、综述 XML）。

---

## 3. 值得动手的四个来源

### 3.1 DentVoxel —— 唯一 100% 覆盖上颌骨的公开集（首选）

| 项 | 内容 |
|---|---|
| 论文 | *A dental cone-beam computed tomography dataset with instance-level annotations of 38 anatomical structures*, Scientific Data (2026), DOI [10.1038/s41597-026-08868-8](https://doi.org/10.1038/s41597-026-08868-8)（Open access） |
| 数据 | figshare DOI [10.6084/m9.figshare.31239889](https://doi.org/10.6084/m9.figshare.31239889)（v4，2026-11-10），单文件 `DentVoxel_Dataset.zip` **8391.67 MB** |
| 规模 | **100 例** CBCT，NIfTI（影像 + 标签） |
| 标签 | **38 个实例**：**上颌骨**、下颌骨、双侧上颌窦、双侧下颌管 + **32 颗按 FDI 编号的单牙** |
| 采集 | 南京鼓楼医院口腔科 2019-06～2024-05；**同一台** NewTom Giano（CEFLA S.C.）；固定 FOV **13 cm × 10 cm** |
| 纳入标准 | 明确写了 "**CBCT scan FOV must completely cover the maxillary and mandibular structures**" ← 这就是我们要的那句话 |
| 许可 | ⚠️ figshare API 的 license 字段为空，**下载前需人工在页面确认**（论文是 Open access，预期 CC BY） |

**能带来什么**：上颌骨有 GT 的例数 **174 → 274（+57%）**；同时补 100 例**另一台机型、另一人群**的上下颌骨 + 单牙，对域泛化也有好处。

**风险 / 待验**：
- 单机型、单中心、固定 13×10 cm 视野（体积比 TF2 大视野例小）
- **标签语义未知**：DentVoxel 的"上颌骨"是否包含上颌窦骨壁 / 牙槽突 / 腭板？必须拿 TF2 的 174 例 GT 做语义比对（见 §5 验收门 1）
- 8.4 GB zip 解包后约 20 GB；预处理到 0.3 mm + b2nd 约 90 MB/例 → 再占 ~9 GB。C: 剩 146 GB、D: 剩 340 GB，**放得下**

### 3.2 ToothFairy3 —— 同门升级，但新增的上颌没想象中多

| 项 | 内容 |
|---|---|
| 挑战站 | <https://toothfairy3.grand-challenge.org/dataset/>（**CC BY-NC-SA**，下载需注册/登录） |
| 数据站 | <https://ditto.ing.unimore.it/toothfairy3> |
| 论文 | *ToothFairy3: Scaling CBCT Maxillofacial Segmentation to 77 Classes with U-Mamba2*（MICCAI 2026），PDF <https://federicobolelli.it/media/publications/pdfs/2026MICCAI_TF3.pdf> |
| 规模 | **527 例**有标签（v02；v01 为 532，删掉 5 例重复扫描 P120/P121/P262/P263/P378）；论文口径 582 例 = 532 公开 + 50 私有测试 |
| 类别 | **77 类**：上下颌骨（jaws）、下颌管、上颌窦、咽部、冠/桥、种植体、上下颌单牙（含智齿）、左右切牙管、舌侧管、**32 颗牙髓腔**（另有 S0048 的多生牙及其牙髓 60/160） |
| 格式 | NIfTI，0.3 mm 各向同性，HU（与 TF2 同口径 → **可直接复用我们的预处理链**） |
| 组成 | **Set A**（前缀 `P`）412 例、**Set B**（前缀 `F`）63 例、**Set C**（前缀 `S`）52 例 |
| v02 改进 | 图像重定向（LAS，origin (0,0,0)）、左右标签名修正、6 例牙位修正、"**Improved annotations from ToothFairy2**" |

**关键判断（别高估）**：Set A / Set B 与 ToothFairy2 **重叠**，真正全新的只有 Set C 的 **52 例**，而官方描述 Set C 的视野 "similar to that of Set A"（即与 TF2 的下颌视野类似）→ **新增 52 例未必带来很多上颌**。上颌的真正收益来自两处：① Set B 63 例视野更宽（含完整上牙段）；② "improved annotations" 可能给部分 P 类补上上颌。
→ 所以**下载后第一件事**就是跑 `15_maxilla_coverage.py`（改一下目录指到 TF3），用数字说话，别信推测。

**许可注意**：CC BY-NC-SA（非商业 + 相同方式共享）。课程作业属非商业，可用；但**衍生数据/模型需同许可**，写报告时把这条写清楚。

### 3.3 DentalSegmentator —— 不下载数据也能补上颌：把模型当"教师"

| 项 | 内容 |
|---|---|
| 论文 | Dot G. et al., *DentalSegmentator: robust open source deep learning-based CT and CBCT image segmentation*, J Dentistry 2024, DOI [10.1016/j.jdent.2024.105130](https://doi.org/10.1016/j.jdent.2024.105130) |
| 类别 | **5 类**：upper skull（≈上颌骨/上颅）、mandible、upper teeth、lower teeth、mandibular canal |
| 训练数据 | **470 例** CT & CBCT（回顾性），5 种 CBCT 机型（Vatech Smart Plus 25、Carestream CS9300 29、Dentium …），中位体素 0.16 mm³，视野从全颅到局部 |
| 权重 | Zenodo [10829675](https://zenodo.org/records/10829675)，**CC BY 4.0**，`Dataset112_DentalSegmentator_v100.zip` **219.10 MB**（nnU-Net v2.2 结果目录，我们的 nnU-Net 2.8.1 可直接加载） |
| 3D Slicer 插件 | <https://github.com/gaudot/SlicerDentalSegmentator> |
| 论文自述失败模式 | "under-segmentations of thin bony parts (**resulting in holes in the maxilla** or mandible inferior border)" ← 与我们的 HD95 65 mm 同源，说明它也不是万能，但足够当教师 |

**为什么它值钱**：它是在**470 例、上颌骨明确标注**的数据上训出来的开源模型，而我们的瓶颈正是"上颌骨只有 174 例 GT"。
用法两条：
1. **伪标签（pseudo-labeling）**：对我们那 295 例"没有上颌骨标注"的 TF2 病例跑一遍，把预测当 GT 补进训练集 → 上颌骨训练例数理论上可达 469（+169%）。这是 STS/STSR 那类半监督挑战的标准做法。
2. **对照 / 兜底**：直接拿它的上颌骨输出与我们模型比对，用差异做质量自检分（P5 诊断参考可用）。

**必须先做的验证（决定它能不能当教师）**：在 174 例有 GT 的病例上，算 DentalSegmentator 上颌 × TF2 上颌 GT 的 Dice / HD95。
- ≥ 0.90：语义基本一致 → 伪标签可直接用
- 0.80–0.90：需要做形态学/标签语义转换（例如它把上颌窦壁算进来）
- < 0.80：**不能当教师**，只能当参考

**伪标签的一个陷阱**：那 295 例里有些是**视野根本没覆盖上颌**（P 类下颌视野）。对这些例强行标上颌 = 教模型"这里没有上颌"，是反向污染。
→ **必须用视野门控**：只有当影像上部出现上颌窦空气腔 / 上牙冠时才接受伪标签，否则记为"该类缺失"。这是本次调研最容易被忽略的一条。

### 3.4 NasalSeg —— 只解决"上颌窦"，顺带提一下

Zenodo [13893419](https://zenodo.org/records/13893419)（CC BY 4.0，**213.63 MB**），**130 例 CT**，5 类：左/右鼻腔、鼻咽、**左/右上颌窦**。
上颌窦不是上颌骨，但**上颌窦底 = 上颌骨窦底**，是上颌骨边界最难的那一部分。可用于：① 训练时把"上颌窦"当辅助类；② 给方案③做域随机化时的对照。
**价值有限，排最后。**

---

## 4. 查过但不解决上颌骨（避免重复劳动）

| 数据源 | 规模 / 内容 | 为什么不用 |
|---|---|---|
| **STS-Tooth**（Zenodo 10597292，CC BY 4.0，**29.64 GB**，15 卷 zip） | STS-2D-Tooth 4000 图/900 mask + STS-3D-Tooth 148,400 未标注扫描/8,800 mask | 只有**牙齿**（+牙髓），无颌骨 |
| **STS 2026 / STSR 2025**（Zenodo 19732810，挑战说明 PDF） | 半监督牙齿 + 牙髓 + CBCT-IOS 配准 | 同上，无颌骨 |
| **ToothSeg 权重**（Zenodo 14893540，CC BY 4.0，3.49 GB） | 在 ToothFairy2 上训练的单牙实例分割 + 牙位编号 | 帮"逐颗牙"，不帮上颌骨 |
| **PMCanalSeg**（Sci Data 2026，DOI 10.1038/s41597-026-06620-w；数据 Harvard Dataverse DOI 10.7910/DVN/RTIGTP） | **191 例** CBCT，翼腭管 + 下颌管；CC BY-NC-ND 4.0 | 只有**管道**，没有上颌骨主体（对我们的牙槽管类反而有一点用，但牙槽管当前不承诺） |
| **Pulpy3D**（TF3 论文引用） | 423 个 mask，19 类牙髓结构 | 牙髓 |
| **CTooth / CTooth+** | 22 例全标注 + 146 例未标注 | 只有牙齿；量也小 |
| **PhysioNet Multimodal Dental Dataset** | 329 例 CBCT + 8 全景 + 188 根尖片 | 3D 侧**没有分割标签**（279 人工标注只用于生成 2D 投影） |
| **MMDental** | 660 例 CBCT + 病历/随访 | 据综述列为"raw CBCT 来源"，无 3D 分割标签 |
| **下颌管 CBCT 数据集**（Zenodo 6822279） | 记录里只有论文 PDF | 只有下颌管，且数据不在该记录内 |

> 一句话：**整个公开领域里，明确标注"上颌骨"且规模过百的 CBCT 数据集，目前就是 ToothFairy2/3 + DentVoxel 三家。** 这也说明我们"上颌骨退出承诺"的判断在当时的数据条件下是唯一诚实选择；现在 DentVoxel 出现，才第一次有翻盘的可能。

---

## 5. 三条技术路线（含预算）

### 路线 ①（零新数据，今天就能跑）：教师伪标签 + 重采样

1. 下 219 MB 权重 → 装到 nnU-Net results 目录
2. 在 **174 例有 GT** 上跑交叉验证，得 Dice/HD95（判据见 §3.3）
3. 通过则对 **295 例无上颌标注**病例做推理 → **视野门控** → 写成伪标签
4. 重训粗粒度 6 类模型（数据 469 例不变，但上颌骨监督信号从 174 → ~469）
5. 复评 70 例留出集（**只在那 23 例有 GT 的例上算上颌骨**，口径不变）

耗时：本地 8 GB 卡跑 295 例推理 ≈ 295 × 40 s ≈ **3.3 h**（可放夜间）；重训 ≈ **2.2 h**（已有实测：51 epoch × 152.6 s）。
风险：伪标签会把教师的错误固化。缓解：只接受置信度高的、并用 GT 子集持续监控。

### 路线 ②（+100 例真 GT）：并 DentVoxel

1. 下 8.4 GB zip（**建议放 D:**，340 GB 空闲）
2. 转换：38 实例标签 → 我们的 6 类粗粒度（牙齿合并/上颌骨/下颌骨/左右牙槽管/背景）；DentVoxel 没有牙槽管 → 那两列**只能标"缺失"**（不能让它们变背景！否则模型学歪）
3. 重采样到 0.3 mm，按现有 `04_make_coarse_dataset.py` + `05_preprocess.py` 走
4. 重划 split：训练 329 + 100 = 429；**验证集必须保证上颌骨 GT ≥ 30 例**（建议把 DentVoxel 按 8:2 分，或整批进 train、只从 TF2 的 63 例 F 类里凑验证）
5. 训练：**别按"数据变多 epoch 就变慢"算** —— nnU-Net 的 epoch 边界由 `num_iterations_per_epoch=40` 固定，单 epoch 仍是 ~152.6 s。数据多了要么加 epoch 数要么加 iteration，否则 100 例新数据根本没被看几遍。同等 51 epoch 仍是 **≈2.2 h**（24 GB 云卡约 1 h）；要真正吃进 429 例，epoch 数应同比例提到 ~66（≈2.9 h）
6. 复评，与旧结果做**同口径对比**（同一批留出例、同一指标脚本）

### 路线 ③（同门升级）：ToothFairy3

1. 注册 GC 账号，同意 CC BY-NC-SA，约 15 GB
2. 先跑 `15_maxilla_coverage.py` 看**到底多少例有上颌骨**、多少例是新的
3. 若增量 < 20 例 → 只取 Set C 的 52 例 + Set B 的改进标注，**别整包替换**（避免把已验证的 469 例基线搅乱）
4. 注意 v02 把图像重定向到 LAS/origin 0 → 我们 `12_infer.py` 里的 origin/spacing 假设要复查（**踩坑 #18 同类风险**）

### 组合建议
② 为主线（真 GT 最硬），① 叠加（把 469 例的监督密度拉满），③ 顺手（若注册顺利）。
三者合起来，上颌骨有监督例数上限 ≈ **469（TF2）+ 100（DentVoxel）+ ~50–100（TF3 新增）≈ 620 例**，是现在 174 例的 **3.5 倍**。

---

## 6. 合入前的六道验收门（每道都要过，别跳）

| # | 验收门 | 判据 | 不过怎么办 |
|---|---|---|---|
| 1 | **标签语义对齐** | DentVoxel/TF3/DentalSegmentator 的"上颌骨"是否含窦壁、牙槽突、腭板；抽样 5 例叠图确认 | 写显式映射脚本，映射规则进 `label_mapping.json` |
| 2 | **几何一致性** | spacing / origin / direction 与 TF2 一致；统一重采样 0.3 mm；HU 范围同口径 | 复用踩坑 #18 的坐标修正（verts 反轴 + origin + pad） |
| 3 | **教师可信度** | DentalSegmentator 在 174 例 GT 上 Dice ≥ 0.90 才准发伪标签 | 降级为只做对照，不发伪标签 |
| 4 | **验证集重构** | 留出集里**上颌骨 GT ≥ 30 例** | 重划 split，并重跑基线（旧 0.5947 标注"口径不同，不可直接比"） |
| 5 | **指标口径不变** | Dice/HD95 只在有 GT 的类上算；合并前后用同一个 `09_evaluate.py` | 不改脚本，改数据 |
| 6 | **来源可追溯** | 报告与界面的"数据来源"要写清每份数据的出处 + 许可 | 写进 `13_数据流程说明.md` 的数据源表 |

**唯一允许升级承诺的条件**（写死）：上颌骨 Dice **≥ 0.85**、HD95 **≤ 10 mm**、有 GT 的验证例 **≥ 30**。
达不到就继续写"仅可视化，精度未承诺" —— **红线不变**（CDR `00` §2.2 / `08` §…）。

---

## 7. 红线与风险（不会因换数据而放宽）

1. **诊断结论红线不变**：换数据只提精度，不做病变识别、不做治疗建议、不做牙槽管风险评级。
2. **许可合规**：TF3 = CC BY-NC-SA（衍生同许可）；DentVoxel 许可**待确认**；NasalSeg / DentalSegmentator 权重 = CC BY 4.0；PMCanalSeg = CC BY-NC-ND。**写进报告的"数据来源与许可"小节**，别只写在代码注释里。
3. **域偏移**：DentVoxel 是单机型单中心（NewTom Giano，南京）；用它的收益要靠在 TF2 留出集上验证，而不是在 DentVoxel 自己身上验证。
4. **不能用新数据"垫"指标**：如果验证集里混进同一来源的病例，数字会虚高。**同源病例必须同集**（train/val 别跨集泄漏）。
5. **8 GB 显存不变**：加数据只增加**时间**不增加显存（patch/batch 已被 plans 固定）。若云卡是 24 GB，可考虑把 batch 2 → 4（需重跑 `06_patch_plans.py`，且**这是新实验，不许和旧结果混着报**）。
6. **别自己造 GT**：伪标签必须打标 `source=pseudo`，永远与人工 GT 分列统计。报告里出现"人工标注"四个字时，必须真的是人工。

---

## 8. 需要人类拍板的三件事

| # | 问题 | 我的建议 |
|---|---|---|
| 1 | 现在就去注册 ToothFairy3（需邮箱 + 同意 CC BY-NC-SA，约 15 GB）？ | 先注册，**下载前先看论文/挑战页的类别统计**；不急 |
| 2 | 现在下 DentVoxel（8.4 GB + 20 GB 解包 + 9 GB 预处理）？ | **建议下，放 D:**（剩 340 GB）。这是唯一能实质改变上颌骨结论的数据 |
| 3 | 允不允许"上颌骨升级为承诺"？条件是什么？ | 允许，但**写死条件**：Dice ≥ 0.85、HD95 ≤ 10 mm、验证例 ≥ 30。达不到就维持"仅可视化" |

---

## 9. 参考链接（本文件所有出处的原文）

**数据 / 模型**
- DentVoxel 数据（figshare）：<https://doi.org/10.6084/m9.figshare.31239889>
- DentVoxel 论文：<https://doi.org/10.1038/s41597-026-08868-8>
- ToothFairy3 挑战站：<https://toothfairy3.grand-challenge.org/dataset/>
- ToothFairy3 数据站（UniModena DITTO）：<https://ditto.ing.unimore.it/toothfairy3>
- ToothFairy3 论文（MICCAI 2026）：<https://federicobolelli.it/media/publications/pdfs/2026MICCAI_TF3.pdf>
- DentalSegmentator 权重（Zenodo，CC BY 4.0）：<https://zenodo.org/records/10829675>
- DentalSegmentator 插件：<https://github.com/gaudot/SlicerDentalSegmentator>
- DentalSegmentator 预印本：<https://www.medrxiv.org/content/10.1101/2024.03.18.24304458>
- NasalSeg（Zenodo，CC BY 4.0）：<https://zenodo.org/records/13893419>
- PMCanalSeg 数据（Harvard Dataverse）：<https://doi.org/10.7910/DVN/RTIGTP>
- STS-Tooth（Zenodo，CC BY 4.0）：<https://zenodo.org/records/10597292>
- ToothSeg 权重（Zenodo，CC BY 4.0）：<https://zenodo.org/records/14893540>

**论文 / 综述**
- ToothFairy2 挑战论文：Medical Image Analysis, DOI 10.1016/j.media.2026.104095
- 牙科公开数据集综述（Int Endod J 2027，PMC13863065）：<https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13863065/fullTextXML>

**证据留档**
- `references_maxilla_data_sources\`：TF3 论文 PDF、DentVoxel 正文（HTML 转文本）、DentalSegmentator 预印本 PDF、牙科数据集综述 XML

---

## 10. 一句话交接

> 上颌骨 0.595 的根因是 **174/469（37%）的 GT 覆盖**，已用两篇独立论文交叉印证；公开领域里能改这件事的只有 **DentVoxel（+100 例，100% 覆盖）** 和 **DentalSegmentator 教师伪标签（0 新数据）**；两者都过 §6 六道门、且达到 Dice ≥ 0.85 之后，才谈"上颌骨从仅可视化升级为承诺"。
