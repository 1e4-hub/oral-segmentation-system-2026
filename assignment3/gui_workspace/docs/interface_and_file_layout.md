# GUI 接口与文件目录约定

**状态：v2 协作基线（2026-12-16）；取代 v1（2026-12-14）的 coarse 0–5 标签约定。** 内容依据 CDR 的 `10_组员分工通知.md` 整理，并按逐牙模型与规范 36 类统一输出升级。本文约定公共数据形状、标签语义、模块交接和输出布局；需要改动时先通知接口相关负责人，并同时更新本文和实现。

> **v1 → v2 迁移摘要（破坏性变更）**
>
> - 基线标签从 coarse 0–5 改为 **ToothFairy2 规范 36 类**：1–32 逐颗 FDI 牙位，33 上颌骨、34 下颌骨、35 左牙槽管、36 右牙槽管。
> - 不保留旧 `teeth`（全部牙齿合并）标签/key；逐牙分别以 `tooth_11`…`tooth_48` 选择和导出。公共 `CaseModel` 字段不变，但 `RELIABLE`、`VISUAL_ONLY`、`ELEMENT_KEYS`、标签显示名和 UI 分组随标签语义更新。
> - **v1 coarse 与 v2 数值重叠但含义不同，无法靠取值自动判型。** 例如旧 1=合并牙齿、2=上颌骨、3=下颌骨；v2 中 1–3=牙 11/12/13。旧 coarse 0–5 `seg` 不得直接交给 v2 GUI；须重新预测/显式转换生成规范 36 类文件，或使用 v1 历史提交。v2 不做静默换算。

## 1. 唯一公共病例对象：`CaseModel`

所有模块围绕同一个病例对象协作，不各自定义互不兼容的顶层数据结构。推荐在 `src/oral_segmentation/case_model.py` 实现：

```python
from dataclasses import dataclass, field
import numpy as np


@dataclass
class CaseModel:
    case_id: str
    image: np.ndarray
    spacing: tuple
    origin: tuple
    direction: tuple
    seg: np.ndarray
    meta: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    selection: dict = field(default_factory=dict)
    paths: dict = field(default_factory=dict)
```

| 字段 | 生产方 / 使用方 | 约定 |
|---|---|---|
| `case_id` | P1 创建；全链路使用 | 稳定、非身份标识的病例代号；文件名只用 ASCII，如 `case001` |
| `image` | P1/P2 生产；P3/P7 使用 | `numpy.ndarray`，形状 `(Z, Y, X)`，类型 `float32` |
| `spacing` | P1 读取；P2/P3/P5/P6 使用 | `(sz, sy, sx)`，单位 mm；重采样后各轴为 0.30 mm |
| `origin`, `direction` | P1 读取；后续模块保留 | 原始影像的物理空间信息；读写时不得静默丢弃或重排。数组轴与物理坐标转换需由 P1/P2 的实现明确记录 |
| `seg` | P3 生产；P8 可修正 | 与 `image` 同形状的 `uint8` 数组，标签值见下表 |
| `meta` | P1/P2 生产 | 帧数、覆盖率、HU 范围等导入/预处理元信息；P1 载入分割时写 `label_scheme="canonical36"` |
| `metrics` | P5 生产；P7 展示 | 逐元素体积、包围盒、连通域计数、质量自检等客观量；`quality.label_scheme` 标记口径 |
| `selection` | P8 生产；P4/P6 使用 | 元素可见/选中状态，例如 `{"tooth_11": True, "maxilla": False, "mandible": True}` |
| `paths` | P1/P4/P6 更新 | 输入、分割、网格和指标文件的位置 |

接口实现必须检查影像与标签 shape 相同、spacing 合法、分割值在规范已知标签范围内（0–36）；输入不合格时返回明确错误，不得用空数组伪装成功。`origin`/`direction` 的具体序列化顺序如需跨库转换，先由 P1 与 P2 确认并在读写适配器中集中处理。P1 只认 v2 规范 36 类口径，不根据数值猜测旧 coarse 方案。

## 2. 标签与质量提示（规范 36 类）

标签采用 ToothFairy2 / Dataset112 的规范编号，数组 dtype 为 `uint8`：

| 标签值 | 含义（逐颗 FDI） | GUI 处理 |
|---:|---|---|
| 0 | 背景 | 不作为可选结构 |
| 1–8 | `tooth_11`…`tooth_18`（依次 11、12、13、14、15、16、17、18） | 独立元素，可单独勾选/定位/导出；精度因牙位而异，**不作逐牙临床精度承诺** |
| 9–16 | `tooth_21`…`tooth_28`（依次 21…28） | 同上 |
| 17–24 | `tooth_31`…`tooth_38`（依次 31…38） | 同上 |
| 25–32 | `tooth_41`…`tooth_48`（依次 41…48） | 同上 |
| 33 | 上颌骨 `maxilla` | 仅可视化，标注“精度未承诺” |
| 34 | 下颌骨 `mandible` | 当前承诺精度的类别（实测以留出集报告为准） |
| 35 | 左牙槽管 `canal_left` | 仅可视化，标注“精度未承诺” |
| 36 | 右牙槽管 `canal_right` | 仅可视化，标注“精度未承诺” |

完整映射由 `TOOTH_FDI` 给出（如标签 25 → FDI 41，标签 32 → FDI 48）；**数值 1–32 全为牙，33–36 全为非牙结构；不存在合并全部牙齿的标签，1–36 每个值都有确定语义，不再保留 6–36 的“待确认细类”占位**。

```python
LABEL_SCHEME = "canonical36"
BACKGROUND = 0
TOOTH_LABELS = tuple(range(1, 33))
TOOTH_FDI = {1: "11", ..., 8: "18", 9: "21", ..., 16: "28",
             17: "31", ..., 24: "38", 25: "41", ..., 32: "48"}
MAXILLA, MANDIBLE, CANAL_LEFT, CANAL_RIGHT = 33, 34, 35, 36
NON_TOOTH_LABELS = (33, 34, 35, 36)
FOREGROUND_LABELS = TOOTH_LABELS + NON_TOOTH_LABELS
LABELS = {0: "背景", 1: "牙 11", ..., 32: "牙 48",
          33: "上颌骨", 34: "下颌骨", 35: "左牙槽管", 36: "右牙槽管"}
RELIABLE = {34}                 # 当前仅下颌骨列入精度承诺
VISUAL_ONLY = {33, 35, 36}     # 上颌骨、左右牙槽管仅可视化
PRINTABLE_ELEMENTS = TOOTH_LABELS + (34,)  # 三维不透明突出显示；不等于临床承诺
```

- **语义与质量分开看**：32 颗牙各有独立标签、能分别选择与导出，这是接口能力；≠ 每颗牙都达到临床级精度。逐牙与骨/管的具体优劣以验证报告为准，界面说明列对牙齿标注“精度因牙位而异、不作临床精度承诺”，对 33/35/36 标注“仅可视化、精度未承诺”。
- **“36 类统一输出”指统一标签命名空间**，不强制由单一模型直接生成：当前真实单病例 `ToothFairy2F_023_unified36_seg.nii.gz` 是 fine 32 牙位预测（标签 1–32）与 coarse 非牙预测（重映射到 33–36）的组合，冲突时 fine 牙体优先；GUI 只消费统一后的 `seg`，不负责复现融合。若后续换成单一 36 类联合模型，只要输出遵守本表即可无痛接入。
- **诊断/长度等仍不在范围**：`metrics.json` 仅客观测量；质量自检分是启发式提示，不是精度验收。界面需常驻免责声明：**本系统输出为三维模型与几何测量结果，仅供修复体设计与 3D 打印参考，不构成诊断结论。临床决策须由具备资质的医师作出。**

## 3. 模块交接

| 模块 | 输入 | 输出 / 交接约定 |
|---|---|---|
| P1 `loader.py` | NIfTI 单文件/目录；DICOM 序列可选 | 创建 `CaseModel`，按规范 36 类校验（未知值警告，`strict_labels` 时报错）；提供体素数组和完整几何信息，坏文件明确报错 |
| P2 `preprocess.py` | `CaseModel` | 与训练一致的覆盖率检查、0.30 mm 重采样和强度归一化；返回可复现结果 |
| P3 `inference.py` | 预处理后的 `(Z,Y,X)` 影像 | 进程内推理，返回同形状**规范 36 类**标签（0–36，语义见 §2；当前 P3 尚未接入，GUI 先读离线统一结果）；提供进度与取消能力，不调用命令行子进程 |
| P4 `extract.py` | `CaseModel.seg` | 按标签提取结构（每个 FDI 牙位及 33–36 各为独立掩膜/网格），登记生成路径到 `paths` |
| P5 `metrics.py` | 影像、标签和 spacing | 逐元素返回可 JSON 序列化的客观指标，写入 `metrics` 并保存 `metrics.json` |
| P6 `exporter.py` / `mesh_check.py` | 选中标签及几何信息 | 按 `ELEMENT_KEYS` 导出独立 `tooth_<FDI>.stl` / 非牙 `.stl`，单位 mm、比例 1:1；校验失败时明确阻止交付（水密≠临床精度） |
| P7/P8 `ui/` | `CaseModel` 和 pipeline 信号 | 展示切片/网格，读写 selection 和可编辑 seg；编辑操作支持撤销/重做 |
| pipeline | `case_dir` | 对外统一入口按分工通知约定为 `run(case_dir) -> CaseModel`；错误需记录并反馈给 GUI |

除 `run(case_dir)` 和上述数据字段外，各模块函数名及可选参数属于实现细节。若要改变返回类型、轴顺序或公共字段，先提接口变更，不要由单个模块自行破坏兼容性。

推理、影像读取/预处理等耗时任务通过 worker/`QThread` 执行。UI 线程只更新界面；完成、失败、进度和取消通过 Qt 信号交接，错误应给出可读提示并保留诊断日志。

## 4. 病例文件与目录

病例运行目录约定如下。`{case_id}` 必须使用 ASCII 字母、数字、下划线或连字符；不使用患者姓名、学号或其他身份信息。

```text
output/
└─ {case_id}/
   ├─ {case_id}_0000.nii.gz       # 输入影像（nnU-Net 通道命名）
   ├─ {case_id}_seg.nii.gz        # 规范 36 类标签，0–36
   ├─ mesh/
   │  ├─ tooth_11.stl             # 标签 1
   │  ├─ tooth_12.stl … tooth_18.stl
   │  ├─ tooth_21.stl … tooth_28.stl
   │  ├─ tooth_31.stl … tooth_38.stl
   │  ├─ tooth_41.stl … tooth_48.stl   # 标签 25–32；以上仅对实际存在的前景标签导出
   │  ├─ maxilla.stl             # 标签 33
   │  ├─ mandible.stl            # 标签 34
   │  ├─ canal_left.stl          # 标签 35
   │  └─ canal_right.stl         # 标签 36
   ├─ metrics.json               # 逐元素客观测量、质量自检；quality.label_scheme="canonical36"
   ├─ check_report.json          # 逐元素水密性/非流形边校验；自交与最小壁厚标为未验证
   └─ mask_patches.json          # 仅在有医师画笔修正时生成，记录可追溯补丁
```

- 输入通道使用 nnU-Net 约定后缀 `_0000.nii.gz`；例如 `case001_0000.nii.gz`。
- `{case_id}_seg.nii.gz` 与输入保持相同空间几何，标签值为 **0–36**，含义严格按 §2；如果输入是旧版 coarse 0–5，写出的也不得冒充规范结果，须先取得/生成规范 36 类预测。
- **每个前景标签对应一个独立 STL**，文件名由 `ELEMENT_KEYS` 决定：32 个牙位为 `tooth_11`…`tooth_48`，非牙为 `maxilla/mandible/canal_left/canal_right`；不再有合并类 `teeth.stl`，也不再把牙齿导成 `label_1.stl` 等回退名。`session.export(out_dir, elements=[...])` 的 `elements` 参数使用这些 key（如 `["tooth_43", "mandible"]`）。
- 任一完整 36 类病例会生成 **36 个 STL**；文件缺失仅可能是因为该分割里没有该标签。单颗牙的形状是否合理仍需复核；网格水密性校验通过不等于临床精度或可直接打印（自交、最小壁厚仍为未验证项）。
- `metrics.json` 只保存可复核的客观测量及来源/质量说明，不写诊断或治疗建议。
- `data/`、`output/`、`logs/`、模型权重和真实病例数据不提交 Git；示例和自动化测试使用合成数据或明确获准的脱敏样本。

## 5. 责任人与变更流程

- `CaseModel` 与 P3/P4 接口：李霁早维护。
- P1/P6：金梓冀；P2/P5：郑东旭；P7/P8：陈怡臻。
- 变更公共接口前，在组内说明“旧字段/行为、新字段/行为、受影响模块、迁移方式”；接口相关负责人确认后，再一起更新文档、测试和实现。
- 测试交叉复核，不由模块实现者独自签收自己的模块。
