# GUI 接口与文件目录约定

**状态：v2 协作基线（2026-12-16）；OralSeg 1.0.0 交付冻结（2026-12-17，不破坏 v2 公共接口）。** 内容依据 CDR 的 `10_组员分工通知.md` 整理，并按逐牙模型与规范 36 类统一输出升级。本文约定公共数据形状、标签语义、模块交接和输出布局；需要改动时先通知接口相关负责人，并同时更新本文和实现。冻结范围：`CaseModel` 字段、`canonical36` 标签语义、`pipeline.run/predict_case`、`CaseSession`、规范 36 类文件布局、CLI 子命令与报告 schema（见 [1.0.0 交付记录](./delivery_v1.0.0.md)）。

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
| P2 `preprocess.py` | `CaseModel`（标签可选） | **已实现并冻结（1.0.0）**：覆盖率判定、非零裁剪、逐例 Z-score、目标 0.30 mm 重采样；输出 `CaseModel` 为完整网格（带标签时 `seg` 同形同仿射），另落盘 raw（给 P3）/norm/裁剪产物及 `oral-preprocess-report-v1` 报告。P3 不直接调用 P2，只接收其 raw 文件；详见 [P1/P2 实现说明](./p1_p2_implementation_notes.md) 与 §3.1 |
| P3 `inference.py` | 已脱敏的单个 `.nii.gz` 文件（当前实现适配器） | **已封装现有流程（v2.1，2026-12-16）**：`Unified36Predictor.predict(image_path, output_dir, ...)` 在外部 nnU-Net 环境子进程中运行既有 coarse+fine，做逐牙清理/映射/覆盖后返回规范 36 类产物；`pipeline.predict_case(...) -> CaseModel` 再按既有 P1/GUI 基线载入。支持进度/取消并保留日志；**这是文件级、跨进程的流程封装，不是进程内联合推理库**，详见 §3.1 |
| P4 `extract.py` | `CaseModel.seg` | 按标签提取结构（每个 FDI 牙位及 33–36 各为独立掩膜/网格），登记生成路径到 `paths` |
| P5 `metrics.py` | 影像、标签和 spacing | 逐元素返回可 JSON 序列化的客观指标，写入 `metrics` 并保存 `metrics.json` |
| P6 `exporter.py` / `mesh_check.py` | 选中标签及几何信息 | 按 `ELEMENT_KEYS` 导出独立 `tooth_<FDI>.stl` / 非牙 `.stl`，单位 mm、比例 1:1；校验失败时明确阻止交付（水密≠临床精度） |
| P7/P8 `ui/` | `CaseModel` 和 pipeline 信号 | 展示切片/网格，读写 selection 和可编辑 seg；编辑操作支持撤销/重做 |
| pipeline | `case_dir` / 待预测 `.nii.gz` | 原入口 `run(case_dir) -> CaseModel` 不变，另有兼容扩展 `require_seg=False, series_index=0` 供纯影像/DICOM 进入 P2；`predict_case(image_path, output_dir=None, output_root=None, case_id=None, predictor=None, progress=None, overwrite=False) -> CaseModel` 供 GUI/P3 使用；错误回传 GUI。冻结版输出默认根见 `resources.default_output_root()` |

除 `run(case_dir)`、`predict_case(...)` 和上述数据字段外，各模块函数名及可选参数属于实现细节。若要改变返回类型、轴顺序或公共字段，先提接口变更，不要由单个模块自行破坏兼容性。

### 3.1 P3 现有预测封装的实现边界（2026-12-16 对齐 GUI v2）

- **流程**：`[已脱敏 .nii.gz] → coarse(Dataset113, 5类) → fine(Dataset115, 32牙位) → 清理/映射/组合 → 非牙连通域碎片后处理 → uint8 规范36类 NIfTI → 既有 loader/run → CaseModel → GUI`。两模型权重与固定组合规则不是新训练的端到端模型；统一后的 `seg` 仍是唯一 GUI 输入，P4–P8 无需改标签语义。2026-12-18 起后处理在 cleaned fine 覆盖后对 33–36 清理孤立块：33 仅当最大块 ≥ `maxilla_min_voxels`（默认 10000）时保留该块，否则清空；34/36 仅保留最大块；35 删除 < `canal_left_min_voxels`（默认 1000）的碎片。只删除连通块，不重标其他标签、不改牙齿/几何/灰度。报告 `models.composition` 记录阈值与规则指纹，`composition.non_tooth_cleaning` 记录逐标签清理统计；报告 schema 与公共接口不变。详见 [70 例验证报告第 0 节](../../unified36_validation_report.md)。
- **执行方式（1.0.0 冻结）**：真实 nnU-Net 权重/torch 不在 PyInstaller GUI/CLI 的 `_internal` 内，而位于同一交付目录的随包独立运行时 `runtime/python` 与 `models/`；适配器以**独立子进程**调用 nnU-Net 正式入口，通过 `FunctionWorker`/`QThread` 从界面异步调度，主线程不推理。仍然不是进程内联合推理库，但交付软件不依赖外接云环境/已有 Python/venv。
- **路径/运行配置**：源码开发时本机路径由未入库的 `logs/inference.local.json` 或 `ORAL_SEG_NNUNET_*` 环境变量给出（示例见 `environment_and_startup.md` §12）；**冻结交付版默认自动使用随包 `runtime/python/python.exe`、`models/unified36-coarse-fine-v1.0`、`models/_nnunet_scratch/{raw,preprocessed}`、`device=cuda`**，无需配置。用户仍需排障时可用 `ORAL_SEG_INFERENCE_CONFIG` 指向外部 JSON 或同名环境变量覆盖字段。输出默认写 `%LOCALAPPDATA%/OralSeg/output`（`ORAL_SEG_OUTPUT_DIR` 可覆盖）；不改写只读安装目录。nnU-Net 只读写 ASCII 暂存区；最终产物由 nibabel 写入病例目录（可含中文父目录）。fine 的扩展权重需要同名自定义 trainer 类 `nnUNetTrainer_ClassBalancedToothExtended`：类定义随包放在 `_internal{,_cli}/trainers/nnUNetTrainer_ClassBalancedTooth.py`（不含权重），由适配器经 `nnUNet_extTrainer` 传给子进程；可用 `nnunet_ext_trainer`/`ORAL_SEG_NNUNET_EXT_TRAINER`/`--ext-trainer` 覆盖目录。
- **输入边界**：仅接受单个可读 `.nii.gz`、三维、有限值、含物理 affine；不做 DICOM 序列读取/转换（归 P1），不调用 P2 自定义预处理，不改变输入张量灰度/大小；预处理、归一化由 nnU-Net 按其训练计划在推理子进程内执行。正式输入应是 P1/P2 输出的已脱敏 NIfTI（保留 HU、正确几何）；如 P2 输出在内存中的 `CaseModel` 或自定义重采样数组，当前适配器尚不直接消费，需先落盘为 `_0000.nii.gz` 并经联合验收。
- **校验与失败**：启动前检查 Python/目录/权重/自定义 trainer 目录及类定义；组合前验证两路预测形状与 affine 对齐、coarse 标签 0–5、fine 标签 0–32；写出后回读验证 `uint8`、0–36、形状/affine/数组一致。子进程非零退出给出日志尾部和路径；取消/异常终止子进程并写报告状态。已存在非空输出目录默认拒绝，GUI 自动新建唯一目录。
- **结果质量提示**：`meta['prediction']` 记录来源/模型配置/标记；`quality.flags=["NO_TEETH_PREDICTED"]` 表示清理后无任何逐牙标签、界面醒目提示需人工复核。标记仅结构性检查，不是诊断、精度验收或可打印许可。无该标记不等于结果正确；尤其 33–36 仍来自 coarse，质量限制见 [70 例统一 36 类批量核验报告](../../unified36_validation_report.md) 与单病例记录。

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

- **P3 预测产物**（`output/predictions/<case_id>_prediction[_时间戳]/`，或显式 `--out` 的目录，均被 `.gitignore` 排除）：
  - `{case_id}_0000.nii.gz`：输入影像的字节副本（重命名成病例目录规约）；
  - `{case_id}_seg.nii.gz`：最终规范 36 类 uint8 统一标签，与输入同形状/几何；可由 `pipeline.run`/GUI 作为普通病例重新载入；
  - `raw/coarse/{case_id}.nii.gz`、`raw/fine/{case_id}.nii.gz`：未修改的两路模型原始输出，供追溯/误差分析；
  - `prediction_report.json`：`schema="oral-unified36-prediction-v1"`、`generator`（app/interface/frozen）、模型/规则、清理与覆盖统计、耗时、输入/输出哈希、`quality.flags/flag_messages`、成功/失败状态；`inference.log`：子进程原始日志（失败时保留）；
  - 这些是预测中间/最终产物，不替代用户在 GUI 中修改后导出的 `output/{case_id}/mesh/...`。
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
