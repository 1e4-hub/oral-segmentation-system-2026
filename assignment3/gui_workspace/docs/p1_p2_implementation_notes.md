# P1 影像导入适配 / P2 预处理流水线（实现说明）

本文说明本轮 P1、P2 的实现范围、验收对应、配方来源与**尚未验证**的部分。
配方与阈值都可通过配置文件或模型自带的 `plans.json` 调整，不改代码。

---

## 一、P1 影像导入适配

| 能力 | 状态 | 说明 |
|---|---|---|
| 读 NIfTI **单文件** | ✅ | `scripts/inspect_case.py --image <file>` |
| 读 NIfTI **目录** | ✅ | 按接口文档 §4 约定找 `{case_id}_0000.nii.gz`（输入通道）与 `{case_id}_seg.nii.gz` |
| 读 **DICOM 序列** | ✅ | `SimpleITK ImageSeriesReader`；多序列可用 `--series-index` 选择；DICOM 一般没有标签。已接入统一 `pipeline.run(..., require_seg=False)`、GUI「打开病例文件夹」、`inspect_case.py` 与 `preprocess_case.py` |
| 基本信息（尺寸/间距/HU 范围） | ✅ | `loader.case_info()`：形状、体素数、spacing、物理尺寸、HU 范围与 p1/p50/p99、方向矩阵、元素清单、来源与后端 |
| 坏文件**明确报错** | ✅ | 不存在 / 0 字节 / 不是 NIfTI / 被截断 / 非三维 / 影像与标签形状不一致，都会给出含路径与底层原因的报错 |
| 中文路径 | ✅ | 读写走 nibabel（SimpleITK 的 NIfTI 引擎在 Windows 非 ASCII 路径上会失败，见 `nifti.py` 注释）；DICOM 路径含中文时先暂存到 ASCII 临时目录再读 |
| 设备重传 / 采集控制（FU1.1、SSR-1.4 的设备侧） | ❌ | 属"设计保留"：原型只做文件级校验，不含口扫仪 SDK |

命令行（P1 验收演示）：

```powershell
.\.venv\Scripts\python.exe scripts\inspect_case.py --case-dir data\demo001
.\.venv\Scripts\python.exe scripts\inspect_case.py --image data\demo001\demo001_0000.nii.gz --json
.\.venv\Scripts\python.exe scripts\inspect_case.py --case-dir data\dicom_case --series-index 0
```

退出码：`0` 成功；`2` 输入错误（路径不存在 / 坏文件 / 没有可用影像）。

---

## 二、P2 预处理流水线

### 2.1 配方来源：**不是猜的，来自模型权重包**

coarse 权重包里有 nnU-Net 训练时的 `plans.json`（`Dataset113_ToothFairy2_coarse/nnUNetTrainer__nnUNetPlans__3d_fullres/`），
本实现的配方逐项取自它，并与 **nnU-Net v2.8.1 的源码**核对（`DefaultPreprocessor.run_case_npy`、
`default_normalization_schemes.py`、`cropping.py`、`default_resampling.py`）：

| 项 | 取值 | 依据 |
|---|---|---|
| 目标间距 | `[0.30, 0.30, 0.30]` mm | `configurations.3d_fullres.spacing` |
| 归一化 | **`ZScoreNormalization`**，`use_mask_for_norm=False` | `normalization_schemes`；`=False` 表示用**整例影像自身**的 mean/std，而不是 plans 里的全局统计 |
| 数据插值 | `order=3`（mode=edge） | `resampling_fn_data_kwargs` |
| 标签插值 | `order=1` + `is_seg=True` → 逐标签多热、阈值 0.5 | `resampling_fn_seg_kwargs` |
| 新形状规则 | `new_shape = round(旧间距 / 新间距 × 旧形状)` | `compute_new_shape` |
| 裁剪 | 先裁剪到非零区域：`image != 0` → `binary_fill_holes` | `create_nonzero_mask` / `crop_to_nonzero` |
| 执行顺序 | **裁剪 → 归一化 → 重采样** | `run_case_npy`（源码注释明确"归一化必须在重采样之前"） |
| 转置 | `transpose_forward = [0,1,2]`（无转置） | plans |
| 通道/后缀 | 单通道 `CBCT`，`file_ending = .nii.gz` | `dataset.json` |
| 标签顺序（**coarse 阶段**） | `teeth=1, maxilla=2, mandible=3, nerve_left=4, nerve_right=5` | `dataset.json`。这是 coarse 的 5 类顺序；GUI 当前基线是 **v2 规范 36 类**（`1–32` 逐颗 FDI 牙位、`33` 上颌骨、`34` 下颌骨、`35/36` 牙槽管），见 `docs/interface_and_file_layout.md` §2。两者**数值重叠但语义不同**，不要混用 |

阈值默认值放在 `config/preprocess.json`（FU2.1 要求"阈值配置文件化"）；
要让配方**跟随模型**，请用 `--plans` 指向权重包里的 `plans.json`（GUI 里也有对应菜单项）。

### 2.2 覆盖率判定（FU2.1，充分 / 不充分 + 原因码 + 缺失区域）

本实现给出**可复现的定义**（这一点 CDR 文档里没有写死，属本模块的提案，欢迎组内改为统一口径）：

```
解剖掩膜 = 影像 ≥ hu_anatomy_min（默认 300 HU，骨/牙量级）；
          若数据不像 HU（超出参考范围）则退化为 95% 分位阈值，并在报告里注明用了哪条规则
覆盖率  = 未接触扫描野边界的解剖体素数 / 解剖体素总数      （目标 ≥95%，SSR-1.3）
```

原因码与 IF-2 的语义对应：

| 原因码 | 触发条件 | 缺失区域提示（启发式） |
|---|---|---|
| `SCAN_EMPTY` | 未检出解剖体素 | 整幅影像：空扫描或强度异常 |
| `TRUNCATION_Z_MIN/Z_MAX/Y_MIN/Y_MAX/X_MIN/X_MAX` | 该面解剖接触比例 > `face_contact_max`（默认 5%） | 对应方向的缺牙区/下颌支/上颌窦等提示 |
| `COVERAGE_LOW` | 覆盖率 < `coverage_min`（默认 95%） | — |
| `ANATOMY_TOO_LITTLE` / `ANATOMY_TOO_MANY` | 解剖占比超出 0.5%–60% | 后者常提示数据已被归一化或阈值不适用 |

不充分时报告给出 `retry_policy`：**IF-2 最多提示 3 次重扫后转人工判定**（原型只做提示）。

### 2.3 输出文件与各自用途（**注意别喂错**）

`output/<case_id>_preprocessed/` 下：

| 文件 | 内容 | 给谁用 |
|---|---|---|
| `{case_id}_0000.nii.gz` | **原始强度** + 完整输出网格重采样到目标间距（不归一化） | **交给 `nnUNetPredictor` / `scripts/predict_case.py --image`**（它内部会自己裁剪+归一化+重采样） |
| `{case_id}_0000_norm.nii.gz` | z-score 归一化 + 完整输出网格（统计量取训练口径） | 自研推理路径；或"让医师看到模型看到的输入" |
| `{case_id}_0000_cropped_norm.nii.gz` | **训练口径**：裁剪到非零包围盒 + 归一化 + 重采样；裁剪网格，带独立仿射 | 与 nnU-Net 逐体素比对/复现 |
| `{case_id}_seg.nii.gz` | 重采样后的标签，位于**完整输出网格**，与 `_0000.nii.gz` 同形同仿射；仅输入有标签时写出 | 复核、量化对比，或与 raw 一起重新打开 |
| `{case_id}_preprocess_report.json` | 覆盖率判定、配方指纹、形状/间距、完整/裁剪仿射、mean/std、写出清单、警告 | 留痕与追溯 |

**几何约定（2026-12-17 修复）**：

* 输出 `CaseModel` 的 `spacing` 为目标间距（默认 0.30 mm）；`direction` 是原仿射列归一化后的**单位旋转**（保留原方向/负号，不把旧间距混进方向）；报告与 NIfTI 头里的仿射线性部分为 `direction × diag(target_spacing_xyz)`，列范数等于目标间距。
* 新网格与原网格按中心对齐；原始 NIfTI 非单位方向（如真实 `ToothFairy2F_023` 的 `diag(-1,-1,1)`）会原样保留并触发原型已有的“三视图/网格按轴对齐渲染”提示，这是方向限制而不是缩放错误。
* `_0000_cropped_norm.nii.gz` 使用裁剪子体积自己的仿射（包围盒在原始物理空间中的位置），不能与完整网格的 `_0000` / `_seg` 混用。
* 有标签时返回的 `CaseModel.seg` 与落盘 `_seg` 都在完整网格上重采样，和影像同形；零背景、非整卷包围盒不再触发 shape 不一致。
* 缺标签的纯影像返回 `seg=None`，`report["warnings"]` 与 `meta["warnings"]` 会包含“没有分割标签”等校验提示。

> **双重归一化警告**：`nnUNetPredictor.predict_single_npy_array` 内部会走
> `PreprocessAdapterFromNpy`（裁剪 + 归一化 + 重采样）。把 `*_norm` 文件喂给它 = 归一化两次，
> 预测结果会明显变差。要自己做推理时，请用 `*_0000.nii.gz` 原始强度文件。

### 2.4 结果可复现

* 配方指纹 `recipe_fingerprint`：配置文件内容的 SHA-256 前 16 位，配方相同则指纹相同；
* 结果指纹 `preprocess.reproducibility_hash(case)`：影像/标签/间距/配方指纹的联合指纹；
* 全流程为确定性运算，测试里验证了"同输入 + 同配方 → 逐体素相同、指纹相同"。

命令行（P2）：

```powershell
# 内置配方（与 coarse 模型一致）
.\.venv\Scripts\python.exe scripts\preprocess_case.py --case-dir data\demo001

# 跟随模型权重包的 plans.json（推荐）
.\.venv\Scripts\python.exe scripts\preprocess_case.py --case-dir data\demo001 --plans <plans.json 路径>

# 只判定覆盖率、不写文件
.\.venv\Scripts\python.exe scripts\preprocess_case.py --case-dir data\demo001 --dry-run

# 未分割的纯影像 NIfTI 或 DICOM 序列目录（标签可选；多序列用 --series-index）
.\.venv\Scripts\python.exe scripts\preprocess_case.py --case-dir data\raw_case --out-dir output\raw_case_preprocessed
.\.venv\Scripts\python.exe scripts\inspect_case.py --case-dir data\dicom_case --json
```

退出码：`0` 完成且判定"充分"；`3` 完成但判定"不充分"（需按 IF-2 重扫）；`2` 输入/配置错误。
GUI「打开病例文件夹」和 `pipeline.run(..., require_seg=False)` 支持纯影像或 DICOM 序列（只读查看/预处理，不能编辑/导出网格）；已有标签的查看/导出入口仍默认 `require_seg=True`，不会把缺标签当成功。
GUI 里对应「文件 → 预处理（P2…）」或工具栏按钮（Ctrl+P），结果会写进底部面板的报告区。用户在 GUI 选择过 `plans.json` 后，P2 以该模型配方为准，不再被随仓库的默认 `config/preprocess.json` 覆盖。

### 2.5 与 P3（`inference.py`，已由队友封装）的对接要点

1. **喂原始强度**：P3 把单个 `.nii.gz` 交给 nnU-Net 内部预处理，请用 `scripts/preprocess_case.py` 写出的 `{case_id}_0000.nii.gz`（或直接使用原始 NIfTI）；
   **不要喂 `*_norm` 产物**（`{case_id}_0000_norm.nii.gz` / `*_cropped_norm.nii.gz`），否则会双重归一化；
   纯影像 NIfTI / DICOM 可先经 P2 生成 raw，再用 `scripts/predict_case.py --image <raw>` 预测；GUI 预测入口仍只接受 `.nii.gz`；
2. **标签语义按 v2 规范 36 类**：coarse 的 `dataset.json` 是 5 类顺序
   （`1=teeth, 2=maxilla, 3=mandible, 4=nerve_left, 5=nerve_right`），与 v2 的 36 类**数值重叠但语义不同**；
   P3 负责把 coarse 5 类与 fine 32 牙位清理/映射/覆盖成规范 36 类，GUI 与 P4–P5 只认规范 36 类；
3. **路径**：nnU-Net 的 `image_reader_writer = SimpleITKIO` 在 Windows 上读不了非 ASCII 路径。
   仓库已统一迁到 ASCII 路径（`assignment3/gui_workspace`），此前的中文父目录问题随之消失；
   若仍从含中文的目录运行，请把病例暂存到 ASCII 路径，或改用 nibabel 读入后调 `predict_single_npy_array`。

---

## 三、尚未验证 / 已知限制（不要当成已完成）

1. **各向异性输入的分轴重采样**没有逐体素复刻 nnU-Net（`|max/min|>3` 时 nnU-Net 走"平面内 resize + z 轴 1D 插值"）；
   本实现按统一 order 插值，并在报告里写 `warning`。本仓库数据是 0.3 mm 各向同性，走不到这个分支。
2. **与 nnU-Net 的逐体素一致性未做端到端比对**：几何与配方一致（间距/形状/插值阶数/统计口径相同），
   但插值实现（skimage 与 nnU-Net 相同）之外没有跑真实病例对照；有真实病例后建议用
   `*_0000_cropped_norm.nii.gz` 与 nnU-Net 预处理产物做一次逐体素比对。裁剪产物 `_seg` 已改为完整网格；若要做训练口径逐体素对照，需要按报告 `cropped.bbox_zyx` 从完整标签裁剪对应区域（当前未额外落盘独立的裁剪标签文件）。
3. **覆盖率定义**是本模块的提案（见 2.2），CDR 文档未写死；口径需组内确认后统一写进文档。
4. `CTNormalization` 只是简化实现（按 `hu_reference` 裁剪）；本仓库模型用的是 `ZScoreNormalization`。
5. DICOM 序列读取只在**合成序列**上验证过（本环境无法写出完整带几何信息的临床 DICOM）；
   真实口扫/CBCT 的 DICOM 仍需在有数据的机器上复核。合成 DICOM 已用于联合 `inspect_case.py` / `preprocess_case.py` / `pipeline.run(require_seg=False)` 的集成测试。
6. 预处理耗时依赖体数据大小与是否需要重采样：0.3 mm 输入（如本仓库数据）时重采样为恒等操作，
   秒级完成；各向异性大体积会明显变慢（GUI 里走异步线程，不阻塞界面）。
7. **真实病例复验（2026-12-17，独立容器副本 + 发布权重）**：`ToothFairy2F_023_0000.nii.gz`（274×410×410，约 0.30 mm）经修复后的 `config/preprocess.json` 走 P2（约 20 s）写出 raw：数组与输入原始强度逐体素一致（min/max/mean/std = -1000/3071/-144.916/704.457），raw、norm 与 `_seg` 的仿射与输入原仿射最大绝对差约 2.4e-6 mm；输入真实方向 `diag(-1,-1,1)` 被保留为单位旋转（因此仍带原型轴对齐渲染提示）。随后用发布权重在 RTX 4090 环境运行 `scripts/predict_case.py --image <P2 raw>`：coarse 58.4 s、fine 85.7 s、组合/写出 22.8 s，共 170.9 s，`status=completed`、`flags=[]`；输出 uint8 ZYX `(274,410,410)`、间距 0.30 mm、前景标签 1–36 全部存在、`geometry_preserved_from_input=true`、回读校验通过；P3 最终 seg 的 NIfTI 仿射与**原始输入**最大差同样约 2.4e-6。该验证只覆盖此病例的流程/几何直通，不是精度验收；临床 DICOM 兼容性与 P2 相对 nnU-Net 内部预处理的逐体素差异仍未验收。
