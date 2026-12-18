# 统一 36 类组合模型权重：接入说明（v1.0）

> **交付版 OralSeg 1.0.0（2026-12-17）**：公开 Release 的这两枚权重已按原始字节随 Windows 交付包
> `assignment3/gui_workspace/dist/OralSeg-1.0.0-win64/models/unified36-coarse-fine-v1.0/` 分发，并内置独立推理运行时；
> 使用交付版时无需再配置外部 Python/权重。下文仍适用于源码开发环境的外部 nnU-Net 接入；交付验收见
> [交付记录](./assignment3/gui_workspace/docs/delivery_v1.0.0.md)。

- 对应 GitHub Release：`coarse-fine-unified36-v1.0`
- 资产：`unified36-coarse-fine-v1.0.zip` 与 `unified36-coarse-fine-v1.0.zip.sha256`
- 配套 GUI：`1e4-hub/oral-segmentation-system-2026` 仓库 `6b82177` 或之后版本（P3 封装 v2.1，2026-12-16）。

## 1. 这个包是什么

这是当前 GUI「文件 → 用现有模型预测新病例…」与 `scripts/predict_case.py` 实际调用的**两枚已训练权重及其推理配置**，用于复现“coarse + fine → 规则组合 → 规范 36 类”的现有流程。

- **coarse**：Dataset113 的 `checkpoint_best.pth`，输出原始 0–5 类（合并牙、上颌骨、下颌骨、左/右牙槽管）。它是已发布的 `coarse-v1.0` 所用同一权重。
- **fine**：Dataset115 的 `checkpoint_final.pth`，输出原始 0–32（32 个 FDI 牙位）；训练器为项目自定义 `nnUNetTrainer_ClassBalancedToothExtended`，checkpoint 元数据为第 600 epoch。它是 GUI 当前默认使用的权重，不是早期 `coarse-v1.0` 之外的自动替代品。
- **不是**单个端到端 36 类网络：GUI 先分别运行两个模型，再在本地逐牙保留最大 6-连通域（最大块小于 500 体素则清空）、coarse `2–5 → 33–36`、清理后的 fine 覆盖冲突体素、丢弃 coarse 合并牙标签 `1`。权重文件本身不执行组合；组合逻辑在 GUI/P3 代码中。

发布包只包含派生模型权重、推理用配置和部署说明。**不包含训练影像、标签、患者预测、原始日志、虚拟环境或本机配置文件。**

## 2. 包内文件与校验值

解压后最外层目录为 `unified36-coarse-fine-v1.0/`，其下直接包含两个数据集目录，整体即可作为 `nnunet_results` 根：

```text
unified36-coarse-fine-v1.0/
├─ INTEGRATION_zh.md
├─ NOTICE_zh.md
├─ RELEASE_INFO.json
├─ MANIFEST.sha256
├─ trainers/
│  └─ nnUNetTrainer_ClassBalancedTooth.py
├─ Dataset113_ToothFairy2_coarse/
│  └─ nnUNetTrainer__nnUNetPlans__3d_fullres/
│     ├─ dataset.json
│     ├─ plans.json
│     └─ fold_0/checkpoint_best.pth
└─ Dataset115_ToothFairy2TeethOnly/
   └─ nnUNetTrainer_ClassBalancedToothExtended__nnUNetPlansTooth__3d_fullres/
      ├─ dataset.json
      ├─ plans.json
      └─ fold_0/checkpoint_final.pth
```

| 包内相对路径 | 字节数 | SHA-256 |
|---|---:|---|
| `Dataset113_ToothFairy2_coarse/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_best.pth` | 246456819 | `fb640245a987a51f039ae83b5738fd86dc1549969d9c356dfa2ff3ef13e5fbfd` |
| `Dataset113_ToothFairy2_coarse/nnUNetTrainer__nnUNetPlans__3d_fullres/plans.json` | 16729 | `e8891fe2188d14accd9c60d8b9b0f82e45347bb0fe66bf489e83975db6cfe720` |
| `Dataset113_ToothFairy2_coarse/nnUNetTrainer__nnUNetPlans__3d_fullres/dataset.json` | 675 | `39f2d8cc2de2e7c6cad8638a3ebf0f97bb02fd9915aca4f13edf85f7b1a6a822` |
| `Dataset115_ToothFairy2TeethOnly/nnUNetTrainer_ClassBalancedToothExtended__nnUNetPlansTooth__3d_fullres/fold_0/checkpoint_final.pth` | 247866703 | `34af227fc49b830e1be882823d292e03e44d4de0d79be25c043594d45c0fe5cc` |
| `Dataset115_ToothFairy2TeethOnly/nnUNetTrainer_ClassBalancedToothExtended__nnUNetPlansTooth__3d_fullres/plans.json` | 16091 | `7f930e9dae58f1d9eaef23d3f9f2265274c0d21b1d45dfbe6e740b34abbcd2ba` |
| `Dataset115_ToothFairy2TeethOnly/nnUNetTrainer_ClassBalancedToothExtended__nnUNetPlansTooth__3d_fullres/dataset.json` | 1266 | `a55dd1d05c4ebfa69f4200ac2ed03ef51b1e1847bc316e6e80c0c95ae1dda3c5` |
| `trainers/nnUNetTrainer_ClassBalancedTooth.py` | 7126 | `fbe5ec31999273ac9230736bd8b69fa47bffd9a1942ce60d9e500bfe3f1d06c6` |

- 包内 `MANIFEST.sha256` 的路径相对于 `unified36-coarse-fine-v1.0/`，可用 `sha256sum -c MANIFEST.sha256`（Linux/macOS）核对；Windows 可用 `Get-FileHash` 对照上表。
- 下载的 `.zip` 整体以同目录旁的 `.zip.sha256` 为准。两个 `.pth` 是训练框架生成的完整 checkpoint（含优化器状态等），这里保留原始字节以确保与已验证权重完全一致；推理只使用其中的网络权重与配置。**不要为了让包更小而自行重存/改写 checkpoint 后仍声称是同一版本。**

## 3. 前置条件

1. 使用已含 P3 封装的 GUI 仓库 `6b82177` 或更新版本；仓库自带自定义训练器类定义 `assignment3/gui_workspace/trainers/nnUNetTrainer_ClassBalancedTooth.py`，不需要重新训练。
2. GUI 自身的 `.venv` 只运行界面、P1/P4–P8、组合与报告，不含 torch/nnU-Net；推理需要另有一个**外部 nnU-Net v2 环境**。本项目实测环境：Python 3.13.14、nnU-Net 2.8.1、PyTorch 2.11.0+cu128（CUDA 12.8）、RTX 5060 Laptop 8 GiB。其他版本/显卡未验证；fine 的自定义 trainer 依赖该版本 nnU-Net API。
3. Windows 下把发布包、外部环境及病例输入放在**全 ASCII 路径**（例如 `D:\oral-models\`），避免 SimpleITK 的窄字符路径限制。外部权重目录不需要放进 GUI 工作区。
4. 已获适当授权的已脱敏 CBCT `.nii.gz`。本包不包含训练 `nnUNet_raw` / `nnUNet_preprocessed` 数据，推理不需要训练数据。

## 4. 校验并解压

以下为 Windows PowerShell 示例；也可用资源管理器/7-Zip 解压，只要最终目录结构与上节一致。

```powershell
$dir = 'D:\oral-models\unified36-v1.0'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$zip = Join-Path $dir 'unified36-coarse-fine-v1.0.zip'
$sidecar = "$zip.sha256"
# 把两个资产下载到 $dir（可用浏览器 release 页面或 curl.exe -L -O）
$expected = (Get-Content -LiteralPath $sidecar -Raw).Trim().Split()[0]
$actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
if ($actual.ToLowerInvariant() -ne $expected.ToLowerInvariant()) { throw 'SHA-256 不匹配，停止使用' }
Expand-Archive -LiteralPath $zip -DestinationPath $dir -Force

# 解压后包含 Dataset113... 与 Dataset115... 的文件夹才是 nnunet_results 根：
$results = Join-Path $dir 'unified36-coarse-fine-v1.0'
Test-Path (Join-Path $results 'Dataset113_ToothFairy2_coarse\nnUNetTrainer__nnUNetPlans__3d_fullres\fold_0\checkpoint_best.pth')
Test-Path (Join-Path $results 'Dataset115_ToothFairy2TeethOnly\nnUNetTrainer_ClassBalancedToothExtended__nnUNetPlansTooth__3d_fullres\fold_0\checkpoint_final.pth')
```

解压后的 `$results` 应包含 `Dataset113_ToothFairy2_coarse` 和 `Dataset115_ToothFairy2TeethOnly`。不要把 `nnunet_results` 指到 `fold_0` 或某个 `nnUNetTrainer__...` 子目录。

`nnunet_raw`、`nnunet_preprocessed` 在 GUI 预检中也必须是已存在的目录。**接入本发布包做推理时，它们可以是独立的全 ASCII 空目录**（不要改动 GUI 仓库或权重目录），例如：

```powershell
$scratch = 'D:\oral-models\unified36-v1.0\empty_nnunet_dirs'
New-Item -ItemType Directory -Force -Path "$scratch\raw", "$scratch\preprocessed" | Out-Null
```

## 5. 配置 GUI 的外部预测环境

把外部环境 Python 路径与发布包的 `$results` 写入本机 **被 Git 忽略** 的 `assignment3/gui_workspace/logs/inference.local.json`；配置文件不提交。示例（按实际路径替换外部 Python）：

```json
{
  "_note": "仅本机配置，不随仓库提交；模型目录为解压后的 nnunet_results 根",
  "nnunet_python": "D:/path/to/nnunet-venv/Scripts/python.exe",
  "nnunet_results": "D:/oral-models/unified36-v1.0/unified36-coarse-fine-v1.0",
  "nnunet_raw": "D:/oral-models/unified36-v1.0/empty_nnunet_dirs/raw",
  "nnunet_preprocessed": "D:/oral-models/unified36-v1.0/empty_nnunet_dirs/preprocessed",
  "device": "cuda"
}
```

- 也可使用环境变量 `ORAL_SEG_NNUNET_PYTHON`、`ORAL_SEG_NNUNET_RESULTS`、`ORAL_SEG_NNUNET_RAW`、`ORAL_SEG_NNUNET_PREPROCESSED`、`ORAL_SEG_DEVICE`（环境变量优先于 JSON）；字段详见仓库 [环境与启动](https://github.com/1e4-hub/oral-segmentation-system-2026/blob/main/assignment3/gui_workspace/docs/environment_and_startup.md)。
- 其余默认值已与包内路径对应，不需要改：coarse `dataset=113 / plans=nnUNetPlans / trainer=nnUNetTrainer / config=3d_fullres / checkpoint=checkpoint_best.pth`；fine `dataset=115 / plans=nnUNetPlansTooth / trainer=nnUNetTrainer_ClassBalancedToothExtended / config=3d_fullres / checkpoint=checkpoint_final.pth`；`fold=0 / device=cuda / step_size=0.5`。
- 自定义 trainer：运行仓库 GUI 时，适配器默认用仓库的 `assignment3/gui_workspace/trainers/` 并经 `nnUNet_extTrainer` 传给外部子进程，无需额外设置。若用其他调用方式，可把 `nnunet_ext_trainer`（JSON）、`ORAL_SEG_NNUNET_EXT_TRAINER`（环境变量）或 `--ext-trainer`（CLI）指向包含 `nnUNetTrainer_ClassBalancedTooth.py` 的目录（如发布包内 `trainers/`）。不要期待外部 nnU-Net 原生安装自带此项目自定义类。
- 首次配置后建议先用少量内存/显存监视；默认 CUDA 需要可用 NVIDIA GPU。`--low-vram` / JSON `"low_vram": true` 存在低显存路径，但本项目 8 GiB 本机使用默认模式已走通，未系统测试各种显卡的显存占用。

## 6. 运行预测

在 GUI 仓库的 `assignment3/gui_workspace` 目录下：

```powershell
# 方式 A：GUI：文件 → 用现有模型预测新病例…，选择单个已脱敏 .nii.gz
.\.venv\Scripts\python.exe run_gui.py

# 方式 B：命令行（相同流程，无界面）
.\.venv\Scripts\python.exe -X utf8 scripts\predict_case.py --image "D:\cases\case001_0000.nii.gz"
```

- 仅支持单个三维 `.nii.gz`；DICOM 序列读取/转换和自定义 P2 预处理不在当前封装内。输入应由上游正确转换为已脱敏 NIfTI，保留 HU 强度与物理几何。
- GUI/CLI 不修改权重或手工拼标签；默认在 `output/predictions/<case_id>_prediction[_时间后缀]/` 自动新建目录，拒绝无提示覆盖已有非空输出。CLI 可用 `--out` 指定新目录；`--overwrite` 只与显式 `--out` 联用。
- 开始推理前应看到 coarse、fine 依次运行；任一模型失败会非零退出或界面报错，报告标为 `failed`（用户取消为 `cancelled`），不会假装成功写出最终 `seg`。
- 也可在 Python 中调用 `oral_segmentation.pipeline.predict_case(image_path, output_root=...) -> CaseModel`（GUI 外部入口）或较低层 `Unified36Predictor(InferenceConfig.from_env()).predict(image_path, output_dir)`。

## 7. 输出与标签含义

成功病例目录主要文件：

- `{case_id}_seg.nii.gz`：**唯一交给 GUI 的最终分割**，uint8，取值 0–36，与输入同形状/几何（本机 ToothFairy2F_023 实测为 `(274,410,410)`、0.30 mm）。标签 0 背景；1–32 是 32 个独立 FDI 牙位（顺序见接口文档）；33 上颌骨；34 下颌骨；35 左牙槽管；36 右牙槽管。
- `raw/coarse/{case_id}.nii.gz`、`raw/fine/{case_id}.nii.gz`：两模型原始输出，仅用于诊断/追溯。**原始 coarse 仍是 0–5，原始 fine 是 0–32，均不能直接当规范 36 类喂给 GUI**；尤其 coarse 的 `2/3/4/5` 与规范标签的牙 12/13/14/15 数值同值异义。
- `prediction_report.json`：状态、模型/规则、组合统计、耗时、输入/输出哈希与 `quality.flags`；`inference.log`：子进程日志。
- GUI 中可继续显示、画笔修正、重算和导出。规范修复/导出布局见仓库 [接口与文件目录约定](https://github.com/1e4-hub/oral-segmentation-system-2026/blob/main/assignment3/gui_workspace/docs/interface_and_file_layout.md)。

## 8. 质量边界与许可

- `status="completed"` / `flags=[]` 只表示流程完成、通过结构性检查，**不是精度或临床验收**。`NO_TEETH_PREDICTED` 仅提示清理后无牙标签，无此提示也不保证预测正确。
- 本项目 70 例验证集（内部诊断、非独立测试）：清理后逐牙标准宏平均 Dice 约 0.7275、仅参考存在时均值约 0.8592，但病例间不稳；上颌骨在 22 例有参考时均值约 0.4762 且 48 例无参考时仍输出；下颌骨约 0.9795，左/右牙槽管约 0.5801/0.1124，右管不可用。细节见仓库 [70 例核验报告](https://github.com/1e4-hub/oral-segmentation-system-2026/blob/main/assignment3/unified36_validation_report.md)。输出仅供研究/课程原型与人工复核，不构成诊断或治疗建议，不承诺可打印或临床安全；33–36 与不稳定牙位尤其不得用于临床决策。
- 原始 ToothFairy2 数据许可为 CC BY-NC-SA 4.0（以所获版本附带条款为准）；沿用项目 `coarse-v1.0` 的公开分发授权口径，本包只分发派生模型权重与配置，不附训练数据。不得将权重/输出用于超出授权范围或宣称医疗器械用途。
- 同一权重在不同 GPU/CUDA/算法后端上重复推理可能有极少量数值波动；在固定两路原始预测后，GUI 的清理、组合、写出具有确定性。复现评估时请保存实际原始预测与报告，而非只比较最终文件哈希。
