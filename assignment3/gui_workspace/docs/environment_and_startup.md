# OralSeg 环境、启动与操作说明

本文说明开发环境的安装/启动方式、图形界面操作、导出布局与质量边界。
界面中用户可见的标题、菜单、帮助和提示均使用面向使用者的表述，不暴露开发阶段编号。

> **1.0.0 交付（2026-12-17；2026-12-18 修复重建，版本号仍为 1.0.0）**：开发环境安装/脚本运行方式仍然有效；如果只需使用已打包软件，
> 请直接使用 `dist/OralSeg-1.0.0-win64/OralSeg.exe` / `OralSegCli.exe`，不需要按 §2 安装任何 Python 依赖。
> 交付包自带独立 `runtime/python`（torch 2.11.0+cu128、nnunetv2 2.8.1）与发布权重，冻结默认配置、实际清洁验收结果、
> 已知限制及重建命令只维护在 [1.0.0 交付与验收记录](./delivery_v1.0.0.md)。下文 §1–§12 是源码开发/历史核验记录；
> 其中涉及开发阶段编号的旧表述仅作历史追溯，不代表界面或交付帮助文本。

## 1. 目录结构（本轮新增）

```text
gui_workspace/
├─ .venv/                     # 本地虚拟环境（.gitignore 已排除，不提交）
├─ requirements.txt           # 依赖清单（名字 + 版本下限）
├─ requirements.lock.txt      # 实机验证过的精确版本（pip freeze）
├─ run_gui.py                 # 一键启动脚本
├─ run_cli.py                 # 源码 CLI 入口（OralSegCli 等价）
├─ requirements-inference.lock.txt # 随包独立推理运行时 freeze（82 项）
├─ packaging/                 # PyInstaller specs、build_release.ps1、交付说明/清单生成
├─ docs/
│  ├─ interface_and_file_layout.md    # 公共接口约定 v2（规范 36 类，2026-12-16 更新）
│  └─ environment_and_startup.md            # 本文
├─ src/oral_segmentation/
│  ├─ case_model.py           # CaseModel + 规范 36 类标签语义（1–32 FDI，33–36 非牙）
│  ├─ loader.py               # P1 影像导入与完整性校验
│  ├─ extract.py              # P4 逐元素等值面提取（VTK marching cubes，mm，1:1）
│  ├─ metrics.py              # P5 客观测量（体积/包围盒/连通域/质量自检）
│  ├─ exporter.py             # P6 STL/分元素文件导出 + 水密性校验
│  ├─ undo.py                 # P8 画笔修正的撤销/重做（≥20 步）
│  ├─ session.py              # GUI 会话对象（网格缓存、显隐、笔刷、导出）
│  ├─ inference.py            # P3：现有 coarse+fine 封装（外部 nnU-Net 子进程、组合、校验、报告）
│  ├─ pipeline.py             # run(case_dir) 读已有标签；predict_case(...) 调 P3 返回 CaseModel
│  ├─ synthetic.py            # 合成演示数据（不接触真实患者影像）
│  └─ ui/                     # P7 三视图 + 3D、P8 元素树/面板/异步
├─ scripts/predict_case.py    # P3 无界面推理入口
├─ trainers/nnUNetTrainer_ClassBalancedTooth.py  # fine 自定义 trainer 类定义（不含权重）
├─ tests/                     # pytest：合成数据，不依赖真实病例/GPU
├─ data/ output/ logs/        # 本地目录（.gitignore 已排除）
```

## 2. 安装依赖

```powershell
# 在 gui_workspace 目录下执行
py -3.13 -m venv .venv            # 本机实测：Python 3.13.14
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

网络慢或镜像不通时（本机实测镜像会 `SSL: UNEXPECTED_EOF_WHILE_READING`），换镜像或换工具：

```powershell
uv pip install --python .venv\Scripts\python.exe `
    --index-url https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt
```

## 3. 启动

```powershell
# 空界面，自己在「文件」菜单选病例
.\.venv\Scripts\python.exe run_gui.py

# 直接载入合成演示数据（不读真实患者数据，最快看到界面）
.\.venv\Scripts\python.exe run_gui.py --demo

# 打开病例目录（含 {case_id}_0000.nii.gz 与规范 36 类 {case_id}_seg.nii.gz）
.\.venv\Scripts\python.exe run_gui.py --case-dir data\case001

# 只给影像文件（没有 seg 时只能浏览影像）
.\.venv\Scripts\python.exe run_gui.py --image data\case001_0000.nii.gz --seg data\case001_seg.nii.gz

# 路径约定：仓内目录/文件名全 ASCII；以下真实示例的输入与病例输出均在 ASCII 路径下。
# 外部原始影像、未入库的本地预测请放在 ASCII 绝对路径下（SimpleITK 不兼容中文路径）。
# v2 真实示例：统一 36 类单病例（逐牙来自 fine，上/下颌骨及牙槽管来自 coarse）
.\.venv\Scripts\python.exe run_gui.py `
  --image "D:\nnunet_tf2\raw\Dataset112_ToothFairy2\imagesTr\ToothFairy2F_023_0000.nii.gz" `
  --seg "..\fine_single_case_test_20261216\ToothFairy2F_023_unified36_seg.nii.gz" `
  --case-id ToothFairy2F_023
```

> **不要用 v2 GUI 打开旧版 coarse 0–5 预测。** 旧 2/3 是上颌骨/下颌骨，在 v2 会被正确
> 按数值显示成牙 12/13，造成"颌骨变成牙"的假象；v2 不自动识别旧口径。旧 fine-only
> 32 类文件也不能当统一 36 类导入（它没有 33–36）。

无显示器环境可加 `--offscreen`，配合截图留证：

```powershell
.\.venv\Scripts\python.exe run_gui.py --demo --screenshot output\demo.png --exit-after 3
```

## 4. 界面与操作

| 区域 | 内容 | 操作 |
|---|---|---|
| 左 | 元素列表 | 勾选框切换显隐；双击定位并重置三维视角；**右键元素 →「导出「元素名」模型（STL）」仅导出该元素**；「全部显示/隐藏」批量切换 |
| 中 | 三视图 | 轴位 Z / 冠状位 Y / 矢状位 X；滚轮或滑条翻页；Ctrl+滚轮缩放、Shift+滚轮调窗宽窗位；左键点击设置十字线（三视图联动）；右键拖动平移；方向键/PageUp/PageDown 翻页 |
| 右 | 三维网格 | 鼠标转/平移/缩放；工具栏「重置三维视角」；「剖切显示（轴位）」+ 滑条可剖开看内部；半透明的是"仅作可视化参考"类别 |
| 下 | 客观测量与导出 | 客观测量表、质量自检分、网格校验报告、选择输出目录、导出 STL / 分元素文件（底部按钮、文件菜单、工具栏、Ctrl+E 同一后台链路，实时显示进度百分比）；完成后弹窗列出输出目录与校验结论。真实病例若存在非水密元素会如实提示，仍写出全部文件 |

画笔/橡皮修正：

1. 工具栏选「画笔」或「橡皮」（快捷键 `B` / `E`）；
2. 选目标标签与半径（`[` / `]` 调整半径）；
3. 在三视图里左键拖动涂改；**松开左键记一步**，`Ctrl+Z` 撤销、`Ctrl+Shift+Z` 重做（默认保留 50 步，满足 ≥20 步的修正需求）；
4. 修正后网格会按需重算（`M` 手动重算）。

## 5. 导出布局（遵循接口文档 v2 §4）

```text
output/{case_id}/
├─ {case_id}_seg.nii.gz    # 医师修正后的规范 36 类标签（V20 掩膜补丁的结果，0–36）
├─ mesh/
│  ├─ tooth_11.stl … tooth_18.stl     # 标签 1–8，每颗一个独立三角网格
│  ├─ tooth_21.stl … tooth_28.stl     # 标签 9–16
│  ├─ tooth_31.stl … tooth_38.stl     # 标签 17–24
│  ├─ tooth_41.stl … tooth_48.stl     # 标签 25–32
│  ├─ maxilla.stl                     # 标签 33（上颌骨）
│  ├─ mandible.stl                    # 标签 34（下颌骨）
│  ├─ canal_left.stl                  # 标签 35（左牙槽管）
│  └─ canal_right.stl                 # 标签 36（右牙槽管）
├─ metrics.json            # 逐元素客观测量（体积、包围盒、连通域、质量自检）
├─ check_report.json       # 逐元素水密性/非流形边校验；自交与最小壁厚标为「未验证」
└─ mask_patches.json       # 仅在有修正时写出；人工修正补丁清单（可追溯到切片与体素数）
```

- **整例导出**（底部「导出 STL / 分元素文件」、文件菜单/工具栏「导出 STL / 分元素文件…」、`Ctrl+E`）：写出全部前景元素的独立 STL 及 `metrics.json`、`check_report.json`、修正后的 seg（有修正时另含 `mask_patches.json`）。导出在后台线程执行，底部进度条显示“准备/提取等值面/写出 STL/逐元素校验/写报告”的实时进度与百分比；完成后弹窗显示输出目录、总判定与文件清单。
- **单元素导出（右键元素树）**：在左侧元素树的目标元素行上右键，选择「导出「牙 43」模型（STL）」等，只写出 `mesh/<element_key>.stl`（如 `tooth_43.stl`），并将该元素的校验报告/测量写入该病例输出目录；不会连带导出其他元素。元素隐藏不影响导出；若该病例没有分割标签或正在执行其他后台任务，状态栏会给出提示。
- **输出目录**：源码运行默认 `gui_workspace/output/<case_id>/`；冻结交付版默认 `%LOCALAPPDATA%\OralSeg\output\<case_id>/`（启动参数 `--output-dir` 或环境变量 `ORAL_SEG_OUTPUT_DIR` 可改根目录，底部「选择输出目录…」也可选择导出根目录）。导出失败（权限、磁盘、取消等）会在状态栏与对话框明确报出，不再静默。
- 单位 mm、比例 1:1；每个实际存在的标签输出独立 STL（完整病例 36 个），**不再有 `teeth.stl`**。
- 无界面选择性导出：`export_case.py --case-dir ... --elements tooth_11,tooth_43,mandible`
  或 `session.export(out_dir, elements=["tooth_43"])`。
- 网格水密性按当前二值掩膜如实报告，不自动补洞；真实 F_023 统一输出中部分牙位及上/下颌骨
  仍非水密，详见 §11。水密与否不等于临床精度，自交/最小壁厚仍未验证。

## 6. 测试与命令行工具

```powershell
.\\.venv\\Scripts\\python.exe -m pytest tests -v          # 2026-12-18 本地构建环境：192 通过（含 GUI 导出/进度/右键单元素回归；§12 为环境口径）
.\\.venv\\Scripts\\python.exe scripts\\write_demo_case.py  # 生成规范 36 类合成演示病例到 data\\demo001
.\\.venv\\Scripts\\python.exe scripts\\inspect_case.py --case-dir data\\demo001        # P1 基本信息（尺寸/间距/HU 范围）
.\\.venv\\Scripts\\python.exe scripts\\preprocess_case.py --case-dir data\\demo001     # P2 预处理
.\\.venv\\Scripts\\python.exe scripts\\preprocess_case.py --case-dir data\\demo001 --dry-run   # 只判定覆盖率
.\\.venv\\Scripts\\python.exe scripts\\export_case.py --case-dir data\\demo001   # 无界面导出
.\\.venv\\Scripts\\python.exe scripts\\export_case.py --case-dir data\\demo001 --elements tooth_11,tooth_43,mandible
.\\.venv\\Scripts\\python.exe scripts\\verify_demo.py      # demo 走查：36 独立元素/显隐/撤销/导出/截图校验
.\\.venv\\Scripts\\python.exe scripts\\verify_real_case.py # 真实病例（规范36类统一输出）无界面全链路（P1→P4→P5→P6）
.\\.venv\\Scripts\\python.exe scripts\\shot_stats.py output\\demo_20261215.png   # 截图内容统计
```

P2 的配方来自模型权重包的 `plans.json`（要用 `--plans <plans.json>` 指定，GUI 里对应
「文件 → 选择 nnU-Net plans.json」）；覆盖率阈值在 `config/preprocess.json` 里改。
细节与未验证项见 [P1/P2 实现说明](./p1_p2_implementation_notes.md)。

测试默认用 **offscreen** 平台并且**不创建 VTK 原生窗口**（`conftest.py` 里设置
`QT_QPA_PLATFORM=offscreen`、`ORAL_SEG_DISABLE_3D=1`）；三维视图的真实渲染请用
`run_gui.py` 在有显示器的机器上验证。全部测试只用合成数据，不读患者影像。
测试的临时目录根默认取「**短且可写**」的位置（系统临时目录 → 同卷短目录 → 项目内 `logs/_tmp_tests`，
可用环境变量 `ORAL_SEG_TEST_TMPDIR` 指定），不使用 pytest 的 `tmp_path`：既避开受限环境下系统临时目录不可写，
也避开 Windows MAX_PATH（260）在深层 fake nnU-Net 目录上报 `WinError 206`。

## 7. 当前实现边界（写在明面上，不含糊；v2 更新于 2026-12-16）

| 项 | 状态 |
|---|---|
| 读入**已分割**的规范 36 类 `{case_id}_seg.nii.gz`（0–36）→ 三视图 + 3D + 元素树 + 修正 + 导出 | **已实现并测试**：32 牙位逐颗独立，33–36 非牙分类映射；共 36 元素 |
| **P1 影像导入**（NIfTI 单文件/目录、DICOM 序列、基本信息、坏文件明确报错、中文路径） | **已实现并测试**（含 DICOM 合成序列/坏文件/中文路径及主入口集成）：`loader.py`、`nifti.py`、`pipeline.py`、`scripts/inspect_case.py`。`pipeline.run(..., require_seg=False)`、CLI 与 GUI 可打开无标签纯影像或 DICOM（只可浏览/预处理，不可编辑/导出网格）；真实临床 DICOM 仍待有数据环境复核 |
| **P2 自定义预处理**（覆盖率判定 → 0.30 mm 重采样 → 强度归一化，配方对齐 nnU-Net v2.8.1） | **已实现并测试（2026-12-17 修复复验）**：`preprocess.py`、`config/preprocess.json`、`scripts/preprocess_case.py`、GUI「文件 → 预处理（P2…）」。输出方向为单位旋转、仿射列范数与头信息间距为目标间距；带标签时返回/落盘完整网格标签，裁剪产物保存独立仿射；GUI 所选 `plans.json` 优先于随仓库默认 config。P3（`inference.py`）仍只接收**原始强度** `.nii.gz` 并自行预处理，**不要喂 `*_norm` 产物**；真实病例已验证 P2 raw → P3 可完成规范 36 类输出，与 nnU-Net 内部预处理的逐体素一致性仍未验收 |
| P3 现有预测流程封装（coarse/fine 权重） | **已封装并核验（2026-12-16；2026-12-17 复验 P2 raw 输入，证据见 §12；2026-12-18 加入非牙孤立碎片后处理）**：GUI「文件 → 用现有模型预测新病例…」/ `pipeline.predict_case` / `scripts/predict_case.py` 在外部 nnU-Net 子进程跑既有 coarse+fine，清理、组合并清理非牙碎片后生成规范 36 类 NIfTI 并载入；需本机配置权重所在外部环境（不入库）。fine 的 `nnUNetTrainer_ClassBalancedToothExtended` 定义由仓库随附 `trainers/` 经 `nnUNet_extTrainer` 提供，权重仍从 `nnunet_results` 读取。仅接受已脱敏单个 `.nii.gz`（纯影像 NIfTI 或 DICOM 可先用预处理生成 raw）；不是端到端联合模型，也不是进程内推理库。缺 seg 且不调用预测时默认 `pipeline.run` 仍**明确报错** |
| 预测碎片后处理（2026-12-18） | **已实现并验证**：牙齿清理规则不变；覆盖后对 33–36 做 6-连通清理——上颌骨仅在最大块 ≥10000 体素时保留该块（否则清空），下颌骨/右牙槽管只保留最大块，左牙槽管删除 <1000 体素的碎片。70 例内部验证：上颌骨标准 Dice 0.1497→0.4109、连通块 6437→31；下颌骨 0.9795→0.9822、7704→70；左管 0.5801→0.5814、267→162；右管 0.1124→**0.0280（下降）**、113141→70。右管仍禁用；上颌骨仍有 10/31 输出例 GT 未标注，绝对精度不足。规则与阈值在验证集上选定，未用独立测试集验收、未重训 |
| 旧版 coarse 0–5 直接输入 | **不再支持为默认口径**；与 v2 数值重叠无法自动识别，旧文件需重新预测/显式转换或查看 v1 历史版本 |
| 逐颗牙独立选择/显隐/导出 | **已实现**：32 个独立元素、独立 STL；不表示每个牙位都达到临床精度 |
| 逐牙/骨/管精度 | **由模型验证决定，不是 GUI 保证**：GUI 仍仅对下颌骨标“承诺精度”，牙齿标“精度因牙位而异、不作临床精度承诺”，33/35/36 仅可视化。70 例验证：逐牙标准宏平均 .728/仅存在牙平均 .859 且病例间不稳；上颌骨有标注例均值 .476 且无故输出；左/右牙槽管 .580/.112；统一 36 类不是整体达标 |
| P3 结构化复核标记 | 已实现 `NO_TEETH_PREDICTED`（清理后无任何牙标签时界面/报告提示）；只表示空输出风险，**无标记不等于正确**，也不作诊断或精度验收 |
| 网格自交、最小壁厚检查 | **未实现**，`check_report.json` 里标为「未验证」 |
| 各向异性输入的分轴重采样、与 nnU-Net 的逐体素一致性比对 | **未验证**（本仓库数据是 0.3 mm 各向同性，走不到该分支）；交付版已验证 0.6→0.3 mm 各向同性放大重采样可运行且输出头间距/方向正确 |
| PyInstaller Windows 交付包（v1.0.0） | **已构建并清洁环境实跑**：GUI+CLI 冻结 exe、随包独立推理运行时与发布权重；临时移走旧训练 venv 与 `D:\nnunet_tf2` 后真实病例 P2→P3→显示通过。详见 [交付记录](./delivery_v1.0.0.md)；未做临床精度、CPU 推理、签名安装程序或真实临床 DICOM 验收 |
| 打印执行（FU3.3）、口扫采集（FU1.1）、设备重传 | 设计保留，不在原型范围 |

## 8. 医疗边界（界面常驻）

> 本系统输出为三维模型与几何测量结果，仅供修复体设计与 3D 打印参考，不构成诊断结论。临床决策须由具备资质的医师作出。

- `RELIABLE` 仅包含 `34`（下颌骨）；上颌骨、左右牙槽管（33/35/36）标“仅可视化、精度未承诺”。
- 32 个牙位是独立标签，可单独选择/导出，但**仅表示接口能力**，不代表逐牙精度均已可靠或可临床使用。
- 当前预测封装的骨/管部分来自 coarse：历史单例 F_023 上颌骨 Dice 0.7438、下颌骨 0.9791、
  左/右牙槽管 0.5901 / 0.0933，不能代表总体。70 例验证旧基线：上颌骨仅 GT 标注 22 例均值 0.4762（标准口径 0.1497，且 48 例无标注时也输出）、下颌骨 0.9795、左/右牙槽管 0.5801 / 0.1124（右管 70/70 例 <0.5）。2026-12-18 碎片后处理后（内部验证集，规则在验证集选定、未经独立测试）：上颌骨标准口径 0.4109 / 有标注例均值 0.5977 / 中位 0.8020，但仅 31/70 例输出且其中 10 例 GT 未标注，1 例有标注例被清空、4 例保留块与 GT 不重叠；下颌骨 0.9822（最差 0.9506）；左管 0.5814；右管 **0.0280（下降，仍禁用）**。碎片减少≠精度达标：上颌骨与牙槽管（尤其右）仍不可用于避让、手术或临床决策；逐牙来自 fine 清理后预测（F_023 单例均 Dice 0.96602；70 例原始/后处理标准平均 Dice 0.65195 / 0.72753），存在个别空输出/错位/误报病例，均非临床定稿。详见 [70 例统一 36 类批量核验报告](../../unified36_validation_report.md)（含第 0 节 2026-12-18 更新）。

## 9. 与接口文档 v2 §4 的同步

接口文档 v2 已反映基线升级：`{case_id}_seg.nii.gz` 为 0–36 规范标签，`mesh/` 按
`ELEMENT_KEYS` 输出独立 `tooth_11`…`tooth_48` 与非牙四类 STL；`check_report.json`
（水密性/非流形边；自交、最小壁厚未验证）与有修正时才生成的 `mask_patches.json`
已写入 §4。后续若改变网格命名或公共标签，仍按接口文档 §5 先组内确认并同步测试/实现。

## 10. 本机环境核验与实跑记录（2026-12-15；v1 coarse 阶段历史，已由 §11 取代）

> 目的：把"这台机器上真的能跑"这件事写死，别人接手不用再猜。全部命令都在 `gui_workspace` 下执行。
> 本节保留 v1 当时的测试计数与跳过原因；当时检出目录含中文，仓库已于 2026-12-16 统一改为 ASCII 路径，当前复验见 §11。

**环境**：`.venv` 用 `py -3.13 -m venv .venv` 新建（**本机原先没有 .venv**），Python **3.13.14**；
依赖用 uv + 阿里云镜像装（`uv pip install --index-url https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt`）
——**清华源当时 SSL 不通**（`SSL: UNEXPECTED_EOF_WHILE_READING`），默认 PyPI 能通但很慢。
装完逐条比对 `requirements.lock.txt`：PySide6 6.12.1 / shiboken6 6.12.1 / vtk 9.7.2 / pyvista 0.49.3 /
pyvistaqt 0.14.1 / numpy 2.5.5 / scipy 1.18.1 / nibabel 5.5.0 / SimpleITK 2.5.8 / pytest 9.2.0 —— **完全一致**。

**测试**（`python -m pytest tests -q`）：**101 passed, 1 skipped**，10.1 s。
被跳过的是 `tests/test_nifti.py:56`（非 ASCII 路径用例，本机项目目录是中文，属预期跳过，不是失败）。
日志：`logs/pytest_run_20261215.txt`。

**demo 实跑**（有显示器，真窗口渲染）：

```powershell
.\.venv\Scripts\python.exe run_gui.py --demo --screenshot output\demo_20261215.png --exit-after 6
```
→ `output\demo_20261215.png`（主窗口 2520×1470）与 `output\demo_20261215_3d.png`（三维 788×826，**VTK 渲染正常**）。
日志：`logs/demo_run_20261215.txt`。

**走查脚本**（不用眼睛也能判定界面对了）：`scripts\verify_demo.py` —— 装配 + 真实交互（显隐→画笔→撤销→重做→导出）+ 截图/导出物校验，**全项通过**。
它同时把导出写进 `output\demo_check\demo001\`（`demo001_seg.nii.gz`、`metrics.json`、`check_report.json`、
`mask_patches.json`、`mesh\*.stl` 五个）。

**真实病例实跑**（合成数据之外的链路，之前没人验过）：

```powershell
.\.venv\Scripts\python.exe run_gui.py `
  --image "D:\nnunet_tf2\raw\Dataset112_ToothFairy2\imagesTr\ToothFairy2F_023_0000.nii.gz" `
  --seg  "coarse_single_case_test_20261214\ToothFairy2F_023_seg.nii.gz" `
  --case-id ToothFairy2F_023 --output-dir output\real_case `
  --screenshot output\real_20261215.png --exit-after 30
.\.venv\Scripts\python.exe scripts\verify_real_case.py      # 无界面全链路 P1→P4→P5→P6
```

实测：读入 **9.5 s**（影像 52 MB，274×410×410，HU −1000~3071）、提网格+导出 **10.7 s**；
`mesh\mandible.stl` 36.7 MB / 752,370 面。`verify_real_case.py` 的输出见 `logs/verify_real_case_20261215.txt`。

**两条必须记住的实测结论**

1. **水密性随病例而变，GUI 只如实报告**：F_023 上 `teeth / maxilla / mandible` 不水密（开放边 1198 / 4656 / 654），
   `canal_left / canal_right` 水密 —— 与 CDR 记录的患者 A（牙齿水密、下颌骨/上颌骨不闭合）**不矛盾**，
   因为开口取决于哪些结构贴到了视野边界。修复手段（掩膜四周补 3 体素再 marching cubes）
   在 `_make_printable.py` / `trial_print\sealing_report.md`，**未接入 GUI**（属 P6 未闭合项）。
2. **坐标约定**：ToothFairy2 的 NIfTI 是 **LPS** 朝向（nibabel `aff2axcodes = ('L','P','S')`，
   affine 对角 (−0.3, −0.3, +0.3)）。GUI 的 STL 在 **LPS / 索引空间**（实测 STL 包围盒
   X[9.2,108.8] Y[10.1,122.7] Z[0.0,78.2] ≡ 掩膜索引空间 X[9.3,108.6] Y[10.2,122.7] Z[0.0,78.0]），
   与 SimpleITK/ITK 物理坐标一致，**与 CDR trial_print的坐标约定一致**；
   但在 **3D Slicer（RAS 显示）里与影像叠加时 X/Y 会镜像** —— 核对/算偏差前要把 STL 的 (x,y) 取反，
   或按 NIfTI affine 变换。**打印本身不受影响**（导出的 STL 自洽）。GUI 的 `metrics.json`
   已在 `quality.warnings` 里写明"direction 不是单位阵…原型已知限制"。

**本轮新增的核验脚本**（都在 `scripts/`）：`verify_demo.py`（demo 走查 + 截图统计）、
`verify_real_case.py`（真实病例无界面全链路）、`shot_stats.py`（截图内容统计，留证用）。

## 11. v2 规范 36 类基线核验（2026-12-16）

> 本节为当前有效核验；§10 是 v1 coarse 阶段历史记录。全部命令在 `gui_workspace` 下用同一 `.venv`（Python 3.13.14）运行。

**自动化测试**：仓库统一为 ASCII 路径后，`python -m pytest tests -q` → **107 passed**（11.72 s，0 跳过；原先因中文检出路径而跳过的 ASCII 路径专项已实际执行通过）。迁移前在原中文路径为 106 passed, 1 skipped；差异仅来自检出位置，没有删减测试。建议把仓库 clone 到全 ASCII 的绝对路径（如 `D:\oral-segmentation-system-2026`）；仓库内相对路径已全部 ASCII，但 Windows 上 SimpleITK 直接打开外部中文病例路径仍不兼容，GUI 默认经 nibabel 读取。
新增/迁移断言覆盖：v2 `LABEL_SCHEME=canonical36`、1–32 每牙唯一导出键与32色、33–36 非牙映射、
同值异义回归（`label_name(2/3/4/5)` 必须是牙 12/13/14/15）、`RELIABLE={34}`、`VISUAL_ONLY={33,35,36}`、
35/36 牙位单个连通域、单颗牙独立选择/导出、画笔 36 项、三视图/元素树/主窗口文案和导出 36 个 STL。

**合成体模与 demo 走查**：合成体模已升级为规范 36 类（32 个独立示意牙位 + 上颌骨 + 下颌骨 + 左右牙槽管；
仅覆盖标签空间与流程，不是精确解剖或精度依据）。`scripts/verify_demo.py` 全项通过：
元素树 36 项（下属 32 牙 + 上颌骨 + 下颌骨 + 左右牙槽管）、3 个分组含“逐颗牙（FDI 独立标签，可分别选择/导出）”、
显隐/画笔/撤销/重做正常、导出 `mesh/` 恰为 **36 个独立 STL**（`tooth_11`…`tooth_48` + 4 非牙，无 `teeth.stl`），
`metrics.json` 含 `quality.label_scheme="canonical36"`；生成的新 demo 主窗口/三维截图经统计为有内容
（2520×1928 / 788×1362）。输出写临时核验目录，未把合成数据提交 Git。

**真实病例实跑（ToothFairy2F_023 + 规范36类统一输出）**：

```powershell
.\.venv\Scripts\python.exe scripts\verify_real_case.py --out D:\nnunet_tf2\eval\gui_real_unified36_check
# 实测：P1 读入并完成指标约 16.2 s；提网格 + 导出约 6.1 s（实际输出 36 个独立 STL）
# ASCII 路径统一后复验（2026-12-16，默认相对路径 ../fine_single_case_test_20261216，P1 16.5 s、P4/P6 6.1 s）：退出码 0，仍为 36 个独立 STL、21 水密 / 15 非水密
.\.venv\Scripts\python.exe run_gui.py --image "D:\nnunet_tf2\raw\Dataset112_ToothFairy2\imagesTr\ToothFairy2F_023_0000.nii.gz" `
  --seg "..\fine_single_case_test_20261216\ToothFairy2F_023_unified36_seg.nii.gz" `
  --case-id ToothFairy2F_023 --screenshot D:\nnunet_tf2\eval\gui_real_v2_20261216.png --exit-after 8
```

- P1 读入真实影像/统一标签成功：shape `(274,410,410)`、间距 0.30 mm、uint8 取值 **0–36** 全出现、`label_scheme=canonical36`、前景元素 36。
- P5 对每颗牙独立给出体积/包围盒/连通域（FDI 11–48 与 33–36 名称/顺序正确），`RELIABLE` 仅下颌骨；牙齿提示为“逐牙独立，精度因牙位而异”。
- P4/P6 为真实病例成功写出 **36 个独立 STL**：`tooth_11…tooth_48` 与 `maxilla/mandible/canal_left/canal_right`；本轮真实 GUI 启动、三视图/元素树/三维渲染窗口截图成功（主窗口 2520×1928、三维 788×1362，统计均为有内容）；自交/最小壁厚仍未验证。
- **水密性如实报告**：本病例 36 个元素中 21 个当前二值等值面水密（19 颗牙 + 左右牙槽管）、15 个非水密（13 颗牙 + 上颌骨/下颌骨）；`check_report.json` 总体不声称可交付，需后续封口/修网格，不属本次标签适配范围。
- **模型质量没有因 GUI 更新而改变**：牙的 Dice 与骨/牙槽管限制见 `../fine_single_case_test_20261216/test_notes.md`；其中牙槽管（尤其右）弱，应仅作查看。测试脚本只读取该真实病例作离线核验，未把它写入自动化测试或提交到仓库。

## 12. P3 现有预测流程封装核验（2026-12-16，v2.1）

> 当前有效的 P3 核验。本节证明**流程能跑通且产物符合规范 36 类**，不证明临床精度，也不把 GPU 推理说成逐字节可复现。

**自动化测试（合成数据/假后端，不加载权重、不启动 GPU）**：中文父目录工作副本 `pytest tests -q` → **131 passed, 1 skipped**；全 ASCII 检出用同一已装依赖的 Python 3.13 解释器、在该检出目录运行 → **132 passed**（原先仅中文父目录跳过的非 ASCII 路径用例在 ASCII 检出实际通过）。新增 25 项 `test_inference.py` 覆盖组合规则、配置/随附 trainer 预检、保护已有输出、Unicode 最终写出、回读及几何失败、两阶段编排、失败/取消、无牙标记、自动唯一目录与 `CaseModel` 交接；`test_ui_smoke.py` 的预测用例走主窗口预测动作与 QThread（假后端），验证状态提示和可继续编辑。

**运行环境**：GUI `.venv` 不安装 torch/nnU-Net；外部训练环境的 Python 与已解压的两模型权重才是真实推理后端。本节首次核验使用本机 `D:\nnunet_tf2\results` 中的权重；当前 P3 默认调用的同一组 coarse `checkpoint_best.pth` + fine `checkpoint_final.pth` 及推理配置现已通过 GitHub Release [`coarse-fine-unified36-v1.0`](https://github.com/1e4-hub/oral-segmentation-system-2026/releases/tag/coarse-fine-unified36-v1.0) 分发（仍不进入 Git，也不随 GUI `.venv` 打包）。下载校验、解压结构及配置步骤见 [仓库权重接入说明](../../../model_weights_integration.md)，发布包自身的真实推理验收见本节 12.1。本机配置放在被 Git 忽略的 `logs/inference.local.json`（字段示例；按各自环境填写）：

```json
{
  "_note": "仅本机配置，不提交；路径必须指向实际存在的外部环境与 nnU-Net 数据根",
  "nnunet_python": "<外部训练环境>/Scripts/python.exe",
  "nnunet_results": "D:/nnunet_tf2/results",
  "nnunet_raw": "D:/nnunet_tf2/raw",
  "nnunet_preprocessed": "D:/nnunet_tf2/preprocessed",
  "device": "cuda"
}
```

**首次失败与修复（部署时需知道）**：coarse 使用内置 `nnUNetTrainer`，本机实跑正常；fine 的最终权重由扩展自定义 trainer 训练，首次在另一训练环境推理时报 `Could not find requested nnunet trainer nnUNetTrainer_ClassBalancedToothExtended`，失败的 `prediction_report.json` 正确标为 `failed` 且保留已成功的原始 coarse。nnU-Net 支持 `nnUNet_extTrainer` 外部搜索目录，因此把训练工作区的原始自定义类定义随 GUI 放入 `trainers/nnUNetTrainer_ClassBalancedTooth.py`（仅训练类源码、不含权重）；适配器为子进程设置 `nnUNet_extTrainer`，未改系统 site-packages。默认即用随附目录，`nnunet_ext_trainer`/`ORAL_SEG_NNUNET_EXT_TRAINER`/`--ext-trainer` 可覆盖。其他机器仍需正确的外部 nnU-Net 版本、权重与预处理目录。启动前预检会检查 trainer 目录存在且包含所需类名；类是否可导入、构造及权重兼容最终由真实推理验证。

**真实案例实跑（ToothFairy2F_023；图像 274×410×410、0.30 mm、int16；本机 RTX 5060，CUDA，未启 low-vram）**：

1. **CLI 真实端到端成功**：用已装 GUI 依赖的同一 Python 3.13 解释器（位于原工作副本的 `.venv`；本机 ASCII 检出未重复建环境）调用 `scripts/predict_case.py --image <原始病例目录>\ToothFairy2F_023_0000.nii.gz --out <本地 ASCII 输出目录>`；真实推理使用的是外部训练环境的 nnU-Net 与权重，不是 GUI `.venv`。报告 `status="completed"`：coarse 98.4 s、fine 117.0 s（真实两模型依次运行）、组合约 14.7 s、进程内合计 231.1 s；CLI 总墙钟 247.8 s（还含外部进程结束后 P1 读入/指标等）。输入字节副本与原图一致；最终 `{case_id}_seg.nii.gz` 为 uint8、`(Z,Y,X)=(274,410,410)`、取值 0–36 全部合法，前景标签 1–36 全部出现，`quality.flags=[]`（该病例不是空牙输出；无标记不等于准确）。报告输出的文件 SHA-256 `6ff21cb7b49bbd975fa32594bd96bb38e2a97408de4853b48ee418a27b7bf3a0` 与实际文件一致。
2. **独立复算组合一致**：把该次保留的 `raw/coarse` 与 `raw/fine` 交给独立的 SimpleITK 脚本 `assignment1/training_workspace/00_scripts/25_compose_unified36.py`（仓库根路径），再与封装最终数组比较：**0 体素差异**。封装内组合是既有规则的代码实现，不是新训练；gzip 写出器不同会导致文件字节哈希不同，比较应以数组/几何为准。
3. **GUI 真实后台入口成功**：在真实 `MainWindow` 调用 `predict_file(真实影像)`（与菜单动作最终槽函数相同；文件对话框选择和点击动作由冒烟测试覆盖），由 `FunctionWorker/QThread` 调真实 `pipeline.predict_case`；为无人工干预验收使用 **offscreen 且关闭原生 VTK 三维窗口**（本轮验证会话装配/状态/三视图，不新增真实 3D 渲染证据；历史 GUI 三维渲染见 §11）。自动新建 `<GUI 工作区>/output/predictions/ToothFairy2F_023_prediction/`，后台期间界面进度心跳正常，完成后 worker 结束、动作重新可用。载入真实 `CaseModel`：`data_origin=model_prediction:existing_coarse+fine_offline`、预测状态 `completed`、`flags=[]`、uint8、`(274,410,410)`、36 个前景元素；状态栏显示「已载入预测病例 ToothFairy2F_023（现有 coarse+fine 离线组合，需人工复核）」，信息区显示模型来源、33–36 仍来自 coarse 及验证边界。没有模态错误；主窗口截图留存于未入库的本地 `D:\nnunet_tf2\eval\p3_real_verify_20261216\gui_real_predicted.png`（2500×1209）。报告 coarse 99.2 s、fine 116.1 s、组合 14.6 s、进程内合计 231.1 s；从后台启动到会话可用的墙钟 264.5 s。最终文件 SHA-256 `4c811ce1f80a2b4eefae868efb1095c5d52372e491e0cb8f1545427d6e5710cd` 与报告一致；GUI 原始两路输出同样经独立脚本复算，与封装最终数组 **0 体素差异**。

**复跑差异必须如实说明**：两次真实运行都成功且标签稳定，但原始模型重跑并非逐体素相同：CLI 与 GUI 的原始 coarse 相差 79 体素、原始 fine 相差 148 体素，最终统一标签相差 210 体素（约 366 万前景体素，前景硬 Dice≈0.999974）。CLI 最终数组与此前归档的历史统一文件相比差 225 体素（硬 Dice≈0.999972），GUI 相比差 231 体素（≈0.999971）；新 raw coarse 与此前归档的原始 coarse 也有 87 体素差异。原因很可能是 GPU 推理/TTA 的浮点非确定性，未进一步隔离；因此**封装只保证“固定原始预测 → 清理/组合/标签写入”的确定性，不保证重新跑原始模型得到相同字节哈希或完全相同体素**。这属于数值波动提示，不应当作精度结论；单病例历史 Dice 也不等同于新一次运行的精确重算值。

**未由此验证的事项**：本节记录的是 2026-12-16 的 P3-only 封装证据，当时 P2/DICOM 尚未接入，现已由 §7 及 [P1/P2 实现说明](./p1_p2_implementation_notes.md) 的 2026-12-17 修复复验补充；仅实测单个 ToothFairy2 NIfTI 和合成自动测试，未验证人工在文件对话框选文件的真实点击流程、真实 GPU OOM 回退或大样本临床精度。`--low-vram` 的 `--not_on_device` 传参存在于实现/测试范围，未在真实显存不足场景实跑。患者影像、原始预测和报告证据均留在未入库的工作/评估目录，不进入 Git；公开权重只通过上述 Release 资产发布。

### 12.1 发布包独立验收（2026-12-16）

用发布载荷（打包前的独立 ASCII 暂存目录，脱离本机原 `results`；zip 打包后重新解压到另一目录，核对 11 个文件与暂存载荷逐字节/哈希一致，CRC 与整体 SHA-256 通过）作推理验证：仅将 `ORAL_SEG_INFERENCE_CONFIG` 指向测试 JSON，把 `nnunet_results` 设为该载荷根、`nnunet_raw`/`nnunet_preprocessed` 设为两个空目录，并显式 `--ext-trainer` 指向载荷自带 `trainers/`。使用同一外部环境与 `scripts/predict_case.py` 对 `ToothFairy2F_023` 真实运行：**CLI 退出码 0，报告 `status="completed"`、`flags=[]`**；coarse 98.2 s、fine 115.5 s、组合/写出 11.8 s（进程内合计 226.6 s），CLI 总墙钟 242.9 s；最终 `uint8 (274,410,410)`、0.30 mm、前景标签 1–36 全部出现，文件 SHA-256 `82fc13c6cc5dfda2fcaa0c2053380c3a508c1823a8e766617242a0aac754dbe4`。这验证发布权重、配置和自定义 trainer 自包含可推理（单病例、单环境）；空 `raw/preprocessed` 只表示此推理流程不需原始训练数据（该历史时点 P2 尚未接入；2026-12-17 已修复并复验 P2 raw 输入）。详细接入步骤见 [权重接入说明](../../../model_weights_integration.md)。
