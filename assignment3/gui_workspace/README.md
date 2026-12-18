# OralSeg GUI 工作区（Windows 桌面版）

> **ASCII 路径约定（2026-12-16）**：仓库受版本控制的路径已全部改为 ASCII（本目录 `assignment3/gui_workspace/`，接口文档 `docs/interface_and_file_layout.md`，环境文档 `docs/environment_and_startup.md`）。Windows 下 SimpleITK 不兼容中文路径，请把仓库检出到全 ASCII 的绝对路径；旧路径→新路径见仓库根 [README](../../README.md)。本地未入库的病例产物也建议迁移到 ASCII 目录。

这是 OralSeg 桌面版（图形界面 + 命令行）的协作根目录，**版本 1.0.0、接口 v2**。
界面原生适配规范 36 类统一输出（32 个 FDI 牙位各自独立 + 上颌骨/下颌骨/左右牙槽管），
支持 NIfTI/DICOM 导入与纯影像导入、覆盖率判定、0.30 mm 重采样与归一化，
并可调用已训练的粗/细两阶段模型经确定性清理、覆盖与碎片后处理生成规范 36 类 NIfTI，
再由现有会话作为普通 `CaseModel` 载入（文件 →「用现有模型预测新病例…」）。这不是新的端到端联合模型。
用户操作与帮助见 [环境与启动](./docs/environment_and_startup.md) 和 [1.0.0 交付与验收记录](./docs/delivery_v1.0.0.md)。

> **1.0.0 交付（2026-12-17 首版；2026-12-18 更新，版本号仍为 1.0.0）**：已用 PyInstaller 打包 Windows 便携目录
> `dist/OralSeg-1.0.0-win64/`（`OralSeg.exe` 图形界面 + `OralSegCli.exe` 命令行），并发布到 GitHub Release
> [`oralseg-win64-v1.0.0`](https://github.com/1e4-hub/oral-segmentation-system-2026/releases/tag/oralseg-win64-v1.0.0)
> （因单资产 2 GiB 上限分成 3 个 zip part，合并与校验方法见交付记录 §8.5）。随包携带独立推理运行时与发布权重，
> 不依赖云容器、已有 Python/venv 或本机 nnU-Net 配置。2026-12-18 修复并重建了全部导出入口（整例 STL、
> 进度条、元素列表右键单元素导出），加入预测结果孤立碎片后处理并更新全部用户可见帮助/提示文本。版本、构建命令、
> 实测证据与未验收边界见 [1.0.0 交付与验收记录](./docs/delivery_v1.0.0.md)；交付目录与权重被 `.gitignore` 排除，不进 Git。

> **兼容性提醒（v1 → v2）**：v1 的 coarse 0–5 已停用。旧标签 2/3/4/5 是上颌骨/下颌骨/
> 左右牙槽管，在 v2 里数值 2/3/4/5 却是 FDI 12/13/14/15 四颗牙；两套口径数值重叠、
> 无法自动判定。**不要直接把旧 coarse `*_seg.nii.gz` 交给 v2 界面**，请改用规范 36 类
> 统一输出（由预测入口生成，或使用已归档的统一文件）；软件不自动识别旧口径文件。
> 当前预测仍为逐牙模型 + 颌骨/牙槽管模型的组合，不是单一端到端 36 类模型；
> 70 例验证显示下颌骨较稳、逐牙病例间不稳、上颌骨与右牙槽管不可靠。2026-12-18 起组合后处理
> 会清理 33–36 的孤立碎片（详见 `../unified36_validation_report.md` 第 0 节）：下颌骨与上颌骨
> 基本消除碎块、左牙槽管略净收益，但右牙槽管 Dice 由 0.112 降至 0.028（仍不可用），
> 上颌骨仍只有 31/70 例有输出且其中 10 例 GT 未标注，绝对精度未达临床可用。当前两枚权重的公开下载、校验与配置方式见
> [权重接入说明](../../model_weights_integration.md)（GitHub Release `coarse-fine-unified36-v1.0`；权重不进入 Git 或 GUI 虚拟环境）。

开始开发前先读 [接口与文件目录约定](./docs/interface_and_file_layout.md)（**v2**）。该文档整理
`CaseModel`、模块边界、规范 36 类标签语义和病例文件布局；修改公共字段或标签口径前，
先按文档 §5 在组内确认，再同步改文档和代码。

## 目录结构

```text
gui_workspace/
├─ config/
│  └─ preprocess.json           # P2 配方与覆盖率阈值（配置文件化）
├─ packaging/                  # PyInstaller specs、build_release.ps1、交付说明/清单生成脚本
├─ docs/
│  ├─ interface_and_file_layout.md      # 公共接口约定 v2（规范 36 类，勿单方面改动）
│  ├─ environment_and_startup.md         # 依赖安装、启动命令、操作说明、实现边界
│  ├─ p1_p2_implementation_notes.md      # P1/P2：实现范围、配方来源、未验证项
│  ├─ delivery_v1.0.0.md                 # 环境/接口冻结、PyInstaller 打包、清洁环境验收与边界
│  └─ independent_review_and_remediation_log.md  # v1 阶段历史记录（逐牙语义以 v2 为准）
├─ scripts/
│  ├─ inspect_case.py            # P1：打印基本信息（尺寸/间距/HU 范围）
│  ├─ preprocess_case.py         # P2：覆盖率判定 + 0.30 mm + 强度归一化
│  ├─ export_case.py             # P6：无界面导出逐元素 STL/分元素文件
│  └─ write_demo_case.py         # 生成规范 36 类合成演示病例
├─ src/
│  └─ oral_segmentation/
│     ├─ case_model.py           # 公共病例对象 CaseModel，按接口文档实现
│     ├─ nifti.py                # NIfTI 读写后端（nibabel 优先，避开中文路径坑）
│     ├─ loader.py               # P1：影像导入（NIfTI/DICOM）+ 完整性校验 + 基本信息
│     ├─ preprocess.py           # P2：覆盖率判定 + 重采样 0.30 mm + 强度归一化
│     ├─ extract.py              # P4：逐元素等值面提取（VTK，mm，1:1）
│     ├─ metrics.py              # P5：客观测量（体积/包围盒/连通域/质量自检）
│     ├─ exporter.py             # P6：STL/分元素导出 + 水密性校验
│     ├─ session.py              # GUI 会话对象（网格缓存、显隐、笔刷、导出）
│     ├─ undo.py                 # P8：画笔修正的撤销/重做（≥20 步）
│     ├─ inference.py            # P3：现有 coarse+fine 流程封装（子进程调用、确定性组合、校验/报告）
│     ├─ pipeline.py             # 后端串联：run(case_dir) 读取已有标签；predict_case(...) 调 P3 并返回 CaseModel
│     ├─ resources.py            # 源码/PyInstaller 运行时只读资源、可写输出、随包运行时与模型路径解析
│     ├─ version.py              # APP_VERSION=1.0.0、INTERFACE_VERSION=v2、报告 schema 常量
│     ├─ cli.py                  # 冻结 CLI 子命令 version/inspect/preprocess/predict/export
│     ├─ synthetic.py            # 合成演示数据（不接触真实患者影像）
│     └─ ui/                     # P7/P8：主窗口、三视图切片、3D 网格、元素树、测量导出面板
├─ tests/                        # pytest：全部使用合成数据
├─ requirements.txt              # 依赖清单（版本下限）
├─ requirements.lock.txt         # 本次 PyInstaller 构建实际 GUI 环境精确版本（59 项）
├─ requirements-inference.lock.txt # 随包独立推理运行时精确版本（82 项）
├─ run_cli.py                    # 源码命令行入口（OralSegCli 等价）
├─ run_gui.py                    # 一键启动脚本
├─ scripts/predict_case.py       # 无界面调用 P3 封装（需本机配置外部 nnU-Net 环境）
├─ trainers/nnUNetTrainer_ClassBalancedTooth.py  # fine 自定义 trainer 类定义（经 nnUNet_extTrainer 加载；不含权重）
├─ data/                         # 本地输入，仅存放获准使用的数据
├─ output/                       # 本地病例处理结果
└─ logs/                         # 本地运行日志
```

`data/`、`output/`、`logs/` 和虚拟环境是本地目录，已由仓库 `.gitignore` 排除，不要提交患者影像或病例输出。

## 分工与技术边界

| 模块 | 负责人 | 协作接口 |
|---|---|---|
| P1 `loader.py`、P6 `exporter.py` / `mesh_check.py` | 金梓冀 | P2、P3、pipeline |
| P2 `preprocess.py`、P5 `metrics.py` | 郑东旭 | `CaseModel`、P3 |
| P3 `inference.py`、P4 `extract.py`、pipeline 集成 | 李霁早 | `CaseModel`、P1/P2/P5/P6 |
| P7/P8 `ui/` | 陈怡臻 | `CaseModel`、pipeline、P5/P6 |

GUI 技术基线为 PySide6 + PyVista/VTK；长耗时任务放到 `QThread`，通过信号返回进度、结果、错误和取消状态，主线程不得执行推理。**依赖版本和启动命令已确定**：见 [环境与启动](./docs/environment_and_startup.md)，实机验证过的精确版本记录在 `requirements.lock.txt`。

## 本轮实现情况（P7 结果呈现 + P8 交互与流程，v2 规范 36 类）

| 交付项 | 状态 | 位置 |
|---|---|---|
| P1 影像导入（NIfTI 单文件/目录、DICOM 序列、基本信息、坏文件明确报错、中文路径） | 已实现并测试；`pipeline.run(..., require_seg=False)`、CLI 与 GUI 可打开无标签纯影像或 DICOM（只可浏览/预处理，不可编辑/导出网格） | `src/oral_segmentation/loader.py`、`nifti.py`、`pipeline.py`、`scripts/inspect_case.py` |
| P2 预处理（覆盖率判定 → 0.30 mm 重采样 → 强度归一化，配方对齐 nnU-Net v2.8.1） | 已实现并测试；修复各向异性输出仿射/方向/头间距、零背景带标签 shape 不一致、裁剪产物仿射、缺标签入口、GUI 忽略所选 plans 等问题；细节见 [P1/P2 实现说明](./docs/p1_p2_implementation_notes.md) | `src/oral_segmentation/preprocess.py`、`config/preprocess.json`、`scripts/preprocess_case.py` |
| 左元素树（分组显隐、体积/三角面、逐颗 FDI 独立选项与说明、医疗边界提示） | 已实现：规范病例 36 个元素；牙齿 32 个独立项，不再有合并类/占位；**右键元素可单独导出该元素 STL（不连带其他元素）** | `src/oral_segmentation/ui/element_tree.py`、`ui/main_window.py`、`session.py` |
| 标签映射与质量边界（0–36；逐牙 `tooth_11`…`tooth_48`、非牙 `maxilla/mandible/canal_left/canal_right`） | 已实现 | `src/oral_segmentation/case_model.py`、`loader.py`、`metrics.py` |
| 中三视图（轴位/冠状位/矢状位切片、翻页、十字线联动、逐标签叠加/显隐） | 已实现 | `src/oral_segmentation/ui/slice_view.py` |
| 右三维网格（PyVista/VTK 嵌入 Qt、分元素显隐、剖切；逐牙+下颌骨不透明，骨/管半透明） | 已实现 | `src/oral_segmentation/ui/view3d.py`（剖切入口在主工具栏） |
| 画笔/橡皮修正 + 撤销重做（默认 50 步，满足 SSR-4.6 ≥20 步；画笔可选全部 36 个前景标签） | 已实现 | `src/oral_segmentation/ui/slice_view.py`、`ui/main_window.py`、`undo.py` |
| 底部客观测量与导出按钮（逐元素 STL、`metrics.json`、校验报告） | 已实现并修复（2026-12-18）：底部按钮、文件菜单/工具栏/Ctrl+E 同一后台导出链路，写入当前输出目录；导出时底部进度条实时显示百分比与阶段（准备/提取等值面/写出 STL/校验/写报告）；支持仅导出选中的单颗牙 key（如 `tooth_43`），无 `teeth.stl` | `src/oral_segmentation/ui/metrics_panel.py`、`ui/main_window.py`、`exporter.py`、`session.py` |
| 异步任务（载入/预测/提网格/导出走 QThread，界面不卡死） | 已实现；预测进度回调在取消时抛异常并终止nnU-Net子进程 | `src/oral_segmentation/ui/workers.py`、`inference.py` |
| **P3 现有预测流程封装**（coarse 5 类 + fine 32 牙位 → 清理/映射/覆盖 → 规范 36 类） | 已实现并核验：外部 nnU-Net 子进程适配、随附自定义 trainer 供 fine 载入、ASCII 暂存/Unicode 输出、标签/几何回读校验、保留原始两路预测与报告、已有输出保护、无牙等复核标记；GUI 文件菜单/工具栏入口与 CLI。2026-12-18 增加非牙孤立碎片后处理（上颌骨最大块且 ≥10000 体素否则清空、下颌骨/右牙槽管只留最大块、左牙槽管去 <1000 体素碎片；报告记录阈值/规则指纹/清理统计）。真实推理证据与边界见 [环境与启动](./docs/environment_and_startup.md) §12 | `src/oral_segmentation/inference.py`、`pipeline.py`、`scripts/predict_case.py`、`trainers/` |
| 一键启动 + 合成演示数据 | 已实现；合成体模含全部 36 个独立前景标签（仅流程演示，不真实解剖/精度结论） | `run_gui.py`、`src/oral_segmentation/synthetic.py` |
| **v1.0.0 交付打包**（Windows x64 便携目录） | 已实现并实测：PyInstaller 6.22.3 onedir 冻结 GUI/CLI；随包独立 Python 3.13 + PyTorch 2.11 cu128 + nnU-Net 2.8.1 + 发布权重；交付目录约 6,627 MiB，详见 [1.0.0 交付记录](./docs/delivery_v1.0.0.md) | `packaging/`、`dist/OralSeg-1.0.0-win64/`（未入库）、`resources.py`、`version.py`、`cli.py` |
| 自动化测试 | 2026-12-18 本地 Windows 构建环境：**196 通过**（含 GUI 导出链路/进度/右键单元素导出回归、非牙碎片后处理 3 项与用户可见文案内部编号回归 1 项；2026-12-17 交付冻结时为 181 通过）。临时目录用 `ORAL_SEG_TEST_TMPDIR`，避免 Windows MAX_PATH 260；详见 [1.0.0 交付记录](./docs/delivery_v1.0.0.md) | `tests/` |
| 真实病例核验 | 2026-12-17 **最终交付目录**在全新验收目录 + 剔除环境变量、临时移走旧训练 venv 与 `D:\nnunet_tf2` 后：GUI 后台 P2→P3 全流程 280.1 s 退出码 0，36 标签全在、几何保持、截图正常；旧环境已恢复。结果仅证明流程/打包可用，**不是精度验收** | [交付记录](./docs/delivery_v1.0.0.md) §4 |

最短验证路径（在 `gui_workspace` 下运行）：

```powershell
.\.venv\Scripts\python.exe run_gui.py --demo          # 载入合成演示数据看界面
.\.venv\Scripts\python.exe scripts\inspect_case.py --case-dir data\demo001   # P1：基本信息（尺寸/间距/HU 范围）
.\.venv\Scripts\python.exe scripts\preprocess_case.py --case-dir data\demo001 # P2：覆盖率判定 + 0.30 mm + 归一化
.\.venv\Scripts\python.exe -m pytest tests -q         # 跑测试（2026-12-18 本地构建环境 196 通过）
.\.venv\Scripts\python.exe scripts\verify_demo.py     # 无界面走查 + 导出物校验
.\.venv\Scripts\python.exe scripts\predict_case.py --image D:\path\case001_0000.nii.gz  # P3 真实推理（需本机环境配置）
```

**实现边界与医疗边界只维护一处**：[环境与启动](./docs/environment_and_startup.md) §7（当前实现边界）与 §8（医疗边界与免责声明）；
P3 详细接口与输入输出见 [接口与文件目录约定](./docs/interface_and_file_layout.md) §3.1/§4；交付版操作见
[1.0.0 交付记录](./docs/delivery_v1.0.0.md) 与交付目录内 `DELIVERY_README.txt`。

交付版直接运行（无需 Python 环境，先按上述脚本生成 `dist/OralSeg-1.0.0-win64/`）：

```powershell
.\dist\OralSeg-1.0.0-win64\OralSeg.exe                 # GUI；首次可点「文件 → 载入合成演示数据」
.\dist\OralSeg-1.0.0-win64\OralSegCli.exe version --json
.\dist\OralSeg-1.0.0-win64\OralSegCli.exe preprocess --case-dir D:\cases\raw --out-dir D:\work\p2
.\dist\OralSeg-1.0.0-win64\OralSegCli.exe predict --image D:\work\p2\<case>_0000.nii.gz --out D:\work\p3
.\dist\OralSeg-1.0.0-win64\OralSegCli.exe export --case-dir D:\work\p3 --out-dir D:\work\export
```
**P2 已实现**（覆盖率判定 / 重采样 / 强度归一化，配方取自模型 `plans.json`）；P3 仍把**原始强度**的单个 `.nii.gz` 交给 nnU-Net 内部预处理，**不要喂 P2 的 `*_norm` 产物**，否则会双重归一化。
2026-12-17 已用真实病例复验 `P2 raw → P3 → 规范 36 类`（见 [P1/P2 实现说明](./docs/p1_p2_implementation_notes.md)）；真实临床 DICOM、P2 与 nnU-Net 内部预处理的逐体素一致性仍未验收。
**可逐颗选择/导出是接口能力，不等于每颗牙都有可靠临床精度；上颌骨、牙槽管仅可视化。**
评审时不要把尚未验证的精度当成已完成。
