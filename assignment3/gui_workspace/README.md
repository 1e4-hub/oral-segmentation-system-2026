# GUI 原型工作区

> **ASCII 路径约定（2026-12-16）**：仓库受版本控制的路径已全部改为 ASCII（本目录 `assignment3/gui_workspace/`，接口文档 `docs/interface_and_file_layout.md`，环境文档 `docs/environment_and_startup.md`）。Windows 下 SimpleITK 不兼容中文路径，请把仓库检出到全 ASCII 的绝对路径；旧路径→新路径见仓库根 [README](../../README.md)。本地未入库的病例产物也建议迁移到 ASCII 目录。

这是桌面 GUI 原型的协作根目录。**P7（结果呈现）与 P8（交互与流程）已实现，
于 2026-12-16 将基线升级到接口 v2：原生适配规范 36 类统一输出**（32 个 FDI 牙位
各自独立 + 上颌骨/下颌骨/左右牙槽管）。**同日 P3 已封装现有预测流程**：在外部 nnU-Net
环境运行已训练的 coarse+fine，经确定性清理/映射/覆盖生成 uint8 规范 36 类 NIfTI，
再由既有 P1/GUI 基线作为普通 `CaseModel` 载入（文件 →「用现有模型预测新病例…」）。
这不是新的端到端联合模型，也不包含 P2 自定义预处理/DICOM 导入。见文末「本轮实现情况」与
[环境与启动](./docs/environment_and_startup.md)；其余模块的完成度以
[接口与文件目录约定](./docs/interface_and_file_layout.md) 与 CDR 文档为准，未验证的功能仍不得对外承诺。

> **兼容性提醒（v1 → v2）**：v1 的 coarse 0–5 已停用。旧标签 2/3/4/5 是上颌骨/下颌骨/
> 左右牙槽管，在 v2 里数值 2/3/4/5 却是 FDI 12/13/14/15 四颗牙；两套口径数值重叠、
> 无法自动判定。**不要直接把旧 coarse `*_seg.nii.gz` 交给 v2 GUI**，请改用规范 36 类
> 统一输出（由 GUI 预测入口生成，或使用已归档的统一文件）；v2 不自动识别旧口径文件。
> 当前预测封装仍为 fine 逐牙 + coarse 非牙的离线组合，不是单一端到端 36 类模型；
> 70 例验证显示下颌骨较稳、逐牙病例间不稳、上颌骨与右牙槽管不可靠，详见
> `../unified36_validation_report.md`。当前两枚权重的公开下载、校验与配置方式见
> [权重接入说明](../../model_weights_integration.md)（GitHub Release `coarse-fine-unified36-v1.0`；权重不进入 Git 或 GUI 虚拟环境）。

开始开发前先读 [接口与文件目录约定](./docs/interface_and_file_layout.md)（**v2**）。该文档整理
`CaseModel`、模块边界、规范 36 类标签语义和病例文件布局；修改公共字段或标签口径前，
先按文档 §5 在组内确认，再同步改文档和代码。

## 目录结构

```text
gui_workspace/
├─ docs/
│  ├─ interface_and_file_layout.md      # 公共接口约定 v2（规范 36 类，勿单方面改动）
│  ├─ environment_and_startup.md              # 依赖安装、启动命令、操作说明、实现边界
│  └─ independent_review_and_remediation_log.md      # 2026-12-15 v1 阶段历史记录（逐牙语义以 v2 为准）
├─ src/
│  └─ oral_segmentation/
│     ├─ case_model.py           # 公共病例对象 CaseModel，按接口文档实现
│     ├─ loader.py               # P1：影像导入与完整性校验
│     ├─ extract.py              # P4：逐元素等值面提取（VTK，mm，1:1）
│     ├─ metrics.py              # P5：客观测量（体积/包围盒/连通域/质量自检）
│     ├─ exporter.py             # P6：STL/分元素导出 + 水密性校验
│     ├─ session.py              # GUI 会话对象（网格缓存、显隐、笔刷、导出）
│     ├─ undo.py                 # P8：画笔修正的撤销/重做（≥20 步）
│     ├─ inference.py            # P3：现有 coarse+fine 流程封装（外部 nnU-Net 子进程、确定性组合、校验/报告）
│     ├─ pipeline.py             # 后端串联：run(case_dir) 读取已有标签；predict_case(...) 调 P3 并返回 CaseModel
│     ├─ synthetic.py            # 合成演示数据（不接触真实患者影像）
│     └─ ui/                     # P7/P8：主窗口、三视图切片、3D 网格、元素树、测量导出面板
├─ tests/                        # pytest：全部使用合成数据
├─ requirements.txt              # 依赖清单
├─ requirements.lock.txt         # 实机验证过的精确版本（pip freeze）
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
| 左元素树（分组显隐、体积/三角面、逐颗 FDI 独立选项与说明、医疗边界提示） | 已实现：规范病例 36 个元素；牙齿 32 个独立项，不再有合并类/占位 | `src/oral_segmentation/ui/element_tree.py` |
| 标签映射与质量边界（0–36；逐牙 `tooth_11`…`tooth_48`、非牙 `maxilla/mandible/canal_left/canal_right`） | 已实现 | `src/oral_segmentation/case_model.py`、`loader.py`、`metrics.py` |
| 中三视图（轴位/冠状位/矢状位切片、翻页、十字线联动、逐标签叠加/显隐） | 已实现 | `src/oral_segmentation/ui/slice_view.py` |
| 右三维网格（PyVista/VTK 嵌入 Qt、分元素显隐、剖切；逐牙+下颌骨不透明，骨/管半透明） | 已实现 | `src/oral_segmentation/ui/view3d.py`（剖切入口在主工具栏） |
| 画笔/橡皮修正 + 撤销重做（默认 50 步，满足 SSR-4.6 ≥20 步；画笔可选全部 36 个前景标签） | 已实现 | `src/oral_segmentation/ui/slice_view.py`、`ui/main_window.py`、`undo.py` |
| 底部客观测量与导出按钮（逐元素 STL、`metrics.json`、校验报告） | 已实现；支持仅导出选中的单颗牙 key（如 `tooth_43`），无 `teeth.stl` | `src/oral_segmentation/ui/metrics_panel.py`、`exporter.py`、`session.py` |
| 异步任务（载入/预测/提网格/导出走 QThread，界面不卡死） | 已实现；预测进度回调在取消时抛异常并终止nnU-Net子进程 | `src/oral_segmentation/ui/workers.py`、`inference.py` |
| **P3 现有预测流程封装**（coarse 5 类 + fine 32 牙位 → 清理/映射/覆盖 → 规范 36 类） | 已实现并核验：外部 nnU-Net 子进程适配、随附自定义 trainer 供 fine 载入、ASCII 暂存/Unicode 输出、标签/几何回读校验、保留原始两路预测与报告、已有输出保护、无牙等复核标记；GUI 文件菜单/工具栏入口与 CLI。真实推理证据与边界见 [环境与启动](./docs/environment_and_startup.md) §12 | `src/oral_segmentation/inference.py`、`pipeline.py`、`scripts/predict_case.py`、`trainers/` |
| 一键启动 + 合成演示数据 | 已实现；合成体模含全部 36 个独立前景标签（仅流程演示，不真实解剖/精度结论） | `run_gui.py`、`src/oral_segmentation/synthetic.py` |
| 自动化测试 | ASCII 检出：**132 通过**；中文父目录工作副本：**132 项 = 131 通过 + 1 跳过**（见环境文档 §12）。`test_inference.py`（25 项）用假后端覆盖编排/边界，不需 GPU/权重；`test_ui_smoke.py` 覆盖菜单/后台线程到会话载入 | `tests/` |
| 真实病例核验 | GUI 读取已有统一标签、P1→P6 已通过（§11）。本轮 P3 真实 `ToothFairy2F_023`：在 RTX 5060 本机用外部 nnU-Net 依次跑 coarse 与 fine，生成规范 36 类并经 CLI 与 GUI 后台入口验收；结果仅流程走通，**不是精度验收**（准确证据/耗时/差异见 [环境与启动](./docs/environment_and_startup.md) §12） | [环境与启动](./docs/environment_and_startup.md) §11–§12 |

最短验证路径（在 `gui_workspace` 下运行）：

```powershell
.\.venv\Scripts\python.exe run_gui.py --demo          # 载入合成演示数据看界面
.\.venv\Scripts\python.exe -m pytest tests -q         # 跑测试（ASCII 检出 132 通过；中文工作副本 131 通过 / 1 跳过）
.\.venv\Scripts\python.exe scripts\verify_demo.py     # 无界面走查 + 导出物校验
.\.venv\Scripts\python.exe scripts\predict_case.py --image D:\path\case001_0000.nii.gz  # P3 真实推理（需本机环境配置）
```

**实现边界与医疗边界只维护一处**：[环境与启动](./docs/environment_and_startup.md) §7（当前实现边界：P2 自定义预处理/DICOM
尚未接入；P3 只封装现有外部 nnU-Net 流程并接受单个 `.nii.gz`；自交与最小壁厚未验证）与 §8（医疗边界与免责声明）；
P3 详细接口与输入输出见 [接口与文件目录约定](./docs/interface_and_file_layout.md) §3.1/§4。
**可逐颗选择/导出是接口能力，不等于每颗牙都有可靠临床精度；上颌骨、牙槽管仅可视化。**
评审时不要把尚未验证的精度/仍属 P1/P2 的模块当成已完成。
