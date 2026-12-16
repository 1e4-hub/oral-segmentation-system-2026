# GUI 原型工作区

> **ASCII 路径约定（2026-12-16）**：仓库受版本控制的路径已全部改为 ASCII（本目录 `assignment3/gui_workspace/`，接口文档 `docs/interface_and_file_layout.md`，环境文档 `docs/environment_and_startup.md`）。Windows 下 SimpleITK 不兼容中文路径，请把仓库检出到全 ASCII 的绝对路径；旧路径→新路径见仓库根 [README](../../README.md)。本地未入库的病例产物也建议迁移到 ASCII 目录。

这是桌面 GUI 原型的协作根目录。**P7（结果呈现）与 P8（交互与流程）已实现，
于 2026-12-16 将基线升级到接口 v2：原生适配规范 36 类统一输出**（32 个 FDI 牙位
各自独立 + 上颌骨/下颌骨/左右牙槽管）。见文末「本轮实现情况」与
[环境与启动](./docs/environment_and_startup.md)；其余模块的完成度以
[接口与文件目录约定](./docs/interface_and_file_layout.md) 与 CDR 文档为准，未验证的功能仍不得对外承诺。

> **兼容性提醒（v1 → v2）**：v1 的 coarse 0–5 已停用。旧标签 2/3/4/5 是上颌骨/下颌骨/
> 左右牙槽管，在 v2 里数值 2/3/4/5 却是 FDI 12/13/14/15 四颗牙；两套口径数值重叠、
> 无法自动判定。**不要直接把旧 coarse `*_seg.nii.gz` 交给 v2 GUI**，请改用规范 36 类
> 统一输出（如 `../fine_single_case_test_20261216/ToothFairy2F_023_unified36_seg.nii.gz`，位于工作区未入库）
> 或使用 v1 历史提交。当前真实病例的统一文件由 fine 逐牙预测与 coarse 非牙预测组合，
> 不是单一端到端 36 类模型；其中上颌骨、牙槽管质量仍以原报告为准，不可靠。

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
│     ├─ pipeline.py             # 后端串联，对外唯一入口 run(case_dir)
│     ├─ synthetic.py            # 合成演示数据（不接触真实患者影像）
│     └─ ui/                     # P7/P8：主窗口、三视图切片、3D 网格、元素树、测量导出面板
├─ tests/                        # pytest：全部使用合成数据
├─ requirements.txt              # 依赖清单
├─ requirements.lock.txt         # 实机验证过的精确版本（pip freeze）
├─ run_gui.py                    # 一键启动脚本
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
| 异步任务（载入/提网格/导出走 QThread，界面不卡死） | 已实现 | `src/oral_segmentation/ui/workers.py` |
| 一键启动 + 合成演示数据 | 已实现；合成体模含全部 36 个独立前景标签（仅流程演示，不真实解剖/精度结论） | `run_gui.py`、`src/oral_segmentation/synthetic.py` |
| 自动化测试 | 已通过：**107 项 = 106 通过 + 1 跳过**（跳过项为非 ASCII 路径用例） | `tests/` |
| 真实病例核验 | 已通过：环境装配、测试、合成 demo；真实 `ToothFairy2F_023` + 规范 36 类统一输出（逐牙来自 fine，骨/管来自 coarse） | [环境与启动](./docs/environment_and_startup.md) §11 |

最短验证路径（在 `gui_workspace` 下运行）：

```powershell
.\.venv\Scripts\python.exe run_gui.py --demo          # 载入合成演示数据看界面
.\.venv\Scripts\python.exe -m pytest tests -q         # 跑测试（106 通过 / 1 跳过）
.\.venv\Scripts\python.exe scripts\verify_demo.py     # 无界面走查 + 导出物校验
```

**实现边界与医疗边界只维护一处**：[环境与启动](./docs/environment_and_startup.md) §7（当前实现边界：P2/P3 未接入、
只读已分割的规范 36 类 seg、自交与最小壁厚未验证）与 §8（医疗边界与免责声明）。
**可逐颗选择/导出是接口能力，不等于每颗牙都有可靠临床精度；上颌骨、牙槽管仅可视化。**
评审时不要把这些未接入的项或未承诺的精度当成已完成。
