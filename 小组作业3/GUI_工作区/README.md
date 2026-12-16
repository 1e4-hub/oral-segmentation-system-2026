# GUI 原型工作区

这是桌面 GUI 原型的协作根目录。目录与接口基线已建立，**P7（结果呈现）与 P8（交互与流程）
的第一版已实现，并在本机核验通过**（见文末「本轮实现情况」与 [环境与启动](./docs/环境与启动.md) §10）；
其余模块的完成度以 [接口与文件目录约定](./docs/接口与文件目录约定.md) 与 CDR 文档为准，
未验证的功能仍不得对外承诺。

开始开发前先读 [接口与文件目录约定](./docs/接口与文件目录约定.md)。该文档从 CDR 组员分工通知中提取并整理 `CaseModel`、模块边界、标签语义和病例文件布局；如果需要修改公共字段或数据方向，先由全组确认，再同步改文档和代码。

## 目录结构

```text
GUI_工作区/
├─ docs/
│  ├─ 接口与文件目录约定.md      # 公共接口约定（v1，勿单方面改动）
│  └─ 环境与启动.md              # 依赖安装、启动命令、操作说明、实现边界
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

GUI 技术基线为 PySide6 + PyVista/VTK；长耗时任务放到 `QThread`，通过信号返回进度、结果、错误和取消状态，主线程不得执行推理。**依赖版本和启动命令已确定**：见 [环境与启动](./docs/环境与启动.md)，实机验证过的精确版本记录在 `requirements.lock.txt`。

## 本轮实现情况（P7 结果呈现 + P8 交互与流程）

| 交付项 | 状态 | 位置 |
|---|---|---|
| 左元素树（分元素显隐、体积/三角面、牙位占位、医疗边界提示） | 已实现 | `src/oral_segmentation/ui/element_tree.py` |
| 中三视图（轴位/冠状位/矢状位切片、翻页、十字线联动、标签叠加） | 已实现 | `src/oral_segmentation/ui/slice_view.py` |
| 右三维网格（PyVista/VTK 嵌入 Qt、分元素显隐、剖切） | 已实现 | `src/oral_segmentation/ui/view3d.py`（剖切入口在主工具栏） |
| 画笔/橡皮修正 + 撤销重做（默认 50 步，满足 SSR-4.6 ≥20 步） | 已实现 | `src/oral_segmentation/ui/slice_view.py`、`undo.py` |
| 底部客观测量与导出按钮（STL/分元素文件、`metrics.json`、校验报告） | 已实现 | `src/oral_segmentation/ui/metrics_panel.py`、`exporter.py` |
| 异步任务（载入/提网格/导出走 QThread，界面不卡死） | 已实现 | `src/oral_segmentation/ui/workers.py` |
| 一键启动 + 合成演示数据 | 已实现 | `run_gui.py`、`src/oral_segmentation/synthetic.py` |
| 自动化测试 | 已通过：**102 项 = 101 通过 + 1 跳过**（跳过项为非 ASCII 路径用例） | `tests/` |
| 本机实跑核验 | 已通过：环境装配、测试、合成 demo、真实病例（ToothFairy2F_023 + coarse 预测） | [环境与启动](./docs/环境与启动.md) §10 |

最短验证路径：

```powershell
.\.venv\Scripts\python.exe run_gui.py --demo          # 载入合成演示数据看界面
.\.venv\Scripts\python.exe -m pytest tests -q         # 跑测试（101 通过 / 1 跳过）
.\.venv\Scripts\python.exe scripts\verify_demo.py     # 无界面走查 + 截图与导出物校验
```

**实现边界与医疗边界只维护一处**：[环境与启动](./docs/环境与启动.md) §7（当前实现边界：P2/P3 未接入、
只读已分割的 seg、fine 逐颗牙未接入、自交与最小壁厚未验证）与 §8（医疗边界与免责声明）。
评审时不要把这些未接入的项当成已完成。
