# GUI 原型工作区

这是桌面 GUI 原型的协作根目录。当前提交建立目录与接口基线，**不代表 GUI 功能已经实现或验收**。

开始开发前先读 [接口与文件目录约定](./docs/接口与文件目录约定.md)。该文档从 CDR 组员分工通知中提取并整理 `CaseModel`、模块边界、标签语义和病例文件布局；如果需要修改公共字段或数据方向，先由全组确认，再同步改文档和代码。

## 目录结构

```text
GUI_工作区/
├─ docs/
│  └─ 接口与文件目录约定.md
├─ src/
│  └─ oral_segmentation/
│     ├─ case_model.py       # 公共病例对象，按接口文档实现
│     ├─ loader.py           # P1：影像导入
│     ├─ preprocess.py       # P2：预处理
│     ├─ inference.py        # P3：模型推理
│     ├─ extract.py          # P4：分元素提取
│     ├─ metrics.py          # P5：客观测量
│     ├─ exporter.py         # P6：网格导出
│     ├─ mesh_check.py       # P6：网格检查
│     ├─ pipeline.py         # 后端串联
│     └─ ui/                 # P7/P8：PySide6 界面
├─ tests/                    # 单元与集成测试；优先使用合成数据
├─ data/                     # 本地输入，仅存放获准使用的数据
├─ output/                   # 本地病例处理结果
└─ logs/                     # 本地运行日志
```

`data/`、`output/`、`logs/` 和虚拟环境是本地目录，已由仓库 `.gitignore` 排除，不要提交患者影像或病例输出。

## 分工与技术边界

| 模块 | 负责人 | 协作接口 |
|---|---|---|
| P1 `loader.py`、P6 `exporter.py` / `mesh_check.py` | 金梓冀 | P2、P3、pipeline |
| P2 `preprocess.py`、P5 `metrics.py` | 郑东旭 | `CaseModel`、P3 |
| P3 `inference.py`、P4 `extract.py`、pipeline 集成 | 李霁早 | `CaseModel`、P1/P2/P5/P6 |
| P7/P8 `ui/` | 陈怡臻 | `CaseModel`、pipeline、P5/P6 |

GUI 技术基线为 PySide6 + PyVista/VTK；长耗时任务放到 `QThread`，通过信号返回进度、结果、错误和取消状态，主线程不得执行推理。依赖版本和可运行启动命令待首个环境文件确定后补充。
