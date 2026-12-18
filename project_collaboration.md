# 项目协作说明

> **状态更新（2026-12-17）**：本文件下方“已验证与未验证”表保留了早期里程碑记录（其中“P2/P3 未接入”等已过时）。
> 当前交付状态以 [OralSeg 1.0.0 交付与验收记录](./assignment3/gui_workspace/docs/delivery_v1.0.0.md) 和
> [GUI 工作区 README](./assignment3/gui_workspace/README.md) 为准：P1/P2/P3/P4–P8 已接入并完成 Windows 冻结打包/清洁环境实跑；
> 精度仍以模型验证报告为准，绝不是临床验收。

## 项目边界

项目面向口腔影像分割与三维模型导出。当前原型聚焦桌面 GUI 工作流，不把模型输出表述为诊断结论。界面中的客观测量必须注明来源和局限，并持续显示免责声明。

## 已验证与未验证

| 项目 | 状态 |
|---|---|
| coarse 五类分割 | 已训练并完成 70 例患者级留出测试；合并牙齿 Dice 约 0.908、下颌骨 Dice 约 0.979 |
| coarse 模型逐颗牙能力 | 不支持；32 个牙位合并为一个类别 |
| Dataset112 fine 数据 | 469 例配对数据；已划分训练 329、验证 70、独立测试 70 |
| fine 36 类模型 | **已云上训练一版（2026-12-15），未达标**：总体 Dice 0.0826、20/32 牙位零预测；标签映射/对齐/导出已逐项排除，根因是死类塌缩。**逐颗牙指标不得作为成果引用**，下一次改采样方式（见 [云训练准备](./cloud_training_preparation.md)） |
| GUI 第一版（P7 结果呈现 + P8 交互与流程） | 已实现并在本机核验：测试 102 项（101 通过 / 1 跳过）、合成 demo 与真实病例均实跑通过；含元素树、三视图、3D 网格、画笔修正与撤销重做、客观测量与导出 |
| GUI 完整流程 | **仍不算端到端**：P2 预处理、P3 推理封装未接入，只读已分割的 seg；导出校验中的自交与最小壁厚未实现（标「未验证」） |
| 云端训练 | 已租用云 GPU 完成一次训练（约 44 min）；下一次按 [云训练准备](./cloud_training_preparation.md) 的改法执行 |

实际指标和验收结论以训练记录、日志及测试集报告为准；文档中的目标值不等于已达到的结果。

## 推荐协作方式

1. 先阅读 [GUI 原型工作区](./assignment3/gui_workspace/README.md) 和 [接口与文件目录约定](./assignment3/gui_workspace/docs/interface_and_file_layout.md)。
2. GUI 范围以 [原型范围与系统微调](./assignment3/cdr_workspace/08_prototype_scope_and_system_tailoring.md) 为准；系统级责任见 [RACI](./assignment3/cdr_workspace/04_prototype_roles_and_raci.md)，近期任务见 [组员下一步行动指南](./assignment3/cdr_workspace/10_next_steps_guide.md)。
3. 需求、模型指标、模型权重发生变化时，同步更新来源文件和状态说明，不用未经复核的目标值替代实测结果。
4. 训练数据与患者预测通过经小组确认的私有存储分发，不进入仓库。经批准的派生模型权重和推理配置通过 GitHub Release 公开分发：[coarse-v1.0](https://github.com/1e4-hub/oral-segmentation-system-2026/releases/tag/coarse-v1.0)（早期单独 coarse）与 [coarse-fine-unified36-v1.0](https://github.com/1e4-hub/oral-segmentation-system-2026/releases/tag/coarse-fine-unified36-v1.0)（当前 GUI P3 的两模型组合权重，接入见 [说明](./model_weights_integration.md)）。不要把权重文件提交到 Git 历史；使用和再分发须遵守适用的数据许可及书面授权。
5. 本仓库位于包含其他课程文件的工作区中；提交时只添加已审阅的明确路径，不要使用 `git add -A`。

## 医疗使用边界

系统提供分割、可视化和几何测量参考，不识别病变、不作诊断，也不推荐治疗方案。临床决策由具备资质的医师作出。
