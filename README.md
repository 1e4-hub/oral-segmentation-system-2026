# 口腔影像识别分割系统

系统工程课程小组项目的协作入口。项目将 CBCT 影像分割为牙齿、颌骨等结构，用于修复体设计与三维模型导出；**不提供疾病诊断或治疗建议**。

## 当前基线

- coarse 模型已完成 5 类训练，并在患者级留出测试集上评测；合并牙齿 Dice 约 0.908，下颌骨 Dice 约 0.979。它不能区分单颗牙；统一 36 类输出中的 33–36（上颌骨、下颌骨、左右牙槽管）仍来自 coarse。
- fine 牙齿模型采用牙列 ROI + 按牙位均衡采样后完成 600 epoch 训练，输出 0–32（32 个 FDI 牙位）。验证集标准宏平均 Dice：原始 0.651953 → 每牙仅保留最大连通域（最大块 <500 体素则清空）后 **0.727534**；单病例 `ToothFairy2F_023` 逐牙均值 0.966022。该例统一 36 类文件（fine 牙齿覆盖 coarse 非牙输出）仅作单例核验：下颌骨较好，上颌骨与牙槽管（尤其右侧）仍弱，不能视为端到端全自动模型或临床精度承诺。详见 [云训练准备](./cloud_training_preparation.md) 及工作区 `fine_single_case_test_20261216/`。
- GUI 原型已适配**规范 36 类统一输出**（1–32 FDI 逐牙独立可选/可导出，33–36 非牙独立元素）；三视图、3D、元素树、画笔修正、撤销重做、客观测量与导出均已实现，真实 `ToothFairy2F_023` 合成/真实走查通过；**缺 P2 预处理与 P3 推理封装**，当前只读已分割的 `{case_id}_0000.nii.gz` + `{case_id}_seg.nii.gz`。详见 [GUI 环境与启动](./assignment3/gui_workspace/docs/environment_and_startup.md) §11。
- 医疗边界不变：仅下颌骨列入可靠输出，上颌骨与牙槽管标"仅可视化、精度未承诺"；界面常驻免责声明，不做病变识别、诊断或治疗建议；水密性等可打印性问题逐例如实报告。

## 推荐阅读

- [项目协作说明](./project_collaboration.md)：项目范围、当前事实与协作约定。
- [云训练准备](./cloud_training_preparation.md)：数据包校验、已跑的一次云训练结果、下一次训练的改法与退路。
- [GUI 原型工作区](./assignment3/gui_workspace/README.md)：本地开发目录、模块分工与实现边界。
- [GUI 环境与启动](./assignment3/gui_workspace/docs/environment_and_startup.md)：装依赖、启动命令、操作说明、实跑核验记录。
- [GUI 接口与文件目录约定](./assignment3/gui_workspace/docs/interface_and_file_layout.md)：`CaseModel`、模块交接、标签语义和病例文件布局。
- [原型范围与系统微调](./assignment3/cdr_workspace/08_prototype_scope_and_system_tailoring.md)：GUI 原型的范围、架构和医疗边界。
- [原型试制分工与 RACI](./assignment3/cdr_workspace/04_prototype_roles_and_raci.md)：系统级责任划分。
- [CDR 交付自检清单](./assignment3/cdr_workspace/07_delivery_checklist.md)：CDR 交付复核项。
- [组员下一步行动指南](./assignment3/cdr_workspace/10_next_steps_guide.md)：团队近期行动与完成判据。
- [上颌骨精度提升：训练数据来源调研](./assignment3/cdr_workspace/11_maxilla_accuracy_training_data_survey.md)：上颌骨只覆盖 37% 的原因、可补的数据源与升级门槛。

## ASCII 路径约定（2026-12-16）

Windows 上 SimpleITK 用窄字符路径打开文件，含中文的路径会失败。因此仓库**受版本控制的目录、文件名、脚本/文档中的仓内引用全部改为 ASCII**，保留正文说明、界面文案和现有 Python 标识符不变。

- **检出位置也须全 ASCII**：本次只约束仓库内路径，仓库外的父目录不在提交内。建议克隆/解压到纯 ASCII 绝对路径，例如 `D:\oral-segmentation-system-2026`；原始影像与输出放在 `D:\nnunet_tf2` 等 ASCII 目录。若仍从含中文的父目录运行，仓库内相对路径已是 ASCII，但 SimpleITK 直接打开绝对路径时仍可能失败（GUI 默认走 nibabel，外部中文病例路径另有兼容处理）。
- 团队请用 `git pull --rebase` 或重新 clone 获取改名；旧工作副本不要仅 `git pull` 后继续在原中文文件夹里手工改名。未跟踪的本地数据、虚拟环境、训练产物不在此次 Git 提交内，复制到新检出后按需重新生成/迁移。

| 原路径（已废弃） | 现路径 |
|---|---|
| `小组作业3/GUI_工作区/` | [`assignment3/gui_workspace/`](./assignment3/gui_workspace) |
| `小组作业3/CDR_工作区/` | [`assignment3/cdr_workspace/`](./assignment3/cdr_workspace) |
| `小组作业1/训练工作区/00_脚本/` | [`assignment1/training_workspace/00_scripts/`](./assignment1/training_workspace/00_scripts) |
| `云训练准备.md` | [`cloud_training_preparation.md`](./cloud_training_preparation.md) |
| `项目协作说明.md` | [`project_collaboration.md`](./project_collaboration.md) |

其余具体映射：GUI 文档 `接口与文件目录约定.md` → `interface_and_file_layout.md`、`环境与启动.md` → `environment_and_startup.md`、`独立复核与整改记录.md` → `independent_review_and_remediation_log.md`；单病例目录 `fine模型单病例测试_20261216/` → `fine_single_case_test_20261216/`（`测试记录.md` → `test_notes.md`），`coarse模型单病例测试_20261214/` → `coarse_single_case_test_20261214/`；CDR 文档按序号与英文主题重命名（如 `10_组员下一步行动指南.md` → `10_next_steps_guide.md`、`11_上颌骨精度提升_训练数据来源调研.md` → `11_maxilla_accuracy_training_data_survey.md`），配图、SysML 模型、参考文献与试打件同步英文命名；详见该提交的重命名记录或各目录内互链。

## 数据、模型与隐私

仓库只保存协作说明和必要源文件。原始影像、标签、患者预测、训练数据包、日志及模型权重不进入 Git 提交历史；coarse 模型权重通过公开的 [GitHub Release `coarse-v1.0`](https://github.com/1e4-hub/oral-segmentation-system-2026/releases/tag/coarse-v1.0) 分发，包含 nnU-Net 配置、推理权重和 SHA-256 校验文件。不得提交账号资料、密码、访问令牌或私钥。模型发布不包含训练数据；使用和再分发须遵守适用的数据许可及书面授权。使用 ToothFairy2 前须遵守数据包附带的许可条款。
