# GUI 工作区测试

**ASCII 路径检出：132 项全部通过**（原先因项目目录含中文而跳过的 `test_nifti.py` 非 ASCII 路径用例也已通过；中文输入目录的兼容性测试仍保留）。**中文父目录工作副本：132 项 = 131 通过 + 1 跳过**（仅该非 ASCII 路径用例按预期跳过）。
当前接口基线为 **v2 规范 36 类**：合成体模生成全部 32 个 FDI 独立牙位与上颌骨/下颌骨/左右牙槽管（共 36 个前景标签），测试逐牙独立选择/导出、36 键无冲突、旧 coarse 同值异义不被误用、界面文案/画笔/映射与文档一致。全部使用合成影像/标签，不读真实患者数据；真实病例（规范 36 类统一输出）另有 `scripts/verify_real_case.py` 走查。

**P3 封装的自动化边界**：`test_inference.py`（25 项）只用合成标签/假 nnU-Net 后端验证确定性组合、配置与随附 trainer 预检、外部暂存 ASCII/最终中文父目录写出、回读校验、覆盖保护、失败/取消清理、无牙标记及 `pipeline.predict_case`；`test_ui_smoke.py` 的预测用例用假后端驱动菜单动作/QThread，验证真实规范的 `CaseModel`、状态提示与可继续编辑。**不加载真实权重、不启动 GPU、不证明精度**；真实端到端实跑证据见 `docs/environment_and_startup.md` §12。

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts\verify_demo.py        # 界面走查 + 导出物校验
```

| 文件 | 覆盖 |
|---|---|
| `test_nifti.py` | NIfTI 读写与几何（含中文路径） |
| `test_loader.py` / `test_case_model.py` | P1 导入校验、v2 规范 36 类映射/语义与不变式（32 牙独立键、非牙 33–36、同值异义守护） |
| `test_extract.py` / `test_metrics.py` / `test_exporter.py` | P4 36 个元素等值面提取、P5 逐牙/逐结构测量、P6 导出 36 个独立 STL 与水密性校验；单颗牙选择性导出 |
| `test_undo.py` / `test_session.py` | P8 撤销重做（≥20 步）、会话缓存、逐牙显隐、标签语义迁移 |
| `test_inference.py` | P3 封装：配置/随附 trainer 预检、标签清理/映射/覆盖、两阶段编排、ASCII 暂存与 Unicode 输出、回读/几何错误、失败/取消/无牙标记、输出保护、自动唯一目录与 `CaseModel` 交接（假后端，无权重） |
| `test_pipeline.py` | 后端串联入口与规范 36 类载入 |
| `test_ui_smoke.py` | 三视图绘制、显隐、鼠标笔画、元素树逐牙分组与32色、画笔36标签、主窗口装配、单牙导出、后台任务与关闭、预测入口/进度/取消及会话载入（假后端） |

测试默认走 **offscreen** 平台并关闭 VTK 原生窗口（`conftest.py`：`QT_QPA_PLATFORM=offscreen`、
`ORAL_SEG_DISABLE_3D=1`），三维视图的真实渲染由 `run_gui.py` 在有显示器时验证；
临时目录用项目内 `logs/_tmp_tests`（不用 pytest 的 `tmp_path`）。

任何真实病例样本进入测试前，必须确认数据授权、脱敏和仓库排除规则。
