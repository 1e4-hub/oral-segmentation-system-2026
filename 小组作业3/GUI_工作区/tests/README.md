# GUI 工作区测试

**102 项 = 101 通过 + 1 跳过**（跳过的是 `test_nifti.py` 里非 ASCII 路径用例，项目目录本身是中文，属预期跳过）。
全部使用合成影像/标签，不读真实患者数据；真实病例的链路另有 `scripts/verify_real_case.py` 走查。

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts\verify_demo.py        # 界面走查 + 导出物校验
```

| 文件 | 覆盖 |
|---|---|
| `test_nifti.py` | NIfTI 读写与几何（含中文路径） |
| `test_loader.py` / `test_case_model.py` | P1 导入校验、`CaseModel` 标签语义与不变式 |
| `test_extract.py` / `test_metrics.py` / `test_exporter.py` | P4 等值面、P5 客观测量、P6 导出与水密性校验 |
| `test_undo.py` / `test_session.py` | P8 撤销重做（≥20 步）、会话缓存与显隐 |
| `test_pipeline.py` | 后端串联入口 |
| `test_ui_smoke.py` | 三视图绘制、显隐、鼠标笔画、元素树分组、主窗口装配、后台任务与关闭 |

测试默认走 **offscreen** 平台并关闭 VTK 原生窗口（`conftest.py`：`QT_QPA_PLATFORM=offscreen`、
`ORAL_SEG_DISABLE_3D=1`），三维视图的真实渲染由 `run_gui.py` 在有显示器时验证；
临时目录用项目内 `logs/_tmp_tests`（不用 pytest 的 `tmp_path`）。

任何真实病例样本进入测试前，必须确认数据授权、脱敏和仓库排除规则。
