# 独立复核与整改记录（P7 + P8）

> **历史说明（2026-12-16）**：本文复核的是 v1 coarse 0–5 阶段；当前接口基线已升级为
> **v2 规范 36 类统一输出**（见 [接口与文件目录约定](./interface_and_file_layout.md)、
> [环境与启动](./environment_and_startup.md) §11）。文中“fine 未接入 / 牙齿为合并类 / 5 个元素”
> 等属于当时状态的记录，不代表当前实现；当前已支持 36 个独立元素与逐牙导出。

本文记录**独立复核**（不由实现者自测，符合仓库 `04_prototype_roles_and_raci.md` 的
"实现者不测自己的模块"）发现的问题、整改方式与复验证据，便于评审时追溯。

- 复核方式：独立子代理，**只读**交付文件，自己写 13 个探针脚本 + 1 个子进程崩溃实验；
- 复核范围：轴序/几何、中文路径、撤销语义、Qt 线程、接口合规、诚实性、启动路径、
  规模与耗时，逐条对照 `docs/interface_and_file_layout.md`、`08_prototype_scope_and_system_tailoring.md` §六、
  `06_cdr_sysmlv2_model.sysml` 的 P7/P8，以及 SSR-4.1/4.3/4.4/4.5/4.6；
- 复核结论（修复前）：**可以交给组长演示**，但有 4 个"一演示就暴露"的问题需先修。

## 一、阻塞项（复核发现 → 整改 → 复验）

| # | 复核发现 | 整改 | 复验方式 |
|:--:|---|---|---|
| 1 | 牙齿（标签 1）被归到"未知标签"分组，且三维里按"仅可视化"半透明渲染 | `case_model.group_of` 为牙齿新增独立分组 `teeth`；`view3d` 的不透明度改用 `is_printable`（牙齿与下颌骨不透明，只有上颌骨/牙槽管半透明）；元素树标题改为「合并类牙齿（可导出，不逐颗）」 | `test_case_model.test_teeth_has_its_own_group_and_is_printable`、`test_ui_smoke.test_element_tree_groups_and_notes` |
| 2 | 合成演示数据沿 x 铺满整幅 → 元素贴体数据边界 → 导出被判「存在非水密元素」（maxilla 开放边 876、mandible 380） | `synthetic.py` 把牙弓限制在牙列跨度 `|x-xc| ≤ 0.34*width`，上颌骨上界收在 `0.97*depth` | 新增 `test_extract.test_synthetic_elements_are_closed_surfaces`；实际导出 `scripts/export_case.py` 判定 **「可交付（水密性通过）」**，退出码 0 |
| 3 | 启动失败弹模态框挡住了 `--screenshot` 的计时器 → 缺 seg 时启动 15 s 不退出 | `app.py` 先把截图计时器注册进事件循环，模态框改为 `QTimer.singleShot(0, …)` 延后；失败信息先写进窗口状态栏/信息框（`MainWindow.set_startup_notice`） | 真机复验：`run_gui.py --case-dir data\case009`（只有影像、没有 seg）**6.7 s 自动退出**并成功截图（含启动耗时） |
| 4 | 关窗时后台线程未结束 → 进程崩溃 `0xC0000409`（QThread: Destroyed while thread is still running） | `closeEvent` 取消并等待 5 s；仍未结束则 `event.ignore()` 并置 `_closing_after_worker`，任务结束信号里自动再关闭；`FunctionWorker.report` 发现取消即抛 `WorkerCancelled` 让长任务尽快停；取消走 **独立的 `cancelled` 信号**（不再弹错误框） | `test_ui_smoke.test_close_while_worker_runs_does_not_crash`（运行中关窗、等任务收尾、窗口确实关闭且无崩溃） |

## 二、重要项

| # | 复核发现 | 整改 | 复验方式 |
|:--:|---|---|---|
| 5 | SimpleITK 回退分支把已经是 `(Z,Y,X)` 的数组再转置一次（Z/X 互换） | `nifti._clean_array` 增加 `transpose` 开关；SimpleITK 分支传 `False`，并补注释说明来源 | `test_nifti.test_simpleitk_backend_keeps_z_y_x_order`（同时与 nibabel 后端逐元素比对） |
| 6 | 后台任务期间仍可涂改 → 网格缓存"半新半旧"却标记为最新 | 两处修：① `SliceCanvas.set_editable(False)` 期间按浏览模式处理、并放弃当前笔画；`_update_actions` 随忙碌状态切换；② `CaseSession.element_meshes` 用**计算开始时**的版本记账，计算中发生编辑则 `meshes_dirty` 仍为真 | `test_ui_smoke.test_canvas_refuses_edit_when_not_editable`、`test_session.test_cache_is_not_marked_fresh_if_edited_during_computation` |
| 7 | `--demo` 路径缺少"合成数据不得用于精度结论"提示 | 提示移入 `set_session()`，任何来源为合成的病例都会在状态栏出现醒目提示 | `test_ui_smoke.test_demo_case_shows_synthetic_data_notice` |

## 三、次要项与文档

| # | 复核发现 | 整改 |
|:--:|---|---|
| 8 | P7 doc 里的"剖切"只有 API、界面无入口 | 主工具栏新增「剖切显示（轴位）」+ 位置滑条（`_sync_clip_range` / `_apply_clip`），`test_ui_smoke.test_main_window_exposes_clip_controls` 覆盖 |
| 9 | SSR-4.5"每条参考带来源"只在 `metrics.json` 里 | 测量面板表格新增「测量来源」行（标签体素 × spacing；仅可视化类别不作精度承诺） |
| 10 | 元素树"三角面"列加载后恒为"—" | `set_session` 在三维视图算完网格后再刷一次 `tree.update_stats()` |
| 11-12 | 回退分支临时文件名照搬原名（中文文件名仍会失败）；`copyfile` 异常会泄漏临时目录 | 临时文件统一命名 `volume.nii.gz`，失败即清理；临时目录改用可自检的 `_make_temp_dir`（`mkdtemp` 不可写时回退 `os.makedirs`）；`test_nifti.test_ascii_temp_copy_sanitises_file_name` 覆盖 |
| 13 | 文档漂移：README 写"84 项"、`environment_and_startup.md` 的 Dice 数值来源不明、接口文档 §4 未含新增文件 | README 的测试项数改为实测口径（当前 **102 项**）；Dice 数值改为**注明引自小组 CDR 文档、本原型未复测**；新增 §9 说明 `check_report.json` / `mask_patches.json` 属"只增不改"的补充文件，**接口文档 §4 未单方面改动**，待组内确认 |
| 14 | 无 seg 时元素树只显示 fine 占位 | 无标签时显示明确占位：「没有分割标签 … 请放入 {case_id}_seg.nii.gz，或等待 P3 接入」 |

## 四、复核指出"本轮无法验证"的项（**不得当作达标**）

1. **SSR-4.3**（≥30 fps @100 万三角面、显存 <2 GB）：没有有效测量手段（`render()` 计时不反映呈现、
   显存无法归因、缺 100 万面片真实模型）。**本轮未采集帧率/显存，只有网格规模与提取耗时**：
   32.0 M 体素合成病例 → 5 类提取 0.70–0.80 s、78 万三角面、`compute_metrics` 1.83 s、
   5 个元素逐个显隐 85.6 ms（真机 3D 逐个隐藏 49.2 ms）。
2. **SSR-4.4** 的「≤5 min / 5 名医师达成率 ≥80%」：需真人可用性测试；静态点击计数约 7–9 次，在 ≤12 次以内。
3. **SSR-4.1** 的「≥28 个元素」：结构支持任意标签（36 标签用例下 36 个可勾选项、切换 0.3 ms），
   但 fine 36 类**未接入**，真实链路目前只有 5 个元素。
4. **P8 doc 里的"FDI 牙位选择"**：接口文档 §2 明确"牙齿为合并类、不能声称支持逐颗牙选择"，
   原型按更严格的接口文档执行——**这处张力评审时要主动说明**。
5. 真实 0.3 mm 病例端到端、非单位 direction 的真实 CBCT 观感：缺获准数据，未验证。
6. 界面版式/字体观感：复核者与实现者都无法直接"看"图，只做过像素统计（截图非空、术语色存在）。

## 五、整改后的复验证据

* `pytest tests -q` → **102 passed**（开发镜像在 ASCII 路径下；修复前 94 项，新增 8 项回归测试）；
  当时在含中文的检出目录就地运行 → **101 passed, 1 skipped**
  （跳过的是"ASCII 路径专项"，因为测试夹具本身落在中文路径下；非 ASCII 路径往返由另一项覆盖），exit 0；
  2026-12-16 仓库统一改为 ASCII 路径后复验为 **107 passed, 0 skipped**（见环境与启动 §11），不再受检出目录限制；
* `scripts/export_case.py --case-dir data\demo001` → 判定「可交付（水密性通过）」，退出码 0，
  写出 5 个 STL + `check_report.json` + `metrics.json` + 修正后 seg；
* 真机启动：`--demo` 截图成功（窗口 3204×1960 + 三维 1000×1102）；
  缺 seg 的病例目录 6.7 s 自动退出（模态框修复生效）；
* 交付目录与开发镜像逐文件 SHA-256 一致（40 个文件，0 处不一致）。

> 说明：复核是在整改前完成的；上表所有"整改"均在其后实施并有回归测试，
> 复核报告原件保存在开发工作区（旧检出目录下的未入库复核记录，已按 `.gitignore` 的 `logs/` 排除，不在交付仓库中）。
> 2026-12-16 起仓库跟踪路径全部 ASCII，本文中的旧中文目录/文件名已同步改写；历史测试数值保留当时口径。
