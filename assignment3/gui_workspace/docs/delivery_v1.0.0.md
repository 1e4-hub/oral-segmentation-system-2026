# OralSeg 1.0.0 交付、环境/接口冻结与验收记录（2026-12-17）

本文件记录 Windows 交付版 **OralSeg 1.0.0（接口 v2）** 的打包方式、冻结内容、实际验收结果与仍存在的边界。
交付物在工作区被 `.gitignore` 排除的 `dist/OralSeg-1.0.0-win64/`，可用 `packaging/build_release.ps1`
从 ASCII 仓库重建；权重、独立 Python 运行时和 PyInstaller 产物不入 Git。

## 1. 交付物结构与独立性

```text
gui_workspace/dist/OralSeg-1.0.0-win64/        6,627 MiB，36,152 个文件
├─ OralSeg.exe                                PyInstaller onedir GUI（windowed）
├─ OralSegCli.exe                             PyInstaller onedir CLI（console）
├─ _internal/                                 GUI 运行库 + config/preprocess.json + trainers/
├─ _internal_cli/                             CLI 运行库 + config/preprocess.json + trainers/
├─ runtime/python/                            随包独立 CPython 3.13.14（非 venv）
├─ models/unified36-coarse-fine-v1.0/         发布权重与 plans/dataset（只读）
├─ models/_nnunet_scratch/{raw,preprocessed}/ nnU-Net 需要的空目录
├─ config/preprocess.json                     默认 P2 配方留档
├─ BUILD_INFO.json                            构建信息 + 精确包版本冻结
├─ requirements.lock.txt                      GUI/构建环境 freeze（59 项）
├─ requirements-inference.lock.txt            推理运行时 freeze（82 项，与 BUILD_INFO 逐项一致）
├─ MODEL_MANIFEST.sha256 / SHA256SUMS.txt      权重与全目录完整性清单
└─ DELIVERY_README.txt                        操作、退出码与医疗边界
```

**为什么不是单个 exe**：PyTorch、CUDA 运行库、nnU-Net 与 VTK/PySide6 运行库体积大，且 nnU-Net 通过动态类加载
读取自定义 fine trainer、需要真实文件系统上的 trainer 源文件，因此交付采用 **PyInstaller onedir 冻结 GUI/CLI +
随包可重定位推理运行时 + 随包发布权重**。运行时不需要 `pip`、外接 Python、现有 `.venv`、`D:\nnunet_tf2`、
`%LOCALAPPDATA%` 中预先存在的配置或任何云容器/网络服务。冻结版默认值只指向自身目录（见
`src/oral_segmentation/resources.py`）；用户环境变量/JSON 仍可覆盖用于排障。

- `OralSeg.exe`：保留原 GUI 全部交互；冻结后只读资源从 `_MEIPASS`（`_internal/`）取，默认输出在
  `%LOCALAPPDATA%\OralSeg\output`（`--output-dir` / `ORAL_SEG_OUTPUT_DIR` 可覆盖），不写安装目录。
- `OralSegCli.exe`：统一稳定子命令 `version / inspect / preprocess / predict / export`；源码等价入口
  `python run_cli.py <command>`。原 `scripts/*.py` 保留兼容。
- 冻结版推理默认：`runtime/python/python.exe` + `models/unified36-coarse-fine-v1.0` +
  `models/_nnunet_scratch/{raw,preprocessed}` + `device=cuda` + `step_size=0.5` + `low_vram=false`。
  自定义 trainer 从随包 `_internal{,_cli}/trainers/` 解析；不再需要 `logs/inference.local.json`。
- GUI 新增自动化验收开关（不影响普通使用）：`--auto-preprocess`（对已载入病例运行 P2 后退出）与
  `--auto-predict IMAGE`（运行 P3 后退出），可同时配合 `--screenshot`。退出码 0 成功、1 任务失败、2 启动错误。

## 2. 环境与接口冻结

| 类别 | 冻结值 |
|---|---|
| 应用/接口 | `APP_VERSION=1.0.0`，`INTERFACE_VERSION=v2`，`DELIVERY_ID=oralseg-win64-v1.0.0` |
| 病例/标签 | `CaseModel` 公共字段与 `canonical36`（0–36）语义不变 |
| 报告 schema | 预测 `oral-unified36-prediction-v1`；预处理 `oral-preprocess-report-v1`；报告新增 `generator` 记录 app/interface/frozen |
| GUI 构建 | Python 3.13.14、PyInstaller 6.22.3、PySide6 6.12.1、pyvista 0.49.3、pyvistaqt 0.14.1、vtk 9.7.2、numpy 2.5.5、scipy 1.18.1、scikit-image 0.26.0、nibabel 5.5.0、SimpleITK 2.5.8、pydicom 3.0.2（测试用）；完整见 `requirements.lock.txt` |
| 推理运行时 | 独立 CPython 3.13.14；torch 2.11.0+cu128 / torchvision 0.26.0+cu128；nnunetv2 2.8.1；numpy 2.5.4；scipy 1.18.1；nibabel 5.5.0；scikit-image 0.26.0；SimpleITK 2.5.8；完整 82 项见 `requirements-inference.lock.txt` |
| 模型 | 公开 Release `coarse-fine-unified36-v1.0` 的 6 个原始文件；SHA-256 与发布表逐项一致（`MODEL_MANIFEST.sha256`），未重存/改写 checkpoint |
| P2 配方 | 内置默认 `fingerprint=1e476abe1771ab8f`；直接读发布 `plans.json` 的 `da0e29e8519ad233`（差值仅 plans 中 float32 spacing `0.30000001192092896` vs 默认 `0.3`；`version` 两个指纹均报告，未混淆） |
| 依赖锁定 | `requirements.txt` 保留下限；`requirements.lock.txt` 为本次实际构建环境 `pip freeze`；新增 `requirements-inference.lock.txt` |

**接口稳定性**：1.0.0 内不再改变 `CaseModel`、`pipeline.run/predict_case`、`CaseSession` 公共字段、规范 36 类映射、
CLI 子命令及报告必填键；修复仅限内部正确性/交付路径。未来破坏性改动须升 `INTERFACE_VERSION`/`APP_VERSION` 并更新
`docs/interface_and_file_layout.md` 与 schema 常量。

## 3. 构建（可重复）

```powershell
# 由 Windows x64 上准备好的 GUI 构建 venv、推理 venv、基础 Python 和已校验权重目录生成交付目录
& .\packaging\build_release.ps1 `
  -BasePython       'C:\Users\1.e4\AppData\Local\Programs\Python\Python313' `
  -GuiVenv          'D:\oralseg_build_env\gui-venv' `
  -InferenceVenv    'C:\Users\1.e4\Desktop\作业\系统工程\小组作业1\训练工作区\.venv' `
  -ModelsResults    'D:\nnunet_tf2\results' `
  -StagingRoot      'D:\oralseg_build_env'
```

脚本执行：PyInstaller 分别构建 GUI/CLI specs → 复制并搭建可重定位独立 Python（基础发行版去掉 `site-packages`，
仅叠加推理环境 site-packages，避免残留无关/重复包）→ 复制 6 个模型文件并逐项核对 SHA-256 → 写 `BUILD_INFO.json`
→ 为全目录生成 `SHA256SUMS.txt`。`-SkipPyInstaller` 可用于已构建二进制的重新装配。

## 4. 实际验收结果

### 4.1 自动化测试

- 本地 Windows（该 GUI 构建 venv、Python 3.13.14、offscreen Qt、无真实权重加载）：**181 passed, 3 warnings, 34.54 s**（最终复跑；同环境首次 32.86 s）。
  新增 `test_delivery_runtime.py` 覆盖冻结路径/输出根、随包推理默认值与覆盖优先级、schema/版本/指纹、稳定 CLI 入口。
- 此前独立 Linux 环境 176 passed 为修复前基线；本次新增 5 个交付冻结测试，源码测试全绿。

### 4.2 最终交付目录的冻结 CLI（scrubbed env：PATH 仅 System32/Windows，清空 PYTHON*/VIRTUAL_ENV/CONDA/所有 `ORAL_SEG_*` 推理配置，`LOCALAPPDATA`/`TEMP` 指向全新验收目录）

| 命令/场景 | 结果 |
|---|---|
| `version --json` | exit 0；`frozen=true`，bundle/resource 指向交付目录内部 |
| `inspect --image` 真实 `ToothFairy2F_023` | exit 0；274×410×410，0.30 mm |
| `inspect --case-dir` 合成 DICOM（8×24×24，0.5 mm） | exit 0；`kind=dicom` |
| `preprocess` 各向异性合成 0.6 mm NIfTI | exit 0；`24×32×32 → 48×64×64`，0.3 mm；`skimage.transform.resize(order=3)` 确实随包可用；origin≈(10,20,30)，direction 单位阵 |
| `preprocess` 合成 DICOM 0.5 mm | exit 0；`8×24×24 → 13×40×40 @ 0.3 mm` |
| `predict`（首次构建同一 CLI 流程）真实病例 | exit 0；`status=completed`、36 个前景标签全在、几何回读通过；最终构建的推理由下方 GUI 路径复验 |
| `export --case-dir` 最终 GUI 预测目录 | exit 3（预期：存在非水密元素）；已写出 36 个独立 STL + `metrics.json` + `check_report.json` + seg，共 39 项；`unverified=self_intersection;min_wall_thickness` |

### 4.3 最终交付目录的冻结 GUI（真实病例 `ToothFairy2F_023`，独立验收目录 `D:\OralSegAcceptance`）

1. **GUI 打开原始影像并后台跑 P2（`--auto-preprocess`）**：exit 0，12.9 s；生成
   `{id}_0000.nii.gz`、`{id}_0000_norm.nii.gz`、`{id}_0000_cropped_norm.nii.gz`、报告；报告 schema
   `oral-preprocess-report-v1`、app 1.0.0；覆盖率判定“不充分”（`TRUNCATION_Z_MIN/Z_MAX/Y_MAX`，按设计仍写出并提示复核）。
   另用各向异性 0.6 mm 合成输入对最终 GUI 复验：exit 0，4.6 s，输出 `48×64×64 @0.3 mm`，origin≈(10,20,30)，
   证明冻结 GUI 的重采样分支可用。
2. **GUI 后台跑 P3 并自动载入规范 36 类、渲染三视图/3D**：在上述全新验收目录中，临时把旧推理训练 venv 与
   `D:\nnunet_tf2` 整体改名移走（随后恢复），仅保留交付目录自身，`--auto-predict` 输入为 GUI 刚写出的 P2 raw。
   **exit 0，280.1 s 墙钟**（含启动/载入/截图）；报告耗时 coarse 101.9 s、fine 120.8 s、组合/校验 14.9 s。
   - 输入为 P2 raw：与其来源原始影像的体素数组逐体素相等（原始强度，未归一化）；P2 raw 与最终 seg 的 NIfTI 仿射
     与原始输入最大绝对差均约 2.44×10⁻⁶ mm；最终 seg 为 `uint8 (274,410,410)` ZYX、间距 0.30 mm。
   - `status=completed`、`flags=[]`、`generator={app_version:1.0.0, interface_version:v2, frozen:true}`；
     前景标签 1–36 全部出现，前景体素 3,659,751；`geometry_preserved_from_input=true`、
     `array_roundtrip_verified=true`；`inference.log` 两个阶段的命令行均指向
     `OralSeg-1.0.0-win64\runtime\python\python.exe`，不含旧 `D:\nnunet_tf2` 或训练 venv 路径。
   - 界面截图非空且渲染正常：主窗口 2565×2006、17,882 色、std 46.6；3D 801×1410、10,901 色、std 71.7。
   证据副本：会话 `delivery_v1_gui_*.png`、`delivery_v1_gui_*_report.json`；完整输出在未入库的验收目录。
3. **最终 CLI 读取 GUI 输出并导出**：`inspect` exit 0，36 个元素；`export` 27 s，exit 3，写出的 36 个 STL 与报告可读。
4. **完整性**：最终交付目录 `SHA256SUMS.txt` **36,150 项全量逐文件复核，0 项缺失/不匹配**（耗时 108.5 s；含文件 36,152 个、
   6,949,426,854 字节）；`MODEL_MANIFEST.sha256` 6 项与公开 Release 哈希一致（bad=[]）。`BUILD_INFO.json` 的 59/82 项冻结包
   列表与两个 lock 文件逐项一致；推理运行时无重复元数据包。

> 验收环境中旧目录被移走后推理仍成功，说明运行期不依赖云容器、旧训练 venv、`D:\nnunet_tf2` 或预先存在的用户配置；
> 只需要交付目录内的独立运行时/权重与 Windows NVIDIA 驱动。GPU 驱动本身属于操作系统，不随包分发。

## 5. 本次检查发现并修复/处理的交付相关问题

1. **冻结路径失效**：`__file__` 推导的 `PROJECT_ROOT`、`DEFAULT_EXT_TRAINERS_DIR`、`InferenceConfig` 默认配置路径在
   PyInstaller 下会指向 `_internal`/临时解包目录；统一收口到 `resources.py`，并让冻结模式默认绑定随包运行时/权重。
2. **冻结输出目录**：写入程序目录在只读安装下有权限风险；改为 `%LOCALAPPDATA%/OralSeg/output` 或显式 `--output-*`。
3. **GUI 无控制台时错误框会阻塞自动验收**：增加仅自动化开关使用的静默错误模式并显式以进程退出码反映成功/失败。
4. **CLI 包漏掉 P2 插值依赖**：最初 CLI spec 排除了 scikit-image 等；真实 0.3 mm 直通不会触发导入，但各向异性重采样
   会缺包。已从排除项移除并由最终冻结 GUI/CLI 各向异性用例验证 `48×64×64` 重采样成功。
5. **默认/plans 配方指纹区分**：内置默认 `PreprocessConfig()` 与直接读取发布 `plans.json` 的 float32 间距相差
   1 ulp，指纹不同；版本输出分别报告，避免把两者误当同一指纹。
6. **旧环境隔离**：随包 runtime 只叠加推理 venv 的 site-packages，不带基础 Python 原有 site-packages/pip 等无关包，
   防止版本重复或不确定导入；BUILD_INFO 记录实际列表。

## 6. 仍未完成/未验收（不得当作已实现）

- **临床精度**：仍为已有 coarse+fine 离线组合，非新训练端到端 36 类模型；33–36 来自 coarse，上颌骨/牙槽管仅可视化，
  逐牙精度因牙位/病例而异。`completed`、`flags=[]`、几何一致只是流程/结构验收，不是精度或医疗验收。
- **真实临床 DICOM**：冻结验证仍为合成 DICOM 序列；真实设备导出的多序列、非标准 tag、增强/DICOM 方向等需数据复核。
- **P2 与 nnU-Net 内部预处理的逐体素一致性**：未做；各向异性比 >3 分轴分支仍为近似并在报告警告。
- **导出质量**：自交、最小壁厚仍是未实现/未验证项；真实病例存在非水密元素（exit 3）。水密≠临床可用/可直接打印。
- **推理硬件路径**：仅验证 NVIDIA CUDA 路径（本机 RTX 5060 Laptop 8 GiB，默认未开 low-vram）；CPU 推理、显存不足回退、
  其他驱动/CUDA 版本/多卡未验收。包内 CUDA 运行时为 cu128，需要兼容驱动；不包含 GPU 驱动。
- **GUI 一键串联**：GUI 中 DICOM/纯影像→P2 写 raw→选择 raw 运行 P3 是两步操作（CLI 也分 `preprocess`/`predict`），
  未做后台单按钮自动串接；无签名安装程序/自动更新；交付物为解压即用的便携目录。
- **接口与 UI 细节**：non-identity direction 仍按轴对齐渲染并给警告；各向异性输出方向保真已验证，但渲染层未旋转。
- **模型精度与再分发**：沿用公开 Release 口径与许可边界；不得宣称医疗器械或诊断用途。

## 7. 2026-12-18 GUI 导出修复与交付重建（版本号仍为 1.0.0）

### 7.1 根因与修复

- **导出按钮静默失败的根因**：`MainWindow._export()` 旧代码调用
  `self._run_worker("导出中…", self.session.export, _done, out_dir)`，但 `_run_worker(self, label, fn, on_result)`
  只接收 3 个参数（不含 `out_dir`），在 Qt 槽内直接抛出
  `TypeError: MainWindow._run_worker() takes 4 positional arguments but 5 were given`。旧测试只直接调用
  `session.export(...)`，从未触发按钮真实槽；windowed 冻结版没有控制台，槽异常不被用户看见，于是“长久静默无反应且无产物”。
- **修复所有导出入口共用链路**：底部「导出 STL / 分元素文件」按钮、文件菜单/工具栏「导出 STL / 分元素文件…」(Ctrl+E)、
  右键单元素导出统一走 `MainWindow._export_elements(...) -> _export()/ _export_element(label)`。
  改为闭包 `_task(progress=None)` 调用 `session.export(out_dir, elements=..., progress=progress)`，由 `_run_worker`
  正确注入进度/取消回调并在后台线程执行；错误通过 `failed` 信号显示对话框与状态栏（不再静默）；`_export()`/`_export_element()`
  返回已启动的 `FunctionWorker` 供 `--auto-export`/`--auto-export-element` 验收使用。
- **实时进度条**：保留并增强底部 `QProgressBar`（0–100、`%p%` 文本、最小 180 px、tooltip 显示当前阶段）。`session.export`
  与 `exporter.export_case` 新增可选 `progress(percent, message)`：准备(1–5%) → 逐元素提取/复用等值面(5–55%，复用缓存时快速完成)
  → 逐元素写出 STL(0–55% 映射) → 逐元素水密校验(55–90%) → 写 `check_report.json`/`metrics.json`/`mask_patches.json`/seg(91–100%)。
  进度在 Qt 主线程更新进度条与状态栏，单调递增；后台任务期间禁用导出按钮，结束后隐藏并重置。
- **右键元素树单元素导出**：`ElementTree` 新增 `exportElementRequested(int)` 信号与 `_show_context_menu`（仅对实际元素行；
  分组标题/占位行不弹出）；右键菜单动作「导出「元素名」模型（STL）」→ `MainWindow._export_element(label)` →
  `session.export(elements=[element_key(label)])`。仅写出该元素的 `mesh/<element_key>.stl`，`check_report.json`
  只包含该元素；`metrics.json` 仍为病例客观测量（含全量元素的体积等），`seg` 为当前修正后的完整标签；
  不写出其他元素的 STL，且元素显隐状态不影响导出。同时修复 `CaseSession.element_meshes` 的缓存判断：
  允许只补算部分标签而不把缓存标成“已全量”，之后整例导出会复用已有网格并补齐其余元素。
- **自动化验收开关**：新增 `--auto-export`（触发与底部按钮相同的 `_export` 槽）与 `--auto-export-element LABEL`
  （与右键导出相同的 `_export_element` 槽），仅供验收/截图，不影响普通交互。

### 7.2 仓库环境测试（打包前）

- **完整 pytest：192 passed, 3 warnings, 34.36 s**（本地 Windows、Python 3.13.14、offscreen Qt、GUI 构建 venv）。
  新增 `tests/test_gui_export.py`（7 项）：真实点击 `metrics_panel.export_button` 后台写出 36 个 STL + `metrics.json` +
  `check_report.json` + seg，断言进度条可见、百分比与阶段消息实时更新（提取等值面/写出 STL/逐元素校验，覆盖 36 个元素）、
  `QMessageBox.information` 被调用、结束后按钮恢复；`export_action.trigger()`（菜单/工具栏/Ctrl+E）真实写出；
  右键菜单仅对元素行弹出并发出正确标签；右键导出只产生 `tooth_43.stl` 且 `check_report.elements == ["tooth_43"]`，
  随后整例导出仍补齐全部 36 个 STL；自动化槽返回已启动 worker；无病例/忙时不启动 worker、不弹错误框。
  `exporter/session` 另有进度单调、阶段覆盖、取消异常和未知元素报错的回归。
- **源环境真实病例端到端导出**（`D:\OralSegAcceptance\gui_pred_out\predictions\ToothFairy2F_023_prediction`）：
  `run_gui.py --offscreen --case-dir ... --auto-export` exit 0，写出 36 个 STL 与报告；`--auto-export-element 27` exit 0，
  仅写出 `tooth_43.stl`、`check_report.elements=tooth_43`、`watertight_all=true`。

### 7.3 重新打包后的冻结版验证

- 重新执行 `packaging/build_release.ps1`，交付目录 `dist/OralSeg-1.0.0-win64` 重建（`BUILD_INFO.json`
  `built_at_utc=2026-12-18T10:12:04+00:00`；版本仍为 `1.0.0` / `oralseg-win64-v1.0.0`）。
- 冻结版 `OralSeg.exe`（scrubbed 环境，PATH 仅 System32/Windows，清空 `PYTHON*`/`VIRTUAL_ENV`/`CONDA*`/`ORAL_SEG_*`，
  `LOCALAPPDATA`/`TEMP` 指向全新目录）在真实预测病例上：
  - `--auto-export`（菜单/工具栏导出槽，与底部按钮同一 `_export`）exit 0，墙钟 **43.9 s**，在指定输出根写出
    `ToothFairy2F_023/mesh/` 下 **36 个 STL** + `metrics.json` + `check_report.json` + seg（`check_report` 36 元素；真实病例
    判定“存在非水密元素”，文件已写出并如实标注）；
  - `--auto-export-element 27`（右键单元素槽）exit 0，墙钟 **40.6 s**，只写出 `mesh/tooth_43.stl`，`check_report.elements=["tooth_43"]`、
    `watertight_all=true`、`verdict=可交付（水密性通过）`；
  - 冻结 `OralSegCli.exe version --json` exit 0，`frozen=true`，版本/指纹/运行时包数与之前冻结值一致。
- 最终文件清单与哈希见交付目录 `SHA256SUMS.txt`（**36,150 项全量复核，0 项缺失/不匹配**，耗时 101.8 s）与 `MODEL_MANIFEST.sha256`
  （6 项全部匹配，bad=[]）；交付目录 36,151 个文件、6,949,429,578 字节，`BUILD_INFO.json` 中运行时冻结包仍为 82 项。

## 8. 2026-12-18（续）预测碎片治理与用户帮助整改（版本号仍为 1.0.0）

### 8.1 数据可靠性核查与决策

- 复核本机训练/推理资产：公开 ToothFairy2 469 例（329 训练 / 70 验证 / 70 独立测试；Dataset112 原始 0–36 标注、Dataset113 coarse 0–5、Dataset115 fine 0–32 共用同一划分与标注体系），原始 NIfTI 读回几何 410×410×274 @0.30 mm 与既有评估一致；原始 coarse/fine 预测、GT 哈希和既有评估报告均在 `D:\nnunet_tf2\eval\unified36_validation_20261216\reports` 留档。
- 未发现其他经许可、可核验脱敏与标签一致性的本地额外数据；本轮**未引入未经核实的外部患者数据、未重训模型**（重训需要合规新增数据/额外算力并须用未参与规则选择的独立测试集验收）。因此采用确定性训练后处理；若后续把上颌骨/牙槽管用于临床级用途，仍需合规数据重训与独立验收。

### 8.2 后处理规则与代码影响

- 位置：`src/oral_segmentation/inference.py` 的 `compose_unified36` / `_clean_non_tooth_structures`；离线评估脚本 `assignment1/training_workspace/00_scripts/25_compose_unified36.py`、`23_postprocess_tooth_predictions.py` 同步实现。牙齿包围盒加速（只对单牙包围盒做 6-连通标记，数学上等价于全量标记，回归测试用随机不规则数据逐体素比对参考全量实现一致）把 70 例组合耗时从约 14.7 s/例降到数秒/例。
- 顺序：cleaned fine 牙齿 1–32 覆盖 coarse 非牙后，再对最终 33–36 掩膜做 6-连通清理（只删整块，不重标、不做形态学、不触碰牙齿/其他标签/几何/灰度）：
  - 33 上颌骨：仅当最大连通块 ≥ `maxilla_min_voxels`（默认 10000 体素）时保留该最大块，否则清空该例上颌骨；不再保留第 2/3 大块。
  - 34 下颌骨：仅保留最大连通块。
  - 35 左牙槽管：删除 < `canal_left_min_voxels`（默认 1000 体素）的碎片，保留较大的多支。
  - 36 右牙槽管：仅保留最大连通块；纯碎片治理，右管仍不可靠。
- 配置接口兼容：`InferenceConfig` 新增 `maxilla_min_voxels=10000`、`canal_left_min_voxels=1000`，可用 `ORAL_SEG_MAXILLA_MIN_VOXELS` / `ORAL_SEG_CANAL_LEFT_MIN_VOXELS`、用户 JSON 或 CLI/脚本 `--maxilla-min-voxels` / `--canal-left-min-voxels` 覆盖；原 `min_component_voxels=500` 对牙齿行为不变。预测报告 schema 仍为 `oral-unified36-prediction-v1`（向后兼容新增键）：`models.composition` 记录三个阈值、逐标签规则与 `rule_fingerprint`（默认 `b942398022d571ef`）；`composition.non_tooth_cleaning` 记录各标签 `rule/min_voxels/input_components/kept_components/removed_components/removed_voxels/cleared`，并记录 `non_tooth_fragment_voxels_removed`；`quality.notes` 用用户语言说明碎片清理及边界。
- 旧阈值 `min_component_voxels` 的单测夹具（极小合成数组）以 `maxilla_min_voxels=1, canal_left_min_voxels=1` 保持原测试意图；另新增默认后处理规则与门槛/清空/参数校验的专项回归。

### 8.3 70 例内部验证结果（生产版 `compose_unified36` 重算，既有 raw coarse/fine 预测；非独立测试）

- 逐例回读验证 `uint8` 规范 36 类、形状/仿射不变、旧/新牙齿掩膜逐体素一致（70/70）。详细表见 [验证报告第 0 节](../unified36_validation_report.md)；汇总：上颌骨标准 Dice 0.1497→**0.4109**、present-only 0.4762→**0.5977**、中位 0.5331→**0.8020**、微平均 0.6244→**0.8108**，连通块总数 6,437→**31**，有输出例 70→31（48 例 GT 无标注中 38 例不再输出，但仍有 10 例 GT 未标注却输出）；下颌骨标准 0.9795→**0.9822**、最差 present 0.9214→**0.9506**、FP 1,195,563→577,664、连通块 7,704→**70**（每例 1 块）；左牙槽管 0.5801→**0.5814**、267→**162** 块；右牙槽管 0.1124→**0.0280（下降）**、113,141→**70** 块。四类非牙总连通块 127,549→**333**，删除碎片体素 3,051,109。
- 负面代价如实保留：GT 有上颌标注 22 例中，1 例 `ToothFairy2P_511` 因最大块 3,144 < 10000 被清空（旧 Dice 0.044→0）；另有 4 例最大块位置不重叠，旧 Dice 0.035–0.387 → 0。上颌绝对精度仍不足、不能作解剖/手术依据；右管不能用于避让或临床决策。规则与阈值同样在验证集选定，未用独立测试集验收，不能宣称泛化改善或临床达标。

### 8.4 用户可见帮助文本整改（版本不变，仍 1.0.0）

- 界面标题：初始窗口改为“口腔影像识别分割系统 OralSeg v1.0.0”；载入后为“OralSeg v1.0.0（规范 36 类）— 病例 …”。左栏标题“元素列表”，右栏“三维网格”，底部“客观测量参考与可打印性校验”“数据充分性判定”（均不再带 P1–P8/FU 等编号）。
- 菜单/动作/状态/信息框：预处理动作改为“预处理（覆盖率判定、0.30 mm 重采样与归一化）…”；预测/加载/恢复状态与信息框统一用“分割模型”“两阶段模型组合结果”“逐牙模型 + 颌骨/牙槽管模型”“仅作可视化参考、右牙槽管不可靠”；`_about()` 改为面向用户的功能说明（保留质量边界和免责声明）；界面文案不再出现 P7/P8、P5/P6、FU2.1、IF-2、coarse/fine、CDR/原型等开发内部说法；内部代码注释/测试说明等非用户可见处仅做必要清理。
- CLI：`--help`/`inspect`/`preprocess` 输出改为用户语言（“影像基本信息”“覆盖率判定”；移除旧“牙齿为合并类”的错误提示；`predict --help` 说明两阶段模型与新增阈值参数）。`DELIVERY_README.txt`、`README.md`、`docs/environment_and_startup.md`、接口文档更新并保持用户语言；测试新增 `test_user_visible_help_text_has_no_internal_phase_codes` 对窗口/菜单/按钮/标签/工具提示/关于对话框/GUI 与 CLI 帮助逐项断言不含内部编号。报告 schema/键名（如 `models.composition`）与自动验收开关名称属于程序接口，保持兼容。

### 8.5 源码验证、重新打包与冻结验收

- **完整 pytest（最终源码）**：`196 passed, 3 warnings in 36.01 s`（本地 Windows、Python 3.13.14、offscreen Qt；`PYTHONDONTWRITEBYTECODE=1`）。`27_self_test_unified36.py` 合成自检输出 `UNIT_TESTS_OK`（含新后处理规则/阈值/输入不修改/确定性/几何测试）。
- **源环境真实病例 GUI 后台预测**（`run_gui.py --offscreen --auto-predict`，输入既有真实 `ToothFairy2F_023` NIfTI）：exit 0，墙钟约 4 分 45 秒；报告 `completed`、`flags=[]`、`generator={1.0.0, v2, frozen:false}`；输出规范 36 类 `(410,410,274) uint8`，上颌骨 **1 块**（385,774 体素；清理前 398 块）、下颌骨 **1 块**（2,161,722 体素；旧 158 块）、左牙槽管 2 块（39,203 体素）、右牙槽管 **1 块**（771 体素；旧 1,777 块）；清理删除碎片 251,729 体素；32 个牙位标签保留。证明新后处理在真实推理链路按规则生效，不是精度证据。主窗口截图非空。
- **最终重新打包**：`packaging/build_release.ps1` 输出 `dist/OralSeg-1.0.0-win64`（实际在暂存 `D:\oralseg_build_env\dist_new\OralSeg-1.0.0-win64` 构建后复制到交付目录）；`BUILD_INFO.json` `built_at_utc=2026-12-18T15:18:41+00:00`，`app_version=1.0.0`、`interface_version=v2`、`delivery_id=oralseg-win64-v1.0.0`，运行时冻结包仍 82 项；交付目录 **36,152 个文件、6,949,446,575 字节（约 6,628 MiB）**；`SHA256SUMS.txt` 列 36,151 个文件（不含清单自身）**全量复核 36,151 项 0 不匹配、0 缺失（85.1 s）**；`MODEL_MANIFEST.sha256` 6 项全部匹配、`bad=[]`。
- **最终冻结 GUI（scrubbed 环境：PATH 仅 System32/Windows，清空 `PYTHON*`/`VIRTUAL_ENV`/`CONDA*`/`ORAL_SEG_*`，`LOCALAPPDATA`/`TEMP`/`APPDATA`/`USERPROFILE` 指向独立验收目录）真实病例 `--auto-predict`**：exit 0、**墙钟 269.5 s**（含启动/渲染/截图）；报告 `status=completed`、`flags=[]`、`generator={app_version:1.0.0, interface_version:v2, frozen:true}`，耗时 coarse 101.509 s、fine 120.495 s、组合/清理 4.11 s；`inference.log` 仅引用交付目录内 `runtime/python/python.exe`，不含旧训练 venv 或 `D:\nnunet_tf2` 路径；输出 `uint8 (410,410,274)`、0.30 mm、前景标签 1–36 全部在；上颌骨 **1 块/385,776 体素**、下颌骨 **1 块/2,161,723 体素**、左牙槽管 **2 块/39,202 体素**、右牙槽管 **1 块/772 体素**；删除碎片 251,722 体素、`rule_fingerprint=b942398022d571ef`；用保存的 raw coarse/fine 经生产版 `compose_unified36` 重算与最终 seg **逐体素相等**；报告 `notes` 为新用户语言。主窗口截图 2520×2006（17,134 色、std 47.1）、三维截图 788×1410（10,588 色、std 72.7）非空；stderr 0 字节，stdout `auto task finished ok=True exit=0`。运行后交付目录 `_internal/trainers/` 与仓库 `trainers/` 均未生成 `__pycache__`（推理子进程现在显式设置 `PYTHONDONTWRITEBYTECODE=1`）。
- **最终冻结 GUI `--auto-export`**：对上述新预测输出 `/case-dir` 触发与底部导出按钮相同的槽，exit 0、墙钟 **42.6 s**，在输出根 `ToothFairy2F_023/` 写出 **36 个 STL**（`mesh/tooth_*.stl` + 非牙 4 个）、`metrics.json`（`canonical36`）、`check_report.json`（36 元素、总判定“存在非水密元素，请先修正再交付”、未验证项 self_intersection/min_wall_thickness）与修正后的 seg，共 **39 个文件**；导出链路在新包仍可用。
- **发布资产与 GitHub Release**：Git 提交 `b11459fd568500d344b91037be9b2c4c373e2637`（`main`）已推送；GitHub Release [`oralseg-win64-v1.0.0`](https://github.com/1e4-hub/oral-segmentation-system-2026/releases/tag/oralseg-win64-v1.0.0)（release id `488097198`，tag/目标 commit 同上，非草稿、非预发布，发布时间 2026-12-18T15:31:05Z）已发布。交付目录体积超过 GitHub Release 单文件 2 GiB 上限，因此压缩并分part上传（构建资产在 `D:\OralSegReleaseAssets_final`）：整包 `OralSeg-1.0.0-win64.zip` 4,048,992,396 字节（SHA-256 `d8bba6d613fe5992e927c4fab267d112acad6d43568e90780e86adc1b1ee9e89`），拆分为 3 个 part：

| Release 资产名 | 字节数 | GitHub API 回报 SHA-256 | asset id |
|---|---:|---|---:|
| `OralSeg-1.0.0-win64.zip.part001` | 1,992,294,400 | `ba6c72b5c65c0c4104a645dd98a275d210d8d259c002a218f6397a43a7a5749e` | 901739358 |
| `OralSeg-1.0.0-win64.zip.part002` | 1,992,294,400 | `a00ac4719ec8bde401df5432607067ad1069caea65030baf0d8714ab6d76ec04` | 901754718 |
| `OralSeg-1.0.0-win64.zip.part003` | 64,403,596 | `bab173f1cdae99b33a3de4c4c0158d1d94d65ca920e64057cfa9f86afb3f5d68` | 901769749 |

  同一 Release 还附 `ASSETS_SHA256SUMS.txt`（asset 901738619，含整包与分卷哈希）、`OralSeg-1.0.0-win64.zip.sha256`（901738703）与 `DELIVERY_README.txt`（901738947）。6 个资产在 API 中均为 `uploaded`，GitHub 计算的 SHA-256 摘要与本地逐字节一致；公开下载链接（经代理 HEAD）返回 HTTP 200。恢复方法：同一目录下载三个 part 后执行 `copy /b OralSeg-1.0.0-win64.zip.part001+part002+part003 OralSeg-1.0.0-win64.zip`（或 Linux `cat ... > zip`），校验合并后 zip SHA-256 等于整包值，再解压得到 `OralSeg-1.0.0-win64/`。Git 仓库只提交源码/测试/文档（`dist/`、运行时、权重、日志、验收产物均被 .gitignore 排除且未入库，提交中无 dist/STL/NIfTI/权重/缓存文件）。
