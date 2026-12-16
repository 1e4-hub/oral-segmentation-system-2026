# P7 / P8 环境与启动（GUI 原型）

本文补充仓库现有文档：`README.md` 里写的"依赖版本和可运行启动命令待首个环境文件
确定后补充"，就是指本文。归属：**P7 结果呈现 + P8 交互与流程**。

## 1. 目录结构（本轮新增）

```text
gui_workspace/
├─ .venv/                     # 本地虚拟环境（.gitignore 已排除，不提交）
├─ requirements.txt           # 依赖清单（名字 + 版本下限）
├─ requirements.lock.txt      # 实机验证过的精确版本（pip freeze）
├─ run_gui.py                 # 一键启动脚本
├─ docs/
│  ├─ interface_and_file_layout.md    # 公共接口约定 v2（规范 36 类，2026-12-16 更新）
│  └─ environment_and_startup.md            # 本文
├─ src/oral_segmentation/
│  ├─ case_model.py           # CaseModel + 规范 36 类标签语义（1–32 FDI，33–36 非牙）
│  ├─ loader.py               # P1 影像导入与完整性校验
│  ├─ extract.py              # P4 逐元素等值面提取（VTK marching cubes，mm，1:1）
│  ├─ metrics.py              # P5 客观测量（体积/包围盒/连通域/质量自检）
│  ├─ exporter.py             # P6 STL/分元素文件导出 + 水密性校验
│  ├─ undo.py                 # P8 画笔修正的撤销/重做（≥20 步）
│  ├─ session.py              # GUI 会话对象（网格缓存、显隐、笔刷、导出）
│  ├─ pipeline.py             # 后端串联，对外入口 run(case_dir)
│  ├─ synthetic.py            # 合成演示数据（不接触真实患者影像）
│  └─ ui/                     # P7 三视图 + 3D、P8 元素树/面板/异步
├─ tests/                     # pytest：合成数据，不依赖真实病例
├─ data/ output/ logs/        # 本地目录（.gitignore 已排除）
```

## 2. 安装依赖

```powershell
# 在 gui_workspace 目录下执行
py -3.13 -m venv .venv            # 本机实测：Python 3.13.14
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

网络慢或镜像不通时（本机实测镜像会 `SSL: UNEXPECTED_EOF_WHILE_READING`），换镜像或换工具：

```powershell
uv pip install --python .venv\Scripts\python.exe `
    --index-url https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt
```

## 3. 启动

```powershell
# 空界面，自己在「文件」菜单选病例
.\.venv\Scripts\python.exe run_gui.py

# 直接载入合成演示数据（不读真实患者数据，最快看到界面）
.\.venv\Scripts\python.exe run_gui.py --demo

# 打开病例目录（含 {case_id}_0000.nii.gz 与规范 36 类 {case_id}_seg.nii.gz）
.\.venv\Scripts\python.exe run_gui.py --case-dir data\case001

# 只给影像文件（没有 seg 时只能浏览影像）
.\.venv\Scripts\python.exe run_gui.py --image data\case001_0000.nii.gz --seg data\case001_seg.nii.gz

# 路径约定：仓内目录/文件名全 ASCII；以下真实示例的输入与病例输出均在 ASCII 路径下。
# 外部原始影像、未入库的本地预测请放在 ASCII 绝对路径下（SimpleITK 不兼容中文路径）。
# v2 真实示例：统一 36 类单病例（逐牙来自 fine，上/下颌骨及牙槽管来自 coarse）
.\.venv\Scripts\python.exe run_gui.py `
  --image "D:\nnunet_tf2\raw\Dataset112_ToothFairy2\imagesTr\ToothFairy2F_023_0000.nii.gz" `
  --seg "..\fine_single_case_test_20261216\ToothFairy2F_023_unified36_seg.nii.gz" `
  --case-id ToothFairy2F_023
```

> **不要用 v2 GUI 打开旧版 coarse 0–5 预测。** 旧 2/3 是上颌骨/下颌骨，在 v2 会被正确
> 按数值显示成牙 12/13，造成"颌骨变成牙"的假象；v2 不自动识别旧口径。旧 fine-only
> 32 类文件也不能当统一 36 类导入（它没有 33–36）。

无显示器环境可加 `--offscreen`，配合截图留证：

```powershell
.\.venv\Scripts\python.exe run_gui.py --demo --screenshot output\demo.png --exit-after 3
```

## 4. 界面与操作

| 区域 | 内容 | 操作 |
|---|---|---|
| 左 | 元素树（P8） | 勾选框切换显隐；双击定位并重置三维视角；「全部显示/隐藏」批量切换 |
| 中 | 三视图（P7） | 轴位 Z / 冠状位 Y / 矢状位 X；滚轮或滑条翻页；Ctrl+滚轮缩放、Shift+滚轮调窗宽窗位；左键点击设置十字线（三视图联动）；右键拖动平移；方向键/PageUp/PageDown 翻页 |
| 右 | 三维网格（P7） | 鼠标转/平移/缩放；工具栏「重置三维视角」；「剖切显示（轴位）」+ 滑条可剖开看内部；半透明的是"仅可视化"类别 |
| 下 | 测量与导出（P5/P6/P8） | 客观测量表、质量自检分、网格校验报告、选择输出目录、导出 STL / 分元素文件 |

画笔修正（P8）：

1. 工具栏选「画笔」或「橡皮」（快捷键 `B` / `E`）；
2. 选目标标签与半径（`[` / `]` 调整半径）；
3. 在三视图里左键拖动涂改；**松开左键记一步**，`Ctrl+Z` 撤销、`Ctrl+Shift+Z` 重做（默认保留 50 步，满足 SSR-4.6 的 ≥20 步）；
4. 修正后网格会按需重算（`M` 手动重算）。

## 5. 导出布局（遵循接口文档 v2 §4）

```text
output/{case_id}/
├─ {case_id}_seg.nii.gz    # 医师修正后的规范 36 类标签（V20 掩膜补丁的结果，0–36）
├─ mesh/
│  ├─ tooth_11.stl … tooth_18.stl     # 标签 1–8，每颗一个独立三角网格
│  ├─ tooth_21.stl … tooth_28.stl     # 标签 9–16
│  ├─ tooth_31.stl … tooth_38.stl     # 标签 17–24
│  ├─ tooth_41.stl … tooth_48.stl     # 标签 25–32
│  ├─ maxilla.stl                     # 标签 33（上颌骨）
│  ├─ mandible.stl                    # 标签 34（下颌骨）
│  ├─ canal_left.stl                  # 标签 35（左牙槽管）
│  └─ canal_right.stl                 # 标签 36（右牙槽管）
├─ metrics.json            # 逐元素客观测量（体积、包围盒、连通域、质量自检）
├─ check_report.json       # 逐元素水密性/非流形边校验；自交与最小壁厚标为「未验证」
└─ mask_patches.json       # 仅在有修正时写出；人工修正补丁清单（可追溯到切片与体素数）
```

- 单位 mm、比例 1:1；每个实际存在的标签输出独立 STL（完整病例 36 个），**不再有 `teeth.stl`**。
- 无界面选择性导出：`export_case.py --case-dir ... --elements tooth_11,tooth_43,mandible`
  或 `session.export(out_dir, elements=["tooth_43"])`。
- 网格水密性按当前二值掩膜如实报告，不自动补洞；真实 F_023 统一输出中部分牙位及上/下颌骨
  仍非水密，详见 §11。水密与否不等于临床精度，自交/最小壁厚仍未验证。

## 6. 测试与命令行工具

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v          # 107 项 = 106 通过 + 1 跳过（非 ASCII 路径用例）
.\.venv\Scripts\python.exe scripts\write_demo_case.py  # 生成规范 36 类合成演示病例到 data\demo001
.\.venv\Scripts\python.exe scripts\export_case.py --case-dir data\demo001   # 无界面导出
.\.venv\Scripts\python.exe scripts\export_case.py --case-dir data\demo001 --elements tooth_11,tooth_43,mandible
.\.venv\Scripts\python.exe scripts\verify_demo.py      # demo 走查：36 独立元素/显隐/撤销/导出/截图校验
.\.venv\Scripts\python.exe scripts\verify_real_case.py # 真实病例（规范36类统一输出）无界面全链路（P1→P4→P5→P6）
.\.venv\Scripts\python.exe scripts\shot_stats.py output\demo_20261215.png   # 截图内容统计
```

测试默认用 **offscreen** 平台并且**不创建 VTK 原生窗口**（`conftest.py` 里设置
`QT_QPA_PLATFORM=offscreen`、`ORAL_SEG_DISABLE_3D=1`）；三维视图的真实渲染请用
`run_gui.py` 在有显示器的机器上验证。全部测试只用合成数据，不读患者影像。
测试的临时目录用项目内 `logs/_tmp_tests`（不使用 pytest 的 `tmp_path`），
因为部分受限环境下系统临时目录不可写。

## 7. 当前实现边界（写在明面上，不含糊；v2 更新于 2026-12-16）

| 项 | 状态 |
|---|---|
| 读入**已分割**的规范 36 类 `{case_id}_seg.nii.gz`（0–36）→ 三视图 + 3D + 元素树 + 修正 + 导出 | **已实现并测试**：32 牙位逐颗独立，33–36 非牙分类映射；共 36 元素 |
| P2 预处理（0.30 mm 重采样、覆盖率判定） | **未接入**（属郑东旭；本原型直接读已预处理的数据） |
| P3 推理封装（coarse/fine 权重） | **未接入**（属李霁早）；缺 seg 时 import 会**明确报错**，不会假装成功；GUI 只读离线传入的统一结果 |
| 旧版 coarse 0–5 直接输入 | **不再支持为默认口径**；与 v2 数值重叠无法自动识别，旧文件需重新预测/显式转换或查看 v1 历史版本 |
| 逐颗牙独立选择/显隐/导出 | **已实现**：32 个独立元素、独立 STL；不表示每个牙位都达到临床精度 |
| 逐牙/骨/管精度 | **由模型验证决定，不是 GUI 保证**：GUI 仍仅对下颌骨标“承诺精度”，牙齿标“精度因牙位而异、不作临床精度承诺”，33/35/36 仅可视化 |
| 网格自交、最小壁厚检查 | **未实现**，`check_report.json` 里标为「未验证」 |
| 打印执行（FU3.3）、口扫采集（FU1.1） | 设计保留，不在原型范围 |

## 8. 医疗边界（界面常驻）

> 本系统输出为三维模型与几何测量结果，仅供修复体设计与 3D 打印参考，不构成诊断结论。临床决策须由具备资质的医师作出。

- `RELIABLE` 仅包含 `34`（下颌骨）；上颌骨、左右牙槽管（33/35/36）标“仅可视化、精度未承诺”。
- 32 个牙位是独立标签，可单独选择/导出，但**仅表示接口能力**，不代表逐牙精度均已可靠或可临床使用。
- 当前真实统一示例的骨/管部分来自 coarse 预测：该单例上颌骨 Dice 0.7438、下颌骨 0.9791、
  左/右牙槽管 0.5901 / 0.0933，牙槽管（尤其右）不可用于避让或临床决策；逐牙部分来自修正后的
  fine 预测（单例均 Dice 0.96602；70 例原始/后处理平均 Dice 0.65195 / 0.72753，均非临床定稿）。

## 9. 与接口文档 v2 §4 的同步

接口文档 v2 已反映基线升级：`{case_id}_seg.nii.gz` 为 0–36 规范标签，`mesh/` 按
`ELEMENT_KEYS` 输出独立 `tooth_11`…`tooth_48` 与非牙四类 STL；`check_report.json`
（水密性/非流形边；自交、最小壁厚未验证）与有修正时才生成的 `mask_patches.json`
已写入 §4。后续若改变网格命名或公共标签，仍按接口文档 §5 先组内确认并同步测试/实现。

## 10. 本机环境核验与实跑记录（2026-12-15；v1 coarse 阶段历史，已由 §11 取代）

> 目的：把"这台机器上真的能跑"这件事写死，别人接手不用再猜。全部命令都在 `gui_workspace` 下执行。
> 本节保留 v1 当时的测试计数与跳过原因；当时检出目录含中文，仓库已于 2026-12-16 统一改为 ASCII 路径，当前复验见 §11。

**环境**：`.venv` 用 `py -3.13 -m venv .venv` 新建（**本机原先没有 .venv**），Python **3.13.14**；
依赖用 uv + 阿里云镜像装（`uv pip install --index-url https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt`）
——**清华源当时 SSL 不通**（`SSL: UNEXPECTED_EOF_WHILE_READING`），默认 PyPI 能通但很慢。
装完逐条比对 `requirements.lock.txt`：PySide6 6.12.1 / shiboken6 6.12.1 / vtk 9.7.2 / pyvista 0.49.3 /
pyvistaqt 0.14.1 / numpy 2.5.5 / scipy 1.18.1 / nibabel 5.5.0 / SimpleITK 2.5.8 / pytest 9.2.0 —— **完全一致**。

**测试**（`python -m pytest tests -q`）：**101 passed, 1 skipped**，10.1 s。
被跳过的是 `tests/test_nifti.py:56`（非 ASCII 路径用例，本机项目目录是中文，属预期跳过，不是失败）。
日志：`logs/pytest_run_20261215.txt`。

**demo 实跑**（有显示器，真窗口渲染）：

```powershell
.\.venv\Scripts\python.exe run_gui.py --demo --screenshot output\demo_20261215.png --exit-after 6
```
→ `output\demo_20261215.png`（主窗口 2520×1470）与 `output\demo_20261215_3d.png`（三维 788×826，**VTK 渲染正常**）。
日志：`logs/demo_run_20261215.txt`。

**走查脚本**（不用眼睛也能判定界面对了）：`scripts\verify_demo.py` —— 装配 + 真实交互（显隐→画笔→撤销→重做→导出）+ 截图/导出物校验，**全项通过**。
它同时把导出写进 `output\demo_check\demo001\`（`demo001_seg.nii.gz`、`metrics.json`、`check_report.json`、
`mask_patches.json`、`mesh\*.stl` 五个）。

**真实病例实跑**（合成数据之外的链路，之前没人验过）：

```powershell
.\.venv\Scripts\python.exe run_gui.py `
  --image "D:\nnunet_tf2\raw\Dataset112_ToothFairy2\imagesTr\ToothFairy2F_023_0000.nii.gz" `
  --seg  "coarse_single_case_test_20261214\ToothFairy2F_023_seg.nii.gz" `
  --case-id ToothFairy2F_023 --output-dir output\real_case `
  --screenshot output\real_20261215.png --exit-after 30
.\.venv\Scripts\python.exe scripts\verify_real_case.py      # 无界面全链路 P1→P4→P5→P6
```

实测：读入 **9.5 s**（影像 52 MB，274×410×410，HU −1000~3071）、提网格+导出 **10.7 s**；
`mesh\mandible.stl` 36.7 MB / 752,370 面。`verify_real_case.py` 的输出见 `logs/verify_real_case_20261215.txt`。

**两条必须记住的实测结论**

1. **水密性随病例而变，GUI 只如实报告**：F_023 上 `teeth / maxilla / mandible` 不水密（开放边 1198 / 4656 / 654），
   `canal_left / canal_right` 水密 —— 与 CDR 记录的患者 A（牙齿水密、下颌骨/上颌骨不闭合）**不矛盾**，
   因为开口取决于哪些结构贴到了视野边界。修复手段（掩膜四周补 3 体素再 marching cubes）
   在 `_make_printable.py` / `trial_print\sealing_report.md`，**未接入 GUI**（属 P6 未闭合项）。
2. **坐标约定**：ToothFairy2 的 NIfTI 是 **LPS** 朝向（nibabel `aff2axcodes = ('L','P','S')`，
   affine 对角 (−0.3, −0.3, +0.3)）。GUI 的 STL 在 **LPS / 索引空间**（实测 STL 包围盒
   X[9.2,108.8] Y[10.1,122.7] Z[0.0,78.2] ≡ 掩膜索引空间 X[9.3,108.6] Y[10.2,122.7] Z[0.0,78.0]），
   与 SimpleITK/ITK 物理坐标一致，**与 CDR trial_print的坐标约定一致**；
   但在 **3D Slicer（RAS 显示）里与影像叠加时 X/Y 会镜像** —— 核对/算偏差前要把 STL 的 (x,y) 取反，
   或按 NIfTI affine 变换。**打印本身不受影响**（导出的 STL 自洽）。GUI 的 `metrics.json`
   已在 `quality.warnings` 里写明"direction 不是单位阵…原型已知限制"。

**本轮新增的核验脚本**（都在 `scripts/`）：`verify_demo.py`（demo 走查 + 截图统计）、
`verify_real_case.py`（真实病例无界面全链路）、`shot_stats.py`（截图内容统计，留证用）。

## 11. v2 规范 36 类基线核验（2026-12-16）

> 本节为当前有效核验；§10 是 v1 coarse 阶段历史记录。全部命令在 `gui_workspace` 下用同一 `.venv`（Python 3.13.14）运行。

**自动化测试**：仓库统一为 ASCII 路径后，`python -m pytest tests -q` → **107 passed**（11.72 s，0 跳过；原先因中文检出路径而跳过的 ASCII 路径专项已实际执行通过）。迁移前在原中文路径为 106 passed, 1 skipped；差异仅来自检出位置，没有删减测试。建议把仓库 clone 到全 ASCII 的绝对路径（如 `D:\oral-segmentation-system-2026`）；仓库内相对路径已全部 ASCII，但 Windows 上 SimpleITK 直接打开外部中文病例路径仍不兼容，GUI 默认经 nibabel 读取。
新增/迁移断言覆盖：v2 `LABEL_SCHEME=canonical36`、1–32 每牙唯一导出键与32色、33–36 非牙映射、
同值异义回归（`label_name(2/3/4/5)` 必须是牙 12/13/14/15）、`RELIABLE={34}`、`VISUAL_ONLY={33,35,36}`、
35/36 牙位单个连通域、单颗牙独立选择/导出、画笔 36 项、三视图/元素树/主窗口文案和导出 36 个 STL。

**合成体模与 demo 走查**：合成体模已升级为规范 36 类（32 个独立示意牙位 + 上颌骨 + 下颌骨 + 左右牙槽管；
仅覆盖标签空间与流程，不是精确解剖或精度依据）。`scripts/verify_demo.py` 全项通过：
元素树 36 项（下属 32 牙 + 上颌骨 + 下颌骨 + 左右牙槽管）、3 个分组含“逐颗牙（FDI 独立标签，可分别选择/导出）”、
显隐/画笔/撤销/重做正常、导出 `mesh/` 恰为 **36 个独立 STL**（`tooth_11`…`tooth_48` + 4 非牙，无 `teeth.stl`），
`metrics.json` 含 `quality.label_scheme="canonical36"`；生成的新 demo 主窗口/三维截图经统计为有内容
（2520×1928 / 788×1362）。输出写临时核验目录，未把合成数据提交 Git。

**真实病例实跑（ToothFairy2F_023 + 规范36类统一输出）**：

```powershell
.\.venv\Scripts\python.exe scripts\verify_real_case.py --out D:\nnunet_tf2\eval\gui_real_unified36_check
# 实测：P1 读入并完成指标约 16.2 s；提网格 + 导出约 6.1 s（实际输出 36 个独立 STL）
# ASCII 路径统一后复验（2026-12-16，默认相对路径 ../fine_single_case_test_20261216，P1 16.5 s、P4/P6 6.1 s）：退出码 0，仍为 36 个独立 STL、21 水密 / 15 非水密
.\.venv\Scripts\python.exe run_gui.py --image "D:\nnunet_tf2\raw\Dataset112_ToothFairy2\imagesTr\ToothFairy2F_023_0000.nii.gz" `
  --seg "..\fine_single_case_test_20261216\ToothFairy2F_023_unified36_seg.nii.gz" `
  --case-id ToothFairy2F_023 --screenshot D:\nnunet_tf2\eval\gui_real_v2_20261216.png --exit-after 8
```

- P1 读入真实影像/统一标签成功：shape `(274,410,410)`、间距 0.30 mm、uint8 取值 **0–36** 全出现、`label_scheme=canonical36`、前景元素 36。
- P5 对每颗牙独立给出体积/包围盒/连通域（FDI 11–48 与 33–36 名称/顺序正确），`RELIABLE` 仅下颌骨；牙齿提示为“逐牙独立，精度因牙位而异”。
- P4/P6 为真实病例成功写出 **36 个独立 STL**：`tooth_11…tooth_48` 与 `maxilla/mandible/canal_left/canal_right`；本轮真实 GUI 启动、三视图/元素树/三维渲染窗口截图成功（主窗口 2520×1928、三维 788×1362，统计均为有内容）；自交/最小壁厚仍未验证。
- **水密性如实报告**：本病例 36 个元素中 21 个当前二值等值面水密（19 颗牙 + 左右牙槽管）、15 个非水密（13 颗牙 + 上颌骨/下颌骨）；`check_report.json` 总体不声称可交付，需后续封口/修网格，不属本次标签适配范围。
- **模型质量没有因 GUI 更新而改变**：牙的 Dice 与骨/牙槽管限制见 `../fine_single_case_test_20261216/test_notes.md`；其中牙槽管（尤其右）弱，应仅作查看。测试脚本只读取该真实病例作离线核验，未把它写入自动化测试或提交到仓库。
