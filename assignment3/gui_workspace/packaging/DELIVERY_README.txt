口腔影像识别分割系统 OralSeg 1.0.0 — Windows x64 交付包
====================================================================
本目录是可直接运行的交付软件（解压/复制整个目录，不要只复制 exe）。
它只依赖目录内的推理模型、独立推理运行时和 Windows 系统组件，不需要
云容器、预装 Python、现有虚拟环境或训练数据目录中的任何文件。

目录结构
--------
OralSeg.exe             图形界面（三视图/三维显示/画笔修正/导出；导入、预处理与预测均可在此运行）
OralSegCli.exe          无界面命令行（version/inspect/preprocess/predict/export）
_internal/              图形界面运行库与只读资源（config/preprocess.json、trainers/）
_internal_cli/          命令行运行库与只读资源
runtime/python/         随包独立 Python 3.13 + PyTorch 2.11.0+cu128 + nnU-Net 2.8.1
models/unified36-coarse-fine-v1.0/   两枚发布权重与 plans/dataset 配置（只读）
models/_nnunet_scratch/ nnU-Net 需要的空 raw/preprocessed 占位目录
DELIVERY_README.txt / BUILD_INFO.json / MODEL_MANIFEST.sha256 / SHA256SUMS.txt
config/preprocess.json  预处理默认配方副本（只读留档）

本机要求
--------
* Windows x64；
* 使用真实模型推理时需要 NVIDIA GPU + 可用的 CUDA 12.8 驱动栈（随包 PyTorch cu128），
  本项目在 RTX 5060 Laptop 8 GiB 上默认模式已实测。CPU 推理未作为交付路径验证。
* 建议放在全 ASCII 路径（例如 D:\OralSeg-1.0.0-win64），并预留约 10 GB 临时空间。
  预测时 nnU-Net 会使用 ASCII 暂存区（%TEMP% 或 ORAL_SEG_ASCII_TMPDIR），最终结果由
  nibabel 写到目标目录（目标目录可含中文）。
* 可写输出默认位于 %LOCALAPPDATA%\OralSeg\output；也可用 --output-dir / --out-dir /
  ORAL_SEG_OUTPUT_DIR 指定。只读安装目录不会被写入。

快速使用（GUI）
---------------
1. 双击 OralSeg.exe。可先「文件 → 载入合成演示数据」看界面。
2. 纯影像/DICOM 病例：文件 → 打开病例文件夹…（标签可选）；文件 → 预处理（覆盖率判定、0.30 mm 重采样与归一化…）
   会做覆盖率判定、0.30 mm 重采样、强度归一化并写出报告/文件。报告区会列出写出的
   {case_id}_0000.nii.gz（原始强度，给推理用）与 *_norm / *_cropped_norm（仅查看/对照）。
3. 文件 → 用现有模型预测新病例…，选择上一步写出的 {case_id}_0000.nii.gz（也可直接选
   原始已脱敏 NIfTI）。后台运行分割模型（逐牙模型 + 颌骨/牙槽管模型），完成后自动显示规范 36 类三视图/三维网格。
   预测结果会自动清理明显孤立的碎块，详见下方“预测结果与碎片清理”。
   注意：不要选 *_norm 或 *_cropped_norm 作为预测输入（会二次归一化）。
4. 复核/画笔修正后导出 STL、metrics.json、check_report.json 等：
   - 底部「导出 STL / 分元素文件」按钮（或文件菜单/工具栏/Ctrl+E）：后台写出整例全部
     STL 与报告，底部进度条实时显示准备/提取等值面/写出 STL/校验/报告的进度与百分比，
     完成后弹窗给出输出目录与总判定。默认输出根为 %LOCALAPPDATA%\OralSeg\output\<case_id>\，
     也可用 --output-dir 或底部「选择输出目录…」指定；导出完成前不会提前出现产物。
   - 单元素导出：在左侧元素列表的目标元素（如“牙 43”）上右键，选择「导出「牙 43」模型（STL）」，
     只写出 mesh\tooth_43.stl 等该元素的模型与该元素校验/测量结果，不连带导出其他元素。
   - 若提示“存在非水密元素”，文件已写出但需人工复核（属数据质量提示，不是导出失败）；
     自交和最小壁厚仍为未验证项。

预测结果与碎片清理
------------------
分割模型直接输出的颌骨与牙槽管区域可能含大量孤立小碎块（尤其上颌骨），本版在组合为
规范 36 类的过程中加入确定性的连通域清理（6-邻接，不改变分辨率、几何或灰度；结果可复现）：
* 牙齿 1–32：每颗牙只保留最大连通块，最大块小于 500 体素则清空该牙（沿用原规则，未改变）。
* 下颌骨（34）：只保留最大连通块，去掉游离小碎片。
* 上颌骨（33）：只保留最大连通块，且最大块必须达到 10000 体素（0.3 mm 数据约 270 mm³）；低于门槛时
  该例不输出上颌骨，避免保留零散小块。不会把断开的片子拼合。
* 左牙槽管（35）：删除小于 1000 体素的孤立小碎片，保留较大的分支（可保留多块）。
* 右牙槽管（36）：只保留最大连通块；该类别模型本身不可靠，清理后与标注的重叠反而下降，仍不可用。
* 清理只减少孤立碎片，不会把断开的片段“修补”成新结构，也不改变模型精度结论：
  上颌骨与牙槽管仍只作可视化参考、精度未承诺，右牙槽管模型输出仍不可靠，不能用于手术规划、
  诊断或设计避让。上颌骨仍有相当比例输出无参考标注、绝对精度不足。所有预测结果必须由有资质的医师复核。
* 阈值等规则记录在 prediction_report.json 的 models.composition 与 composition.non_tooth_cleaning 中。
  该规则在内部验证集上选定，未经过独立测试集验收；后处理不是重训，也没有新增训练数据。

快速使用（命令行，适合验收/批处理）
-------------------------------------
在 cmd.exe / PowerShell 中，以下 <EXE> 指本目录 OralSegCli.exe 的完整路径。

  <EXE> version --json
  <EXE> inspect --image D:\cases\ToothFairy2F_023_0000.nii.gz --json
  <EXE> preprocess --case-dir D:\cases --out-dir D:\work\preprocessed --json
  <EXE> predict --image D:\work\preprocessed\ToothFairy2F_023_0000.nii.gz --out D:\work\predicted --json
  <EXE> export --case-dir D:\work\predicted --out-dir D:\work\export --json

退出码：
  version/inspect/predict：0 成功；2 参数/环境/输入错误；1 推理或校验失败。
  preprocess：0 完成且覆盖率充分；3 完成但覆盖率判定不充分（仍会写出产物，请按报告提示复核影像完整性或重新扫描）。
  export：0 全部水密；3 已写出文件但存在非水密元素（需复核）；2 输入/导出错误。
  predict --json 把进度关闭以保证 stdout 为纯 JSON；需要进度请去掉 --json。
  可用 --device cpu 或 --low-vram 试验性排障，但交付验收使用默认 cuda。
  --nnunet-python / --nnunet-results 等高阶参数仅用于排障，默认无需设置。

版本与接口冻结（v1.0.0 / 接口 v2）
----------------------------------
* CaseModel 公共字段、规范 36 类标签语义、pipeline.run/predict_case、CaseSession 保持不变。
* 预测报告 schema = oral-unified36-prediction-v1；预处理报告 schema = oral-preprocess-report-v1。
* 交付标识 oralseg-win64-v1.0.0；精确依赖见 BUILD_INFO.json 与仓库 requirements*.lock.txt。
* 完整交付验收证据与已知边界见仓库 docs/delivery_v1.0.0.md。
* 2026-12-18 修复并重建：图形界面的整例导出按钮此前因后台任务参数传递错误而静默失败，现已修复并补充
  实时进度条；元素列表新增右键单元素 STL 导出。同日加入预测结果的孤立碎片清理，并更新界面帮助文案。
  版本号仍为 1.0.0，构建时间/文件哈希以本目录 BUILD_INFO.json 与 SHA256SUMS.txt 为准。

医疗与质量边界（必须保留）
--------------------------
本系统输出为三维模型与几何测量结果，仅供修复体设计、教学与 3D 打印参考，不构成诊断结论；
临床决策须由具备资质的医师作出。预测的 33–36 来自颌骨/牙槽管分支模型（上颌骨、牙槽管仅作
可视化参考，上颌骨绝对精度不足、右牙槽管不可靠）；逐牙精度因牙位/病例而异，不承诺临床精度；
NO_TEETH_PREDICTED 等标记只做结构性提示，无标记不等于结果正确。
非水密/自交/最小壁厚等检查限制以 metrics.json/check_report.json 与仓库文档为准。
模型权重许可与来源见 MODEL_MANIFEST.sha256、BUILD_INFO.json 与仓库 model_weights_integration.md。
