"""口腔影像识别分割系统 —— 桌面 GUI 原型（P7 结果呈现 / P8 交互与流程）。

原型内的模块与 CDR 文档《原型范围与系统微调》一致：

========  ==============================  =====================================
模块      内容                            本包实现
========  ==============================  =====================================
P1       影像导入适配（FU1.2 + FU1.3）    :mod:`oral_segmentation.loader`
P2       预处理流水线（FU2.1 + FU2.2）    **尚未接入**（属郑东旭，本轮不做）
P3       推理服务封装（FU2.3）            :mod:`oral_segmentation.inference`（现有 coarse+fine 流程封装）
P4       元素提取与落盘（FU2.4）          :mod:`oral_segmentation.extract`
P5       诊断参考计算（客观测量）         :mod:`oral_segmentation.metrics`
P6       导出与可打印性校验（FU3.1/3.2）  :mod:`oral_segmentation.exporter`
P7       结果呈现（三视图 + 3D + 显隐）   :mod:`oral_segmentation.ui.slice_view` / ``view3d``
P8       交互与流程（元素树 + 修正 + 导出）:mod:`oral_segmentation.ui.element_tree` / ``undo``
========  ==============================  =====================================

界面必须常驻 :data:`oral_segmentation.case_model.DISCLAIMER` 的免责声明；
接口基线 v2 按规范 36 类统一输出：32 个 FDI 牙位逐颗独立，可分别选择与导出，
但精度因牙位而异、不等于逐牙临床承诺；上颌骨与牙槽管标注"精度未承诺"。
"""

from __future__ import annotations

__version__ = "0.3.0"

from .case_model import (  # noqa: F401
    BACKGROUND,
    CANAL_LEFT,
    CANAL_RIGHT,
    DISCLAIMER,
    FDI_CODES,
    FOREGROUND_LABELS,
    LABEL_SCHEME,
    LABELS,
    MANDIBLE,
    MAXILLA,
    NON_TOOTH_LABELS,
    RELIABLE,
    TOOTH_FDI,
    TOOTH_LABELS,
    VISUAL_ONLY,
    CaseModel,
    element_key,
    is_reliable,
    label_color,
    label_name,
    label_note,
)

__all__ = [
    "BACKGROUND",
    "CANAL_LEFT",
    "CANAL_RIGHT",
    "DISCLAIMER",
    "FDI_CODES",
    "FOREGROUND_LABELS",
    "LABEL_SCHEME",
    "LABELS",
    "MANDIBLE",
    "MAXILLA",
    "NON_TOOTH_LABELS",
    "RELIABLE",
    "TOOTH_FDI",
    "TOOTH_LABELS",
    "VISUAL_ONLY",
    "CaseModel",
    "element_key",
    "is_reliable",
    "label_color",
    "label_name",
    "label_note",
    "__version__",
]
