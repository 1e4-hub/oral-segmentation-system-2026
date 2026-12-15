"""公共病例对象与标签语义。

本模块是《GUI 接口与文件目录约定》v1 的实现（约定来源：
``小组作业3/GUI_工作区/docs/接口与文件目录约定.md``）：

* 唯一的公共病例对象 :class:`CaseModel`，字段与文档逐一对应，不额外扩展字段；
* 标签语义 ``LABELS`` / ``RELIABLE`` / ``VISUAL_ONLY`` 与文档 §2 完全一致，**不得自行改动**；
* 三视图叠加与 3D 网格共用同一套颜色，保证"同一元素同一颜色"。

fine（36 类）模型的标签映射尚未由 P3 提供，因此 6–36 一律按"细类"显示，
名称在界面中明确标注"映射待确认"，不对外承诺逐颗牙能力。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# --------------------------------------------------------------------------
# 标签语义（与接口文档 §2 一致）
# --------------------------------------------------------------------------

LABELS: dict[int, str] = {
    0: "背景",
    1: "牙齿",
    2: "上颌骨",
    3: "下颌骨",
    4: "左牙槽管",
    5: "右牙槽管",
}

#: 当前精度承诺集合（界面按"承诺"分组展示）
RELIABLE: set[int] = {3}
#: 仅可视化、精度未承诺的集合
VISUAL_ONLY: set[int] = {2, 4, 5}

BACKGROUND = 0
TEETH = 1
MAXILLA = 2
MANDIBLE = 3
CANAL_LEFT = 4
CANAL_RIGHT = 5

#: 本次原型承诺"可选取 / 可导出"的元素（牙齿当前为合并类，尚不能逐颗选取）
PRINTABLE_ELEMENTS: tuple[int, ...] = (TEETH, MANDIBLE)

#: 元素导出名（接口文档 §4 的 ``mesh/`` 布局）
ELEMENT_KEYS: dict[int, str] = {
    TEETH: "teeth",
    MAXILLA: "maxilla",
    MANDIBLE: "mandible",
    CANAL_LEFT: "canal_left",
    CANAL_RIGHT: "canal_right",
}
ELEMENT_LABELS: dict[str, int] = {key: value for value, key in ELEMENT_KEYS.items()}

#: 显示颜色（RGB，0–255）；三视图标签叠加与 3D 网格共用
ELEMENT_COLORS: dict[int, tuple[int, int, int]] = {
    BACKGROUND: (32, 32, 32),
    TEETH: (255, 196, 64),
    MAXILLA: (96, 176, 255),
    MANDIBLE: (96, 220, 140),
    CANAL_LEFT: (196, 140, 255),
    CANAL_RIGHT: (255, 140, 180),
}

#: fine（36 类）标签的值域；映射未确认前只做展示，不承诺精度
FINE_LABEL_MIN = 6
FINE_LABEL_MAX = 36
_FINE_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 120, 120),
    (255, 170, 90),
    (250, 220, 90),
    (170, 230, 110),
    (110, 220, 200),
    (120, 180, 255),
    (170, 150, 255),
    (230, 140, 230),
)

#: 界面必须常驻的免责声明（SSR-4.5）
DISCLAIMER = (
    "本系统输出为三维模型与几何测量结果，仅供修复体设计与 3D 打印参考，"
    "不构成诊断结论。临床决策须由具备资质的医师作出。"
)


def label_color(value: int) -> tuple[int, int, int]:
    """按标签值取显示颜色（fine 标签用调色板轮转）。"""
    value = int(value)
    if value in ELEMENT_COLORS:
        return ELEMENT_COLORS[value]
    if FINE_LABEL_MIN <= value <= FINE_LABEL_MAX:
        return _FINE_PALETTE[(value - FINE_LABEL_MIN) % len(_FINE_PALETTE)]
    return (160, 160, 160)


def label_name(value: int) -> str:
    """按标签值取显示名。fine 标签在映射确认前不臆造牙位号。"""
    value = int(value)
    if value in LABELS:
        return LABELS[value]
    if FINE_LABEL_MIN <= value <= FINE_LABEL_MAX:
        return f"细类 {value}（牙位映射待确认）"
    return f"未知标签 {value}"


def label_note(value: int) -> str:
    """元素树/界面用的一句话说明，把医疗边界写在明面上。"""
    value = int(value)
    if value == MANDIBLE:
        return "当前可承诺类别（目标 Dice ≥0.975，实测以留出集报告为准）"
    if value == TEETH:
        return "合并类：能圈出全部牙，不能逐颗选取"
    if value in VISUAL_ONLY:
        return "仅可视化，精度未承诺"
    if FINE_LABEL_MIN <= value <= FINE_LABEL_MAX:
        return "fine 模型未接入，标签映射待 P3 提供"
    if value == BACKGROUND:
        return "背景，不作为可选结构"
    return "未知标签，请检查标签方案"


def is_reliable(value: int) -> bool:
    return int(value) in RELIABLE


def is_printable(value: int) -> bool:
    """是否属于"承诺可导出"的元素（牙齿合并类 + 下颌骨）。

    三维视图用它决定不透明度：**只有真正"仅可视化"的类别才半透明**，
    不能把合并类牙齿也画成"精度未承诺"的样子。
    """
    return int(value) in PRINTABLE_ELEMENTS


def element_key(value: int) -> str:
    """标签值 → 导出名；未登记的值回退为 ``label_<n>``。"""
    value = int(value)
    return ELEMENT_KEYS.get(value, f"label_{value}")


def group_of(value: int) -> str:
    """元素分组：``reliable`` / ``teeth`` / ``visual`` / ``fine`` / ``background`` / ``unknown``。

    牙齿（1）是**合并类**：有实测 Dice 但只能整体选取，因此单独一组，
    既不混进"仅可视化"，也不冒充"可逐颗承诺"。
    """
    value = int(value)
    if value in RELIABLE:
        return "reliable"
    if value == TEETH:
        return "teeth"
    if value in VISUAL_ONLY:
        return "visual"
    if value == BACKGROUND:
        return "background"
    if FINE_LABEL_MIN <= value <= FINE_LABEL_MAX:
        return "fine"
    return "unknown"


# --------------------------------------------------------------------------
# 公共病例对象
# --------------------------------------------------------------------------


@dataclass
class CaseModel:
    """全链路唯一的公共病例对象（字段顺序与接口文档 §1 一致）。"""

    case_id: str
    image: np.ndarray
    spacing: tuple
    origin: tuple
    direction: tuple
    seg: np.ndarray
    meta: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    selection: dict = field(default_factory=dict)
    paths: dict = field(default_factory=dict)

    # -- 规范化 ---------------------------------------------------------
    def __post_init__(self) -> None:
        self.case_id = str(self.case_id)
        self.spacing = tuple(float(v) for v in self.spacing)
        if self.origin is not None:
            self.origin = tuple(float(v) for v in self.origin)
        if self.direction is not None:
            self.direction = tuple(float(v) for v in self.direction)
        if self.seg is not None and not isinstance(self.seg, np.ndarray):
            self.seg = np.asarray(self.seg)
        if not isinstance(self.image, np.ndarray):
            self.image = np.asarray(self.image)
        if not self.selection:
            self.selection = {element_key(v): True for v in self.element_values()}

    # -- 基本属性 -------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int, int]:
        """影像形状 ``(Z, Y, X)``。"""
        return tuple(int(v) for v in self.image.shape)  # type: ignore[return-value]

    @property
    def n_voxels(self) -> int:
        return int(np.prod(self.shape)) if self.image.ndim == 3 else 0

    @property
    def spacing_mm(self) -> tuple[float, float, float]:
        return self.spacing  # type: ignore[return-value]

    @property
    def has_seg(self) -> bool:
        return self.seg is not None and self.seg.size > 0

    def element_values(self) -> list[int]:
        """分割中实际出现的元素标签（不含背景），升序。"""
        if not self.has_seg:
            return []
        values = np.unique(self.seg)
        return [int(v) for v in values if int(v) != BACKGROUND]

    def all_label_values(self) -> list[int]:
        if not self.has_seg:
            return []
        return [int(v) for v in np.unique(self.seg)]

    # -- selection（元素显隐/选中）--------------------------------------
    def set_selection(self, key: str, visible: bool) -> None:
        self.selection[str(key)] = bool(visible)

    def selection_of(self, key: str) -> bool:
        return bool(self.selection.get(str(key), True))

    def visible_labels(self) -> list[int]:
        """当前可见（selection 为真）的标签值。"""
        return [v for v in self.element_values() if self.selection_of(element_key(v))]

    def hidden_labels(self) -> list[int]:
        return [v for v in self.element_values() if not self.selection_of(element_key(v))]

    def set_label_visible(self, value: int, visible: bool) -> None:
        self.set_selection(element_key(value), visible)

    def is_label_visible(self, value: int) -> bool:
        return self.selection_of(element_key(value))

    # -- 校验 -----------------------------------------------------------
    def validate(self, strict_labels: bool = False) -> list[str]:
        """结构性错误抛 :class:`ValueError`；可疑情况以警告列表返回。

        检查项来自接口文档 §1：影像与标签 shape 相同、spacing 合法、
        分割值在已知标签范围内；输入不合格时明确报错，不用空数组伪装成功。
        """
        warnings: list[str] = []

        if self.image.ndim != 3:
            raise ValueError(f"影像必须是三维数组 (Z, Y, X)，当前 ndim={self.image.ndim}")
        if self.image.size == 0:
            raise ValueError("影像为空")
        if not self.case_id:
            raise ValueError("case_id 不能为空")
        if not self.case_id.isascii():
            raise ValueError(
                f"case_id 必须为 ASCII 代号（不得含身份信息），当前为 {self.case_id!r}"
            )
        if len(self.spacing) != 3 or any(s <= 0 for s in self.spacing):
            raise ValueError(f"spacing 非法（必须为三个正数）：{self.spacing}")
        if self.origin is not None and len(self.origin) != 3:
            raise ValueError(f"origin 必须为三个数：{self.origin}")
        if self.direction is not None and len(self.direction) != 9:
            raise ValueError(f"direction 必须为 9 个数：{self.direction}")

        if self.has_seg:
            if self.seg.shape != self.image.shape:
                raise ValueError(
                    f"影像与标签 shape 不一致：image{self.image.shape} vs seg{self.seg.shape}"
                )
            if self.seg.dtype != np.uint8:
                warnings.append(f"标签 dtype 为 {self.seg.dtype}，建议 uint8")
            unknown = [
                v
                for v in self.all_label_values()
                if v not in LABELS and not (FINE_LABEL_MIN <= v <= FINE_LABEL_MAX)
            ]
            if unknown:
                message = f"分割中出现未知标签值 {unknown}；已知范围 0–5 与 fine 6–36"
                if strict_labels:
                    raise ValueError(message)
                warnings.append(message)
        else:
            warnings.append("该病例没有分割标签，只能显示影像、无法进行元素/网格操作")

        if not is_identity_direction(self.direction):
            warnings.append(
                "direction 不是单位阵：三视图与网格按轴对齐渲染，"
                "物理方向仅原样保留在 meta/paths 中（原型已知限制）"
            )
        return warnings

    # -- 展示 -----------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        elements = [
            {
                "label": v,
                "name": label_name(v),
                "key": element_key(v),
                "group": group_of(v),
                "voxels": int(np.count_nonzero(self.seg == v)) if self.has_seg else 0,
            }
            for v in self.element_values()
        ]
        return {
            "case_id": self.case_id,
            "shape": list(self.shape),
            "spacing_mm": list(self.spacing),
            "voxels": self.n_voxels,
            "has_seg": self.has_seg,
            "elements": elements,
        }


def is_identity_direction(direction: Any, tol: float = 1e-4) -> bool:
    """判断 direction 是否为单位阵（缺省视为单位阵）。"""
    if direction is None:
        return True
    array = np.asarray(direction, dtype=float).ravel()
    if array.size != 9:
        return False
    return bool(np.allclose(array, np.eye(3).ravel(), atol=tol))


def voxel_volume_mm3(spacing: tuple) -> float:
    """单体素体积（mm³）。"""
    return float(np.prod(np.asarray(spacing, dtype=float)))
