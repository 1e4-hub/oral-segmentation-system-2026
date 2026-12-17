"""公共病例对象与标签语义（接口约定 v2：36 类统一输出）。

本模块实现《GUI 接口与文件目录约定》v2（``docs/interface_and_file_layout.md``）：

* 唯一的公共病例对象 :class:`CaseModel`，字段与文档逐一对应；
* 标签采用 ToothFairy2 / Dataset112 的**规范 36 类命名空间**：1–32 是逐颗 FDI
  单牙，33 上颌骨，34 下颌骨，35/36 左右牙槽管；``LABELS`` / ``RELIABLE`` /
  ``VISUAL_ONLY`` / ``TOOTH_LABELS`` 与文档 §2 一致；
* v1 的 coarse 0–5 口径已停用：其中 1=全部牙齿合并、2=上颌骨、3=下颌骨……
  与 v2 数值重叠但语义不同，旧 seg 不能直接交给 v2 基线解释，详见文档迁移说明；
* 三视图叠加与 3D 网格共用同一套颜色，保证"同一元素同一颜色"；
* 支持逐颗牙选择/导出不等于承诺每个牙位达到临床精度，界面仍按验证证据提示边界。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# --------------------------------------------------------------------------
# 标签语义（与接口文档 v2 §2 一致）
# --------------------------------------------------------------------------

BACKGROUND = 0
#: 当前基线唯一支持的标签方案；不等同于旧版 coarse 0–5，也不接受自动猜测。
LABEL_SCHEME = "canonical36"

#: 32 个牙位标签 → FDI 两位编号（右上、左上、左下、右下各 8 颗）
FDI_CODES: tuple[str, ...] = tuple(
    f"{quadrant}{position}" for quadrant in (1, 2, 3, 4) for position in range(1, 9)
)
TOOTH_LABELS: tuple[int, ...] = tuple(range(1, 33))
TOOTH_FDI: dict[int, str] = dict(zip(TOOTH_LABELS, FDI_CODES))
LABELS: dict[int, str] = {
    BACKGROUND: "背景",
    **{label: f"牙 {code}" for label, code in TOOTH_FDI.items()},
    33: "上颌骨",
    34: "下颌骨",
    35: "左牙槽管",
    36: "右牙槽管",
}

MAXILLA = 33
MANDIBLE = 34
CANAL_LEFT = 35
CANAL_RIGHT = 36
NON_TOOTH_LABELS: tuple[int, ...] = (MAXILLA, MANDIBLE, CANAL_LEFT, CANAL_RIGHT)
FOREGROUND_LABELS: tuple[int, ...] = TOOTH_LABELS + NON_TOOTH_LABELS

#: 当前精度承诺集合（界面按"承诺"分组展示）。逐牙可独立导出，但并非每颗牙都可靠。
RELIABLE: set[int] = {MANDIBLE}
#: 仅可视化、精度未承诺的集合
VISUAL_ONLY: set[int] = {MAXILLA, CANAL_LEFT, CANAL_RIGHT}

#: 三维视图中不透明突出显示的元素（牙齿逐颗 + 下颌骨）；其余类别半透明提示
PRINTABLE_ELEMENTS: tuple[int, ...] = TOOTH_LABELS + (MANDIBLE,)

#: 元素导出名（接口文档 v2 §4 的 ``mesh/`` 布局）
ELEMENT_KEYS: dict[int, str] = {
    **{label: f"tooth_{code}" for label, code in TOOTH_FDI.items()},
    MAXILLA: "maxilla",
    MANDIBLE: "mandible",
    CANAL_LEFT: "canal_left",
    CANAL_RIGHT: "canal_right",
}
ELEMENT_LABELS: dict[str, int] = {key: value for value, key in ELEMENT_KEYS.items()}

#: 显示颜色（RGB，0–255）；三视图标签叠加与 3D 网格共用。32 牙位使用稳定区分色。
_TOOTH_COLORS: dict[int, tuple[int, int, int]] = {
    1: (255, 187, 107),
    2: (144, 107, 255),
    3: (114, 255, 107),
    4: (255, 107, 157),
    5: (107, 200, 255),
    6: (243, 255, 107),
    7: (224, 107, 255),
    8: (107, 255, 181),
    9: (255, 138, 107),
    10: (107, 120, 255),
    11: (163, 255, 107),
    12: (255, 107, 206),
    13: (107, 249, 255),
    14: (255, 218, 107),
    15: (174, 107, 255),
    16: (107, 255, 131),
    17: (255, 107, 126),
    18: (107, 169, 255),
    19: (212, 255, 107),
    20: (254, 107, 255),
    21: (107, 255, 211),
    22: (255, 168, 107),
    23: (125, 107, 255),
    24: (132, 255, 107),
    25: (255, 107, 176),
    26: (107, 219, 255),
    27: (255, 248, 107),
    28: (205, 107, 255),
    29: (107, 255, 162),
    30: (255, 119, 107),
    31: (107, 139, 255),
    32: (182, 255, 107),
}
ELEMENT_COLORS: dict[int, tuple[int, int, int]] = {
    BACKGROUND: (32, 32, 32),
    **_TOOTH_COLORS,
    MAXILLA: (150, 190, 230),
    MANDIBLE: (96, 220, 140),
    CANAL_LEFT: (196, 140, 255),
    CANAL_RIGHT: (255, 140, 180),
}

#: 界面必须常驻的免责声明（SSR-4.5）
DISCLAIMER = (
    "本系统输出为三维模型与几何测量结果，仅供修复体设计与 3D 打印参考，"
    "不构成诊断结论。临床决策须由具备资质的医师作出。"
)

#: ToothFairy2 / coarse 模型的强度参考范围（HU 量级，来自 plans.json 的 intensity properties）
HU_REFERENCE_DEFAULT = (-1000.0, 3071.0)


def looks_like_ct_intensity(
    min_value: float | None,
    max_value: float | None,
    reference: tuple[float, float] = HU_REFERENCE_DEFAULT,
    tolerance: float = 500.0,
    min_range: float = 200.0,
) -> bool:
    """粗判影像是否为 HU 量级的 CT/CBCT。

    只看"是否落在参考范围内"会把**已归一化**的数据（范围约 -3…3）也判成 CT，
    因此还要求动态范围至少 ``min_range``。
    """
    if min_value is None or max_value is None:
        return False
    low, high = reference
    if float(min_value) < low - tolerance or float(max_value) > high + tolerance:
        return False
    return (float(max_value) - float(min_value)) >= float(min_range)


def label_color(value: int) -> tuple[int, int, int]:
    """按规范 36 类标签值取显示颜色；未知值使用中性灰。"""
    value = int(value)
    return ELEMENT_COLORS.get(value, (160, 160, 160))


def label_name(value: int) -> str:
    """按规范 36 类标签值取显示名（牙齿含 FDI 编号）。"""
    value = int(value)
    return LABELS.get(value, f"未知标签 {value}")


def label_note(value: int) -> str:
    """元素树/界面用的一句话说明，把可用范围与医疗边界写在明面上。"""
    value = int(value)
    if value == MANDIBLE:
        return "当前承诺精度类别（实测以留出集报告为准）"
    if value in TOOTH_LABELS:
        return "FDI 独立牙位，可单独选择/导出；精度因牙位而异，不作临床精度承诺"
    if value in VISUAL_ONLY:
        return "仅可视化，精度未承诺"
    if value == BACKGROUND:
        return "背景，不作为可选结构"
    return "未知标签，请检查是否仍为旧版 coarse 0–5 标签或超出规范 0–36"


def is_reliable(value: int) -> bool:
    return int(value) in RELIABLE


def is_printable(value: int) -> bool:
    """是否在三维视图中不透明突出显示（逐颗牙 + 下颌骨）。

    仅控制呈现不透明度；上颌骨/牙槽管以半透明提示"精度未承诺"。此函数既
    不表示其余类别不能导出，也不代表牙齿都有临床级精度。
    """
    return int(value) in PRINTABLE_ELEMENTS


def element_key(value: int) -> str:
    """标签值 → 导出名（``tooth_11``… / ``maxilla`` 等）；未登记值回退 ``label_<n>``。"""
    value = int(value)
    return ELEMENT_KEYS.get(value, f"label_{value}")


def group_of(value: int) -> str:
    """元素分组：``reliable`` / ``teeth`` / ``visual`` / ``background`` / ``unknown``。

    牙齿每个 FDI 独立一组（``teeth``），既不是旧版的单一合并类，也不默认列为
    已承诺精度的临床结构；下颌骨仍为 ``reliable``，上颌骨/牙槽管为 ``visual``。
    """
    value = int(value)
    if value in RELIABLE:
        return "reliable"
    if value in TOOTH_LABELS:
        return "teeth"
    if value in VISUAL_ONLY:
        return "visual"
    if value == BACKGROUND:
        return "background"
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
            unknown = [v for v in self.all_label_values() if v not in LABELS]
            if unknown:
                message = (
                    f"分割中出现未知标签值 {unknown}；v2 规范标签范围 0–36"
                    "（1–32 逐牙 FDI，33–36 上颌骨/下颌骨/左右牙槽管）"
                )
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
