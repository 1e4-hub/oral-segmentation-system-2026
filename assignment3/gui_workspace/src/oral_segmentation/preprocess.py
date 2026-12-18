"""P2 预处理流水线（FU2.1 + FU2.2）：覆盖率判定 → 重采样 0.30 mm → 强度归一化。

与训练一致的做法，逐条对齐 **nnU-Net v2.8.1** 的 `DefaultPreprocessor.run_case_npy`
（源码已核对：`nnunetv2/preprocessing/preprocessors/default_preprocessor.py`、
`nnunetv2/preprocessing/normalization/default_normalization_schemes.py`、
`nnunetv2/preprocessing/cropping/cropping.py`、
`nnunetv2/preprocessing/resampling/default_resampling.py`），
训练配方取自 coarse 权重包内的 ``plans.json``：

=================  =====================================================
项                 取值（Dataset113_ToothFairy2_coarse / 3d_fullres）
=================  =====================================================
目标间距            [0.30, 0.30, 0.30] mm
归一化方案          ZScoreNormalization，use_mask_for_norm=[False]
数据插值阶数        order=3（标签 is_seg=True, order=1 → 多热 0.5 阈值）
新形状规则          new_shape = round(旧间距 / 新间距 * 旧形状)
裁剪                先裁剪到非零区域（image != 0 做 binary_fill_holes）
执行顺序            裁剪 → 归一化 → 重采样（与 nnU-Net 完全一致）
=================  =====================================================

**重要（避免双重归一化）**：nnU-Net 的推理入口 ``nnUNetPredictor.predict_single_npy_array``
内部会自己走 ``PreprocessAdapterFromNpy``（裁剪 + 归一化 + 重采样）。因此交给它使用的文件
必须是**原始强度**（本模块的 ``{case_id}_0000.nii.gz``）；归一化后的 ``*_norm.nii.gz``
只用于自研推理路径或"让医师看到模型看到的输入"。

覆盖率判定（FU2.1）在本模块里给出了可复现的定义与阈值（配置文件可改）：
``覆盖率 = 未接触扫描野边界的解剖体素数 / 解剖体素总数``，目标 ≥95%（SSR-1.3）；
不充分时给出原因码与缺失区域提示，对应 IF-2「重扫指令」的语义。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from . import nifti
from .case_model import CaseModel, element_key, label_name, looks_like_ct_intensity
from .version import APP_VERSION, INTERFACE_VERSION, PREPROCESS_SCHEMA

#: nnU-Net 各向异性阈值（plans / nnU-Net v2.8.1 默认）
ANISO_THRESHOLD = 3.0

#: 归一化 eps（nnU-Net v2.8.1：float32 用 1e-8）
NORM_EPS = 1e-8

#: 完整的"整例预处理"步骤顺序（与 nnU-Net DefaultPreprocessor 一致）
PIPELINE_ORDER = ("crop_to_nonzero", "normalize", "resample_to_target_spacing")

#: 六个扫描野边界面 → 缺失区域提示（启发式，供 IF-2 提示医师补扫）
FACE_HINTS = {
    "z_min": "扫描野下界：下颌骨下缘/舌侧可能被截断",
    "z_max": "扫描野上界：上颌窦/上牙列可能被截断",
    "y_min": "扫描野前界：前牙区可能超出扫描范围",
    "y_max": "扫描野后界：磨牙区/下颌支可能超出扫描范围",
    "x_min": "扫描野左侧界：左侧后牙区可能超出扫描范围",
    "x_max": "扫描野右侧界：右侧后牙区可能超出扫描范围",
}


# --------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------


@dataclass
class PreprocessConfig:
    """预处理配方 + 覆盖率阈值（可直接写进 JSON 配置文件）。"""

    # -- 配方（来自 plans.json，默认值即本仓库 coarse 模型的实测配方）----
    target_spacing: tuple[float, float, float] = (0.3, 0.3, 0.3)
    normalization: str = "ZScoreNormalization"
    use_mask_for_norm: bool = False
    data_order: int = 3
    seg_order: int = 1
    order_z: int = 0
    force_separate_z: bool | None = None
    transpose_forward: tuple[int, int, int] = (0, 1, 2)
    crop_to_nonzero: bool = True
    normalize_scope: str = "cropped"  # cropped（训练口径）| full（整幅统计）
    hu_reference: tuple[float, float] = (-1000.0, 3071.0)  # plans 的 min/max（HU 量级）

    # -- 覆盖率阈值（FU2.1，配置文件化）----------------------------------
    coverage_min: float = 0.95
    face_contact_max: float = 0.05
    boundary_pad: int = 1
    hu_anatomy_min: float = 300.0
    min_anatomy_fraction: float = 0.005
    max_anatomy_fraction: float = 0.60
    max_attempts: int = 3  # IF-2：原型内最多提示 3 次

    # ------------------------------------------------------------------
    @classmethod
    def from_plans(cls, plans_path: str, configuration: str = "3d_fullres", **overrides) -> "PreprocessConfig":
        """从 nnU-Net 的 ``plans.json`` 读出配方（间距/归一化/插值/转置）。"""
        with open(plans_path, encoding="utf-8") as handle:
            plans = json.load(handle)
        configurations = plans.get("configurations", {})
        if configuration not in configurations:
            raise KeyError(
                f"plans.json 里没有配置 {configuration!r}；可用：{sorted(configurations)}"
            )
        entry = configurations[configuration]
        intensity = plans.get("foreground_intensity_properties_per_channel", {}).get("0", {})

        data_kwargs = entry.get("resampling_fn_data_kwargs", {}) or {}
        seg_kwargs = entry.get("resampling_fn_seg_kwargs", {}) or {}
        schemes = entry.get("normalization_schemes") or []
        payload = dict(
            target_spacing=tuple(float(v) for v in entry.get("spacing", (0.3, 0.3, 0.3))),
            normalization=str(schemes[0]) if schemes else "ZScoreNormalization",
            use_mask_for_norm=bool((entry.get("use_mask_for_norm") or [False])[0]),
            data_order=int(data_kwargs.get("order", 3)),
            seg_order=int(seg_kwargs.get("order", 1)),
            order_z=int(data_kwargs.get("order_z", 0)),
            force_separate_z=data_kwargs.get("force_separate_z", None),
            transpose_forward=tuple(int(v) for v in plans.get("transpose_forward", (0, 1, 2))),
        )
        if intensity.get("min") is not None and intensity.get("max") is not None:
            payload["hu_reference"] = (float(intensity["min"]), float(intensity["max"]))
        payload.update(overrides)
        return cls(**payload)

    # ------------------------------------------------------------------
    @classmethod
    def from_json(cls, path: str) -> "PreprocessConfig":
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        # 以 "_" 开头的键当作注释（_comment / _source 等），便于配置文件里写来说明
        payload = {key: value for key, value in payload.items() if not key.startswith("_")}
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ValueError(f"配置文件含未知字段：{unknown}（可用字段：{sorted(known)}）")
        for key in ("target_spacing", "transpose_forward", "hu_reference"):
            if key in payload:
                payload[key] = tuple(payload[key])
        return cls(**payload)

    def to_json(self, path: str | None = None) -> str:
        payload = asdict(self)
        payload["_comment"] = "P2 预处理配方与覆盖率阈值；配方默认值来自 coarse 权重包的 plans.json"
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        return text

    # ------------------------------------------------------------------
    def fingerprint(self) -> str:
        """配方指纹：同样配方 → 同样指纹，用于"结果可复现"的追溯。"""
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_plans(path: str) -> dict:
    """读取 nnU-Net plans.json（供报告与自检使用）。"""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def default_config(plans_path: str | None = None, config_path: str | None = None) -> PreprocessConfig:
    """优先级：显式 config 文件 > plans.json > 内置默认。

    GUI 选择 plans.json 时只传 ``plans_path``（见 ``MainWindow._preprocess_config``），
    避免随仓库的默认 config 覆盖用户选择的模型配方。
    """
    if config_path:
        return PreprocessConfig.from_json(config_path)
    if plans_path and os.path.isfile(plans_path):
        return PreprocessConfig.from_plans(plans_path)
    return PreprocessConfig()


# --------------------------------------------------------------------------
# 基础算子（与 nnU-Net 同名同义）
# --------------------------------------------------------------------------


def looks_already_normalized(data: np.ndarray) -> bool:
    """粗判"是否已经 z-score 归一化过"（防止重复归一化）。"""
    array = np.asarray(data)
    if array.size == 0:
        return False
    sample = array[::2, ::2, ::2] if array.size > 1_000_000 else array
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        return False
    return bool(abs(float(finite.mean())) < 1e-3 and abs(float(finite.std()) - 1.0) < 0.05)


def nonzero_mask(data: np.ndarray, fill_holes: bool = True) -> np.ndarray:
    """与 nnU-Net ``create_nonzero_mask`` 一致：``data != 0`` 再填洞。"""
    mask = np.asarray(data) != 0
    if fill_holes and mask.any():
        from scipy.ndimage import binary_fill_holes

        mask = binary_fill_holes(mask)
    return mask


def crop_bbox(mask: np.ndarray) -> tuple[int, int, int, int, int, int]:
    """非零掩膜的包围盒 ``(z0, z1, y0, y1, x0, x1)``（上界不含）。"""
    index = np.argwhere(mask)
    if index.size == 0:
        raise ValueError("非零掩膜为空：整幅影像都是 0，无法裁剪")
    lower = index.min(axis=0)
    upper = index.max(axis=0) + 1
    return (
        int(lower[0]), int(upper[0]),
        int(lower[1]), int(upper[1]),
        int(lower[2]), int(upper[2]),
    )


def compute_new_shape(
    old_shape: tuple, old_spacing: tuple, new_spacing: tuple
) -> tuple[int, int, int]:
    """nnU-Net ``compute_new_shape``：``round(旧间距/新间距 × 旧形状)``（逐轴）。"""
    if len(old_shape) != 3 or len(old_spacing) != 3 or len(new_spacing) != 3:
        raise ValueError("只支持三维：shape/spacing 都必须是三个数")
    shape = [
        int(round(float(o) / float(n) * float(s)))
        for o, n, s in zip(old_spacing, new_spacing, old_shape)
    ]
    return tuple(max(1, v) for v in shape)  # type: ignore[return-value]


def anisotropy_ratio(spacing: tuple) -> float:
    spacing = np.asarray(spacing, dtype=float)
    return float(spacing.max() / spacing.min()) if spacing.min() > 0 else float("inf")


def resample_array(
    data: np.ndarray,
    new_shape: tuple,
    order: int = 3,
    is_seg: bool = False,
    order_z: int = 0,
    force_separate_z: bool | None = None,
    current_spacing: tuple | None = None,
    new_spacing: tuple | None = None,
) -> tuple[np.ndarray, dict]:
    """把体数据重采样到 ``new_shape``（与 nnU-Net 用同一实现与同一参数）。

    返回 ``(结果, 说明)``；说明里记录是否走了各向异性分支，便于追溯。
    """
    data = np.asarray(data)
    new_shape = tuple(int(v) for v in new_shape)
    notes: dict[str, Any] = {"new_shape": list(new_shape), "is_seg": bool(is_seg)}
    if new_shape == tuple(data.shape):
        notes["skipped"] = "形状未变化（间距已是目标间距）"
        return data.copy(), notes

    from skimage.transform import resize  # 与 nnU-Net 相同的底层实现

    if is_seg:
        # 与 batchgenerators.resize_segmentation(order=1) 一致：逐标签线性插值 + 0.5 阈值
        out = np.zeros(new_shape, dtype=data.dtype)
        for label in np.unique(data):
            mask = (data == label).astype(np.float32)
            resized = resize(
                mask, new_shape, order=1, mode="edge", clip=True,
                anti_aliasing=False, preserve_range=True,
            )
            out[resized >= 0.5] = label
        notes["method"] = "per-label linear(0.5)（nnU-Net resize_segmentation）"
        return out, notes

    separate_z = force_separate_z
    if separate_z is None and current_spacing is not None:
        separate_z = anisotropy_ratio(current_spacing) > ANISO_THRESHOLD
    notes["separate_z"] = bool(separate_z)
    if separate_z:
        # nnU-Net 在 |max/min| > 3 时走"平面内 resize + z 轴 1D 插值"；本原型未逐体素复刻
        notes["warning"] = (
            "输入为各向异性数据（|max/min| > 3）：nnU-Net 会走分轴插值，"
            "本原型按统一 order 插值，结果可能有亚体素差异，已如实标注"
        )
    result = resize(
        data.astype(np.float32), new_shape, order=order, mode="edge",
        anti_aliasing=False, preserve_range=True,
    )
    notes["method"] = f"skimage.transform.resize(order={order}, mode='edge')"
    return np.asarray(result, dtype=np.float32), notes


def normalize_array(
    data: np.ndarray,
    config: PreprocessConfig,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """强度归一化（nnU-Net ``ZScoreNormalization`` 的等价实现）。

    ``use_mask_for_norm=False``（本仓库 plans 的取值）时用整幅（或裁剪后）影像的
    mean/std；``mask`` 给定时只统计掩膜内体素（训练口径用的是"裁剪到非零区域"后的体积）。
    """
    array = np.asarray(data, dtype=np.float32).copy()
    scheme = str(config.normalization)
    stats: dict[str, Any] = {"scheme": scheme, "eps": NORM_EPS}

    if scheme in ("NoNormalization", "None"):
        stats.update(mean=None, std=None, note="按配方不做归一化")
        return array, stats

    if scheme == "CTNormalization":
        low, high = config.hu_reference
        array = np.clip(array, low, high)
        mean = float(array.mean())
        std = float(array.std())
        stats.update(
            mean=mean,
            std=std,
            clip=(low, high),
            note=(
                "CTNormalization（原型内简化版：按 hu_reference 裁剪后 z-score）；"
                "nnU-Net 原版用 intensity properties 的 0.5/99.5 分位与计划内的 mean/std——"
                "本仓库 coarse 模型实际使用的是 ZScoreNormalization，本分支仅供参考"
            ),
        )
        array -= mean
        array /= max(std, NORM_EPS)
        return array, stats

    if scheme != "ZScoreNormalization":
        raise ValueError(f"暂不支持归一化方案：{scheme}（支持 ZScoreNormalization / CTNormalization / NoNormalization）")

    if config.use_mask_for_norm and mask is not None:
        region = array[mask]
        mean = float(region.mean()) if region.size else 0.0
        std = float(region.std()) if region.size else 1.0
        stats.update(mean=mean, std=std, scope="mask", note="仅对掩膜内体素做 z-score")
        array[mask] = (array[mask] - mean) / max(std, NORM_EPS)
        return array, stats

    if mask is not None and config.normalize_scope == "cropped":
        region = array[mask]
        mean = float(region.mean()) if region.size else 0.0
        std = float(region.std()) if region.size else 1.0
        stats.update(mean=mean, std=std, scope="cropped",
                     note="统计量取自裁剪后（非零）区域，与 nnU-Net 训练口径一致")
    else:
        mean = float(array.mean())
        std = float(array.std())
        stats.update(
            mean=mean,
            std=std,
            scope="array",
            note="统计量取自传入体积的全部体素（nnU-Net 在 use_mask_for_norm=False 时即为该口径）",
        )
    array -= mean
    array /= max(std, NORM_EPS)
    return array, stats


# --------------------------------------------------------------------------
# 覆盖率判定（FU2.1）
# --------------------------------------------------------------------------


def anatomy_mask(image: np.ndarray, config: PreprocessConfig) -> tuple[np.ndarray, str]:
    """解剖结构掩膜：优先按 HU 阈值，非 HU 数据退化为分位数阈值。"""
    array = np.asarray(image, dtype=np.float32)
    low, high = config.hu_reference
    spread = float(array.max()) - float(array.min()) if array.size else 0.0
    if spread < 1e-6:
        # 完全均匀的影像（空扫描/占位数据）：不可能有解剖结构，直接返回空掩膜
        return np.zeros(array.shape, dtype=bool), "uniform"
    looks_hu = looks_like_ct_intensity(
        float(array.min()), float(array.max()), reference=(low, high)
    )
    if looks_hu:
        return array >= float(config.hu_anatomy_min), "hu"
    sample = array[::2, ::2, ::2] if array.size > 1_000_000 else array
    threshold = float(np.percentile(sample, 95))
    # 分位分支用严格大于：uniform 或"绝大多数体素同值"的数据不会把整幅当成解剖
    return array > threshold, "percentile_p95"


def assess_coverage(case: CaseModel, config: PreprocessConfig | None = None) -> dict:
    """数据充分性判定：充分 / 不充分 + 原因码 + 缺失区域提示（IF-2 语义）。"""
    config = config or PreprocessConfig()
    image = np.asarray(case.image, dtype=np.float32)
    mask, rule = anatomy_mask(image, config)
    total = int(mask.size)
    anatomy_voxels = int(np.count_nonzero(mask))

    stats: dict[str, Any] = {
        "anatomy_rule": rule,
        "anatomy_threshold": (
            float(config.hu_anatomy_min)
            if rule == "hu"
            else (
                None
                if rule == "uniform"
                else float(np.percentile(image[::2, ::2, ::2] if image.size > 1_000_000 else image, 95))
            )
        ),
        "anatomy_voxels": anatomy_voxels,
        "anatomy_fraction": anatomy_voxels / total if total else 0.0,
        "spacing_mm": [float(v) for v in case.spacing],
        "shape_zyx": list(case.shape),
        "anisotropy_ratio": round(anisotropy_ratio(case.spacing), 3),
    }

    reasons: list[dict[str, Any]] = []
    missing: list[str] = []

    if anatomy_voxels == 0:
        reasons.append({"code": "SCAN_EMPTY", "detail": "未检出解剖结构体素"})
        missing.append("整幅影像：可能是空扫描或强度范围异常")
        verdict = "不充分"
        stats.update(coverage=0.0, face_contact={}, boundary_anatomy_voxels=0)
        return _coverage_report(verdict, reasons, missing, stats, config)

    pad = max(1, int(config.boundary_pad))
    faces = {
        "z_min": mask[:pad, :, :], "z_max": mask[-pad:, :, :],
        "y_min": mask[:, :pad, :], "y_max": mask[:, -pad:, :],
        "x_min": mask[:, :, :pad], "x_max": mask[:, :, -pad:],
    }
    face_contact = {name: float(block.mean()) if block.size else 0.0 for name, block in faces.items()}

    boundary = np.zeros_like(mask)
    boundary[:pad, :, :] = True
    boundary[-pad:, :, :] = True
    boundary[:, :pad, :] = True
    boundary[:, -pad:, :] = True
    boundary[:, :, :pad] = True
    boundary[:, :, -pad:] = True
    boundary_anatomy = int(np.count_nonzero(mask & boundary))
    coverage = 1.0 - boundary_anatomy / anatomy_voxels
    stats.update(
        coverage=coverage,
        boundary_anatomy_voxels=boundary_anatomy,
        face_contact=face_contact,
        boundary_pad=pad,
    )

    for name, contact in face_contact.items():
        if contact > float(config.face_contact_max):
            reasons.append(
                {
                    "code": f"TRUNCATION_{name.upper()}",
                    "face": name,
                    "contact_fraction": round(contact, 4),
                    "detail": f"{name} 面有 {contact * 100:.1f}% 的解剖体素贴边",
                }
            )
            missing.append(FACE_HINTS[name])

    if coverage < float(config.coverage_min):
        reasons.append(
            {
                "code": "COVERAGE_LOW",
                "coverage": round(coverage, 4),
                "threshold": float(config.coverage_min),
                "detail": f"覆盖率 {coverage * 100:.2f}% 低于阈值 {config.coverage_min * 100:.0f}%",
            }
        )
    if stats["anatomy_fraction"] < float(config.min_anatomy_fraction):
        reasons.append(
            {
                "code": "ANATOMY_TOO_LITTLE",
                "detail": f"解剖体素占比仅 {stats['anatomy_fraction'] * 100:.2f}%",
            }
        )
    if stats["anatomy_fraction"] > float(config.max_anatomy_fraction):
        reasons.append(
            {
                "code": "ANATOMY_TOO_MUCH",
                "detail": (
                    f"解剖体素占比达 {stats['anatomy_fraction'] * 100:.1f}%，"
                    "阈值可能不适用于该数据（或已做过归一化）"
                ),
            }
        )

    verdict = "充分" if not reasons else "不充分"
    return _coverage_report(verdict, reasons, missing, stats, config)


def _coverage_report(verdict, reasons, missing, stats, config) -> dict:
    return {
        "verdict": verdict,
        "reasons": reasons,
        "missing_regions": missing,
        "stats": stats,
        "thresholds": {
            "coverage_min": config.coverage_min,
            "face_contact_max": config.face_contact_max,
            "boundary_pad": config.boundary_pad,
            "hu_anatomy_min": config.hu_anatomy_min,
            "min_anatomy_fraction": config.min_anatomy_fraction,
            "max_anatomy_fraction": config.max_anatomy_fraction,
        },
        "definition": (
            "覆盖率 = 未接触扫描野边界的解剖体素数 / 解剖体素总数；"
            "解剖掩膜按 HU ≥ hu_anatomy_min（非 HU 数据退化为 95% 分位）"
        ),
        "retry_policy": f"IF-2：不充分时提示重扫，原型内最多提示 {config.max_attempts} 次后转人工判定",
    }


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------


def _center_aligned_affine(
    case: CaseModel,
    new_shape: tuple,
    new_spacing: tuple,
    lower_zyx: tuple = (0, 0, 0),
    source_shape_zyx: tuple | None = None,
) -> np.ndarray:
    """按"体积中心对齐"给出重采样后的仿射矩阵。

    nnU-Net 的重采样在**索引空间**做（不看 origin），本原型为了让病历几何不丢，
    约定新网格与原网格（或裁剪子体积）的物理中心重合：
    ``new_origin = old_center - new_linear @ new_shape_xyz / 2``。
    新线性部分 = 归一化后的旧旋转 × 新的体素间距，不能沿用旧线性部分（它含旧间距）。
    ``lower_zyx`` / ``source_shape_zyx`` 指定旧体素索引中的子体积（用于裁剪产物）。
    与切片级重建相比误差 ≤ 半个体素，已在报告中标注。
    """
    new_shape = tuple(int(v) for v in new_shape)
    new_spacing = tuple(float(v) for v in new_spacing)
    if len(new_shape) != 3 or len(new_spacing) != 3 or any(v <= 0 for v in new_spacing):
        raise ValueError(f"新网格参数非法：shape={new_shape} spacing={new_spacing}")
    lower = tuple(int(v) for v in lower_zyx)
    source_shape = tuple(int(v) for v in (source_shape_zyx or case.shape))
    if len(lower) != 3 or len(source_shape) != 3:
        raise ValueError("lower_zyx/source_shape_zyx 必须是三个数 (Z, Y, X)")
    if any(v < 0 for v in lower) or any(v <= 0 for v in source_shape):
        raise ValueError(f"子体积参数非法：lower={lower} shape={source_shape}")

    old_affine = np.asarray(nifti.case_affine(case), dtype=float).reshape(4, 4)
    old_linear = old_affine[:3, :3]
    scales = np.linalg.norm(old_linear, axis=0)
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError(f"原仿射矩阵线性部分非法：{old_linear.tolist()}")
    rotation = old_linear / scales[None, :]

    lower_xyz = np.asarray(lower[::-1], dtype=float)
    source_shape_xyz = np.asarray(source_shape[::-1], dtype=float)
    old_center = old_affine[:3, 3] + old_linear @ (lower_xyz + source_shape_xyz / 2.0)

    spacing_xyz = np.asarray(new_spacing[::-1], dtype=float)
    shape_xyz = np.asarray(new_shape[::-1], dtype=float)
    new_linear = rotation * spacing_xyz[None, :]
    affine = np.eye(4, dtype=float)
    affine[:3, :3] = new_linear
    affine[:3, 3] = old_center - new_linear @ (shape_xyz / 2.0)
    return affine


def preprocess_case(
    case: CaseModel,
    config: PreprocessConfig | None = None,
    case_id: str | None = None,
    write_dir: str | None = None,
    write_normalized: bool = True,
    write_cropped_norm: bool = True,
    display: str = "raw",
) -> tuple[CaseModel, dict]:
    """跑完整 P2：覆盖率判定 → 裁剪 → 归一化 → 重采样（顺序同 nnU-Net）。

    ``display``：返回的 CaseModel 用哪一份影像 —— ``raw``（重采样后原始强度，默认，
    便于按 HU 看窗宽窗位）或 ``normalized``（z-score 后的结果）。

    返回 ``(新病例, 预处理报告)``；``write_dir`` 不为空时会写出
    ``{case_id}_0000.nii.gz``（原始强度，给 nnUNetPredictor）、
    ``{case_id}_0000_norm.nii.gz``（归一化，供自研推理路径）与
    ``{case_id}_preprocess_report.json``。
    """
    started = time.perf_counter()
    config = config or PreprocessConfig()
    new_id = case_id or case.case_id
    warnings: list[str] = []

    if case.image is None or np.asarray(case.image).size == 0:
        raise ValueError("病例影像为空，无法预处理")
    if looks_already_normalized(case.image):
        warnings.append(
            "输入影像看起来已经归一化（均值≈0、标准差≈1）：请确认没有重复归一化；"
            "若这是 nnU-Net 的输入文件，应使用原始强度版本"
        )

    coverage = assess_coverage(case, config)

    raw = np.asarray(case.image, dtype=np.float32)
    seg = None if not case.has_seg else np.asarray(case.seg)

    # ---- 1) 裁剪到非零区域（训练与推理都做）----------------------------
    mask = nonzero_mask(raw, fill_holes=True)
    bbox = crop_bbox(mask) if config.crop_to_nonzero else (
        0, raw.shape[0], 0, raw.shape[1], 0, raw.shape[2],
    )
    z0, z1, y0, y1, x0, x1 = bbox
    cropped = raw[z0:z1, y0:y1, x0:x1]

    # -- 2) 归一化（训练口径：在"裁剪后的整个数组"上算 mean/std）----------
    if config.normalize_scope == "cropped":
        _, stats_src = normalize_array(cropped, config, mask=None)
        mean, std = stats_src.get("mean"), stats_src.get("std")
        norm_stats = dict(stats_src)
        if mean is None:
            norm_cropped = cropped.astype(np.float32, copy=True)
            full_norm = raw.astype(np.float32, copy=True)
        else:
            norm_cropped = ((cropped - mean) / max(std, NORM_EPS)).astype(np.float32)
            full_norm = ((raw - mean) / max(std, NORM_EPS)).astype(np.float32)
        norm_stats.update(
            applied_to=(
                "整幅影像与裁剪体积都用「裁剪后体积」的统计量（nnU-Net 训练口径）"
                if mean is not None
                else "按配方未做归一化"
            ),
            source_shape_zyx=list(cropped.shape),
        )
    else:
        full_norm, norm_stats = normalize_array(raw, config, mask=None)
        mean, std = norm_stats.get("mean"), norm_stats.get("std")
        norm_cropped = (
            cropped.astype(np.float32, copy=True)
            if mean is None
            else ((cropped - mean) / max(std, NORM_EPS)).astype(np.float32)
        )
        norm_stats.update(source_shape_zyx=list(raw.shape))

    # ---- 3) 重采样到目标间距 -------------------------------------------
    target = tuple(float(v) for v in config.target_spacing)
    old_spacing = tuple(float(v) for v in case.spacing)
    new_shape_full = compute_new_shape(raw.shape, old_spacing, target)
    full_raw_resampled, resample_notes = resample_array(
        raw, new_shape_full, order=config.data_order, is_seg=False,
        order_z=config.order_z, force_separate_z=config.force_separate_z,
        current_spacing=old_spacing, new_spacing=target,
    )
    full_norm_resampled, _ = resample_array(
        full_norm, new_shape_full, order=config.data_order, is_seg=False,
        order_z=config.order_z, force_separate_z=config.force_separate_z,
        current_spacing=old_spacing, new_spacing=target,
    )
    new_shape_cropped = compute_new_shape(cropped.shape, old_spacing, target)
    cropped_norm_resampled, _ = resample_array(
        norm_cropped, new_shape_cropped, order=config.data_order, is_seg=False,
        order_z=config.order_z, force_separate_z=config.force_separate_z,
        current_spacing=old_spacing, new_spacing=target,
    )
    seg_resampled = None
    if seg is not None:
        # 返回给 CaseModel / P1 / P3 / P6 的标签必须与影像同形、同物理网格，
        # 因此标签也在完整重采样网格上重采样；裁剪版训练产物另用自己的仿射。
        seg_resampled, seg_notes = resample_array(
            seg, new_shape_full, order=config.seg_order, is_seg=True,
            order_z=config.order_z, force_separate_z=config.force_separate_z,
            current_spacing=old_spacing, new_spacing=target,
        )
        resample_notes["seg"] = seg_notes
    if resample_notes.get("warning"):
        warnings.append(resample_notes["warning"])

    affine = _center_aligned_affine(case, new_shape_full, target)
    cropped_affine = _center_aligned_affine(
        case,
        new_shape_cropped,
        target,
        lower_zyx=(z0, y0, x0),
        source_shape_zyx=cropped.shape,
    )
    display_image = full_raw_resampled if display == "raw" else full_norm_resampled

    meta = dict(case.meta or {})
    # 几何必须换成重采样后的仿射，否则 case_affine() 会退回旧几何（导出/P6 会用错网格）
    meta["affine"] = [[float(v) for v in row] for row in affine]
    meta.update(
        {
            "preprocess": {
                "recipe_fingerprint": config.fingerprint(),
                "pipeline_order": list(PIPELINE_ORDER),
                "config": config.as_dict(),
                "original_shape_zyx": list(case.shape),
                "original_spacing_mm": list(old_spacing),
                "new_shape_zyx": list(new_shape_full),
                "target_spacing_mm": list(target),
                "crop_bbox_zyx": [z0, z1, y0, y1, x0, x1],
                "cropped_shape_zyx": list(cropped.shape),
                "normalization": norm_stats,
                "resampling": resample_notes,
                "coverage": coverage,
                "double_normalization_guard": (
                    "{case_id}_0000.nii.gz 为原始强度（交给 nnUNetPredictor，它会自行归一化）；"
                    "归一化结果在 {case_id}_0000_norm.nii.gz"
                ).format(case_id=new_id),
                "written": [],
            }
        }
    )
    if warnings:
        meta["warnings"] = list(meta.get("warnings", [])) + warnings

    direction = nifti.direction_from_affine(
        affine, (float(target[2]), float(target[1]), float(target[0]))
    )
    new_case = CaseModel(
        case_id=new_id,
        image=np.asarray(display_image, dtype=np.float32),
        spacing=target,
        origin=tuple(float(v) for v in affine[:3, 3]),
        direction=direction,
        seg=None if seg_resampled is None else np.asarray(seg_resampled, dtype=np.uint8),
        meta=meta,
        paths=dict(case.paths or {}),
    )
    for message in new_case.validate():
        if message not in warnings:
            warnings.append(message)
    if warnings:
        new_case.meta["warnings"] = list(
            dict.fromkeys(list(new_case.meta.get("warnings", [])) + warnings)
        )

    report: dict[str, Any] = {
        "schema": PREPROCESS_SCHEMA,
        "generator": {
            "app_version": APP_VERSION,
            "interface_version": INTERFACE_VERSION,
        },
        "case_id": new_id,
        "generated_by": "P2 预处理流水线（原型内实现，配方对齐 nnU-Net v2.8.1）",
        "recipe_fingerprint": config.fingerprint(),
        "pipeline_order": list(PIPELINE_ORDER),
        "coverage": coverage,
        "original": {
            "shape_zyx": list(case.shape),
            "spacing_mm": list(old_spacing),
            "intensity": case.meta.get("intensity", {}),
        },
        "cropped": {"bbox_zyx": [z0, z1, y0, y1, x0, x1], "shape_zyx": list(cropped.shape)},
        "resampled": {
            "new_shape_zyx": list(new_shape_full),
            "new_shape_cropped_zyx": list(new_shape_cropped),
            "target_spacing_mm": list(target),
            "notes": resample_notes,
            "spacing_already_target": bool(np.allclose(old_spacing, target, atol=1e-3)),
        },
        "normalization": norm_stats,
        "geometry": {
            "affine": [[float(v) for v in row] for row in affine],
            "cropped_affine": [[float(v) for v in row] for row in cropped_affine],
            "origin_mm": [float(v) for v in new_case.origin],
            "direction": list(direction),
            "spacing_mm_zyx": list(target),
            "convention": (
                "中心对齐（nnU-Net 在索引空间重采样，不看 origin；本原型按中心对齐补回几何）；"
                "完整产物与裁剪产物各自保存仿射，旋转为单位方向、列范数等于目标间距"
            ),
        },
        "warnings": warnings,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "config": config.as_dict(),
    }

    if write_dir:
        os.makedirs(write_dir, exist_ok=True)
        written: list[dict] = []

        raw_path = os.path.join(write_dir, f"{new_id}_0000.nii.gz")
        nifti.write_volume(raw_path, full_raw_resampled, affine=affine, dtype=np.float32)
        written.append({"path": os.path.abspath(raw_path), "role": "原始强度（给 nnUNetPredictor）"})

        if write_normalized:
            norm_path = os.path.join(write_dir, f"{new_id}_0000_norm.nii.gz")
            nifti.write_volume(norm_path, full_norm_resampled, affine=affine, dtype=np.float32)
            written.append({"path": os.path.abspath(norm_path), "role": "归一化（自研推理路径/查看）"})

        if write_cropped_norm:
            cropped_path = os.path.join(write_dir, f"{new_id}_0000_cropped_norm.nii.gz")
            nifti.write_volume(
                cropped_path, cropped_norm_resampled, affine=cropped_affine, dtype=np.float32
            )
            written.append(
                {
                    "path": os.path.abspath(cropped_path),
                    "role": "训练口径：裁剪+归一化+重采样（裁剪网格，独立仿射）",
                }
            )

        if seg_resampled is not None:
            seg_path = os.path.join(write_dir, f"{new_id}_seg.nii.gz")
            nifti.write_volume(
                seg_path, np.asarray(seg_resampled, np.uint8), affine=affine, dtype=np.uint8
            )
            written.append(
                {"path": os.path.abspath(seg_path), "role": "重采样后的标签（完整输出网格，与影像同形同仿射）"}
            )

        report["written"] = written
        new_case.paths.update({entry["role"]: entry["path"] for entry in written})
        new_case.meta["preprocess"]["written"] = [entry["path"] for entry in written]

        report_path = os.path.join(write_dir, f"{new_id}_preprocess_report.json")
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump({**report, "recipe_config_json": config.to_json()}, handle, ensure_ascii=False, indent=2)
        report["report_path"] = os.path.abspath(report_path)

    report["case"] = new_case
    return new_case, report


def reproducibility_hash(case: CaseModel) -> str:
    """影像与标签内容的指纹（用于验证"同样输入 + 同样配方 → 同样结果"）。"""
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(case.image, dtype=np.float32).tobytes())
    if case.has_seg:
        digest.update(np.ascontiguousarray(case.seg, dtype=np.uint8).tobytes())
    digest.update(str(tuple(case.spacing)).encode("utf-8"))
    digest.update(str((case.meta.get("preprocess") or {}).get("recipe_fingerprint", "")).encode("utf-8"))
    return digest.hexdigest()


def format_coverage_lines(coverage: dict) -> list[tuple[str, str]]:
    """把覆盖率结论压成"项目 / 数值"两列，供界面展示。"""
    stats = coverage.get("stats", {})
    rows = [
        ("数据充分性判定", coverage.get("verdict", "—")),
        ("覆盖率", f"{stats.get('coverage', 0.0) * 100:.2f}%（阈值 {coverage['thresholds']['coverage_min'] * 100:.0f}%）"),
        ("解剖体素占比", f"{stats.get('anatomy_fraction', 0.0) * 100:.2f}%（{stats.get('anatomy_rule', '—')} 规则）"),
        ("扫描野抗截断", "; ".join(f"{k} {v * 100:.1f}%" for k, v in (stats.get("face_contact") or {}).items()) or "—"),
    ]
    for reason in coverage.get("reasons", []):
        rows.append((f"原因码 {reason.get('code')}", reason.get("detail", "")))
    if coverage.get("missing_regions"):
        rows.append(("缺失区域提示", "；".join(coverage["missing_regions"])))
    return rows


def summarize_elements(case: CaseModel) -> list[str]:
    """元素清单（预处理报告里记一份，便于追溯标签语义）。"""
    if not case.has_seg:
        return []
    return [f"{label_name(v)}({element_key(v)})" for v in case.element_values()]
