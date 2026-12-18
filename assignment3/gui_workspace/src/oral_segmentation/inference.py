"""P3：把现有 coarse + fine 预测流程封装成规范 36 类输出。

当前封装的是**已经训练好的两个模型和既定的离线组合规则**，不是一个新训练的
端到端 36 类模型：

1. coarse（Dataset113，5 类：合并牙齿/上颌骨/下颌骨/左右牙槽管）对输入影像推理；
2. fine（Dataset115，32 个 FDI 牙位）对同一影像推理；
3. 每一颗 fine FDI 仅保留最大 6-连通域，最大块 < ``min_component_voxels`` 则清空；
4. coarse 的 2/3/4/5 重映射为规范 33/34/35/36；cleaned fine 的 1..32 覆盖冲突体素；
   coarse 的合并牙齿标签 1 整体弃用，未被 fine 覆盖处留背景；
5. 覆盖完成后再清理非牙结构的孤立碎片（6-连通；只删连通块，不重标其他标签、
   不做形态学、不改变牙齿、几何或灰度）：下颌骨只保留最大连通块；上颌骨仅当最大
   连通块 ≥ ``maxilla_min_voxels``（默认 10000 体素）时保留该块，否则清空；左牙槽管
   删除 < ``canal_left_min_voxels``（默认 1000 体素）的碎片；右牙槽管只保留最大连通块。
   该后处理只是碎片治理，不提升模型精度，右牙槽管仍不可靠，详见验证报告；
6. 结果以 **uint8 规范 36 类 NIfTI** 落盘，并由现有 P1/GUI 基线作为普通 ``CaseModel`` 载入。

运行边界
--------
* nnU-Net 权重只在外部训练环境中；本模块在该环境的独立 Python 子进程里调用其正式
  CLI 入口，不把 torch/nnU-Net 强塞进 GUI 虚拟环境。GUI 一侧仍通过 ``FunctionWorker``
  在后台线程调度，主线程不做推理。
* SimpleITK/nnU-Net 在 Windows 上不能直接处理非 ASCII 路径，所以模型输入/输出暂存在
  ASCII 临时目录，最终文件再由支持 Unicode 的 nibabel 写入/读取。
* 输入当前仅支持**单个已脱敏的 `.nii.gz`**（含正确物理几何的 NIfTI，建议为 HU 强度）。
  不做 DICOM 序列解析、不调用 P2 的自定义重采样代码、不修改输入灰度；nnU-Net 推理
  时按其训练计划自行预处理/归一化。
* 输出中的 33–36 仍来自 coarse，质量边界见验证报告；本模块只做结构/标签检查，不做
  临床精度判定，也不把“成功生成文件”当成“可用于诊断/手术/打印”。
"""

from __future__ import annotations

import dataclasses
import datetime as _datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Mapping

import numpy as np
from scipy import ndimage

from . import nifti, resources
from .version import APP_VERSION, INTERFACE_VERSION, PREDICTION_SCHEMA

ProgressCallback = Callable[[int, str], None]

DEFAULT_CONFIG_RELATIVE_PATH = Path("logs") / "inference.local.json"
CASE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

_NNUNET_ENTRYPOINT_CODE = (
    "from nnunetv2.inference.predict_from_raw_data import predict_entry_point; "
    "predict_entry_point()"
)


class InferenceError(RuntimeError):
    """推理流程失败（环境、模型、输入、子进程或输出校验）。"""


DEFAULT_EXT_TRAINERS_DIR = resources.resource_path("trainers")


def bundled_inference_defaults() -> dict[str, Any]:
    """冻结发行版自带的推理运行时与权重；源码运行不使用这些默认值。"""
    runtime_python = resources.bundled_runtime_python()
    models_root = resources.bundled_models_root()
    scratch = resources.bundled_scratch_root()
    return {
        "nnunet_python": str(runtime_python),
        "nnunet_results": str(models_root),
        "nnunet_raw": str(scratch / "raw"),
        "nnunet_preprocessed": str(scratch / "preprocessed"),
        "device": "cuda",
        "step_size": 0.5,
        "low_vram": False,
    }


class InferenceUnavailable(InferenceError):
    """现有预测流程的运行环境/权重不完整或未配置。"""


class InferenceOutputExists(InferenceError):
    """目标目录已有内容且未显式允许覆盖；不静默覆盖已有结果。"""


def _utc_now() -> str:
    return _datetime.datetime.now(_datetime.timezone.utc).isoformat(timespec="seconds")


def _emit(progress: ProgressCallback | None, percent: int, message: str) -> None:
    if progress is not None:
        progress(max(0, min(100, int(round(percent)))), message)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise InferenceUnavailable(f"无法解析布尔配置：{value!r}（可用 true/false）")


@dataclasses.dataclass(frozen=True)
class InferenceConfig:
    """现有预测流程的配置。默认权重/规则与本仓库验证记录一致，可经环境覆盖。"""

    nnunet_python: str
    nnunet_results: str
    nnunet_raw: str = r"D:\nnunet_tf2\raw"
    nnunet_preprocessed: str = r"D:\nnunet_tf2\preprocessed"
    device: str = "cuda"
    step_size: float = 0.5
    low_vram: bool = False
    fold: int = 0
    #: 外部 nnU-Net trainer 目录，经 ``nnUNet_extTrainer`` 提供给推理子进程。
    #: 留空时使用随本项目提供的 ``GUI_工作区/trainers``（内含 fine 扩展模型的自定义
    #: trainer，训练/推理必须能找到同名类才能载入 checkpoint）。
    nnunet_ext_trainer: str = ""

    coarse_dataset: int = 113
    coarse_plans: str = "nnUNetPlans"
    coarse_trainer: str = "nnUNetTrainer"
    coarse_config: str = "3d_fullres"
    coarse_checkpoint: str = "checkpoint_best.pth"

    fine_dataset: int = 115
    fine_plans: str = "nnUNetPlansTooth"
    fine_trainer: str = "nnUNetTrainer_ClassBalancedToothExtended"
    fine_config: str = "3d_fullres"
    fine_checkpoint: str = "checkpoint_final.pth"

    min_component_voxels: int = 500
    maxilla_min_voxels: int = 10000
    canal_left_min_voxels: int = 1000

    def __post_init__(self) -> None:
        for name in (
            "nnunet_python", "nnunet_results", "nnunet_raw", "nnunet_preprocessed",
            "device", "coarse_plans", "coarse_trainer", "coarse_config", "coarse_checkpoint",
            "fine_plans", "fine_trainer", "fine_config", "fine_checkpoint",
            "nnunet_ext_trainer",
        ):
            object.__setattr__(self, name, str(getattr(self, name)).strip())
        object.__setattr__(self, "fold", int(self.fold))
        object.__setattr__(self, "step_size", float(self.step_size))
        object.__setattr__(self, "min_component_voxels", int(self.min_component_voxels))
        object.__setattr__(self, "maxilla_min_voxels", int(self.maxilla_min_voxels))
        object.__setattr__(self, "canal_left_min_voxels", int(self.canal_left_min_voxels))
        object.__setattr__(self, "coarse_dataset", int(self.coarse_dataset))
        object.__setattr__(self, "fine_dataset", int(self.fine_dataset))
        object.__setattr__(self, "low_vram", _parse_bool(self.low_vram))

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        project_root: str | os.PathLike[str] | None = None,
    ) -> "InferenceConfig":
        """读取运行配置；环境变量优先于用户 JSON，后者优先于内置/随包默认值。

        源码运行的 JSON 默认位置：``<GUI_工作区>/logs/inference.local.json``（被 .gitignore 排除）；
        冻结发行版默认使用随包的 ``runtime/python`` 与 ``models/unified36-coarse-fine-v1.0``，
        不需要任何外部 Python/nnU-Net 环境；用户 JSON 默认在
        ``%LOCALAPPDATA%/OralSeg/logs/inference.local.json``（可选），也可用
        ``ORAL_SEG_INFERENCE_CONFIG`` 指定。显式字段覆盖随包默认，
        必需字段为 ``nnunet_python`` 与 ``nnunet_results``。
        """
        env = os.environ if environ is None else environ
        frozen_bundle = project_root is None and resources.is_frozen()
        if project_root is not None:
            root = Path(project_root)
        elif frozen_bundle:
            root = resources.writable_root()
        else:
            root = resources.source_root()
        configured_path = env.get("ORAL_SEG_INFERENCE_CONFIG")
        config_path = Path(configured_path) if configured_path else root / DEFAULT_CONFIG_RELATIVE_PATH
        data: dict[str, Any] = {}
        if frozen_bundle:
            data.update(bundled_inference_defaults())
        if configured_path and not config_path.is_file():
            raise InferenceUnavailable(f"ORAL_SEG_INFERENCE_CONFIG 指向的文件不存在：{config_path}")
        if config_path.is_file():
            try:
                loaded = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise InferenceUnavailable(f"无法读取推理配置文件 {config_path}：{exc}") from exc
            if not isinstance(loaded, dict):
                raise InferenceUnavailable(f"推理配置必须是 JSON 对象：{config_path}")
            data.update({k: v for k, v in loaded.items() if not str(k).startswith("_")})

        env_names = {
            "nnunet_python": "ORAL_SEG_NNUNET_PYTHON",
            "nnunet_results": "ORAL_SEG_NNUNET_RESULTS",
            "nnunet_raw": "ORAL_SEG_NNUNET_RAW",
            "nnunet_preprocessed": "ORAL_SEG_NNUNET_PREPROCESSED",
            "device": "ORAL_SEG_DEVICE",
            "step_size": "ORAL_SEG_STEP_SIZE",
            "low_vram": "ORAL_SEG_LOW_VRAM",
            "min_component_voxels": "ORAL_SEG_MIN_COMPONENT_VOXELS",
            "maxilla_min_voxels": "ORAL_SEG_MAXILLA_MIN_VOXELS",
            "canal_left_min_voxels": "ORAL_SEG_CANAL_LEFT_MIN_VOXELS",
            "nnunet_ext_trainer": "ORAL_SEG_NNUNET_EXT_TRAINER",
        }
        for field_name, env_name in env_names.items():
            value = env.get(env_name)
            if value is not None and str(value).strip():
                data[field_name] = value

        known = {field.name for field in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise InferenceUnavailable(
                f"推理配置包含未知字段 {unknown}；支持字段：{sorted(known)}"
            )
        missing = [key for key in ("nnunet_python", "nnunet_results") if not data.get(key)]
        if missing:
            raise InferenceUnavailable(
                "尚未配置现有模型运行环境：缺少 " + "、".join(missing) + "。\n"
                "请在本机（不入库）的 logs/inference.local.json 中填写 nnunet_python 与 "
                "nnunet_results（可同时填 nnunet_raw/nnunet_preprocessed/device），"
                "或设置环境变量 ORAL_SEG_NNUNET_PYTHON 与 ORAL_SEG_NNUNET_RESULTS。\n"
                "当前模型的权重/环境文件不随 GUI 仓库分发。"
            )
        try:
            return cls(**data)
        except (TypeError, ValueError) as exc:
            raise InferenceUnavailable(f"推理配置字段值无效：{exc}") from exc

    def dataset_dirs(self, stage: str) -> list[Path]:
        """在 ``nnunet_results`` 下定位数据集，不依赖中文路径字面量。"""
        if stage == "coarse":
            dataset_id = self.coarse_dataset
        elif stage == "fine":
            dataset_id = self.fine_dataset
        else:  # pragma: no cover - 内部调用只传两种阶段
            raise ValueError(stage)
        root = Path(self.nnunet_results)
        return sorted(p for p in root.glob(f"Dataset{dataset_id:03d}_*") if p.is_dir())

    def model_dir(self, stage: str) -> Path:
        """返回某个阶段的 nnU-Net 结果目录，并确认 trainer/plans/config 与权重存在。"""
        if stage == "coarse":
            dataset_id, plans, trainer, config, checkpoint = (
                self.coarse_dataset, self.coarse_plans, self.coarse_trainer,
                self.coarse_config, self.coarse_checkpoint,
            )
        else:
            dataset_id, plans, trainer, config, checkpoint = (
                self.fine_dataset, self.fine_plans, self.fine_trainer,
                self.fine_config, self.fine_checkpoint,
            )
        roots = self.dataset_dirs(stage)
        if not roots:
            raise InferenceUnavailable(
                f"{stage} 模型数据集缺失：{self.nnunet_results} 下没有 "
                f"Dataset{dataset_id:03d}_* 目录。请检查 nnunet_results 配置。"
            )
        folder_name = f"{trainer}__{plans}__{config}"
        candidates = [root / folder_name for root in roots if (root / folder_name).is_dir()]
        if not candidates:
            raise InferenceUnavailable(
                f"{stage} 模型结果目录缺失：期望 {folder_name}，实际数据集目录为 "
                f"{[p.name for p in roots]}（在 {self.nnunet_results} 下）。"
            )
        if len(candidates) > 1:  # pragma: no cover - 同 ID 多于一个数据集属环境配置错误
            raise InferenceUnavailable(f"{stage} 模型匹配到多个目录，无法唯一确定：{candidates}")
        model_dir = candidates[0]
        weights = model_dir / f"fold_{self.fold}" / checkpoint
        if not weights.is_file():
            raise InferenceUnavailable(f"{stage} 权重文件不存在：{weights}")
        return model_dir

    def ext_trainer_dir(self) -> Path:
        """外部 trainer 搜索目录；未配置时取本 GUI 工作区随附的 ``trainers/``。"""
        return Path(self.nnunet_ext_trainer) if self.nnunet_ext_trainer else DEFAULT_EXT_TRAINERS_DIR

    def validate_runtime(self) -> None:
        """在启动任一模型前检查全部运行前提，避免跑到一半才发现缺文件。"""
        python = Path(self.nnunet_python)
        if not python.is_file():
            raise InferenceUnavailable(f"找不到 nnU-Net 运行环境中的 Python：{python}")
        ext_dir = self.ext_trainer_dir()
        if not ext_dir.is_dir():
            raise InferenceUnavailable(
                f"找不到 nnU-Net 自定义 trainer 目录：{ext_dir}。\n"
                "请保留 GUI_工作区/trainers/nnUNetTrainer_ClassBalancedTooth.py，"
                "或在配置中把 nnunet_ext_trainer（或 ORAL_SEG_NNUNET_EXT_TRAINER）指向正确目录。"
            )
        if self.fine_trainer.startswith("nnUNetTrainer_ClassBalancedTooth"):
            trainer_files = list(ext_dir.rglob("*.py"))
            if not any(self.fine_trainer in p.read_text(encoding="utf-8", errors="ignore") for p in trainer_files):
                raise InferenceUnavailable(
                    f"外部 trainer 目录 {ext_dir} 中未找到 fine 模型所需的类定义 "
                    f"{self.fine_trainer}，无法载入 checkpoint。"
                )
        for label, directory in (
            ("nnunet_raw", self.nnunet_raw),
            ("nnunet_preprocessed", self.nnunet_preprocessed),
            ("nnunet_results", self.nnunet_results),
        ):
            if not Path(directory).is_dir():
                raise InferenceUnavailable(f"{label} 目录不存在：{directory}")
        if not (0.0 < self.step_size <= 1.0):
            raise InferenceUnavailable(f"step_size 必须在 (0, 1] 内，当前为 {self.step_size}")
        for name in ("min_component_voxels", "maxilla_min_voxels", "canal_left_min_voxels"):
            if int(getattr(self, name)) < 1:
                raise InferenceUnavailable(f"{name} 必须为正整数，当前为 {getattr(self, name)}")
        if self.fold < 0:
            raise InferenceUnavailable(f"fold 不能为负数，当前为 {self.fold}")
        self.model_dir("coarse")
        self.model_dir("fine")


@dataclasses.dataclass(frozen=True)
class PredictionResult:
    """一次真实模型预测的落盘结果；GUI/pipeline 最终转成普通 CaseModel。"""

    case_id: str
    output_dir: str
    image_path: str
    seg_path: str
    coarse_raw_path: str
    fine_raw_path: str
    report_path: str
    report: dict[str, Any]

    @property
    def flags(self) -> list[str]:
        return list((self.report.get("quality") or {}).get("flags") or [])


# --------------------------------------------------------------------------
# 确定性组合规则（与已评估的 25_compose_unified36.py 同口径）
# --------------------------------------------------------------------------

TOOTH_LABELS: tuple[int, ...] = tuple(range(1, 33))
COARSE_TO_CANONICAL36: dict[int, int] = {2: 33, 3: 34, 4: 35, 5: 36}
_COARSE_ALLOWED = frozenset(range(6))
_FINE_ALLOWED = frozenset(range(33))


def _validate_label_array(array: np.ndarray, allowed: frozenset[int] | range, name: str) -> np.ndarray:
    values = np.asarray(array)
    if values.ndim != 3 or values.size == 0:
        raise InferenceError(f"{name} 预测必须是三维非空体数据，当前 shape={values.shape}")
    if values.dtype.kind not in "ui":
        raise InferenceError(f"{name} 预测必须为整数标签数组，当前 dtype={values.dtype}")
    present = {int(v) for v in np.unique(values)}
    illegal = sorted(present - set(allowed))
    if illegal:
        raise InferenceError(f"{name} 预测出现非法标签 {illegal}（允许范围 {sorted(allowed)}）")
    return values


DEFAULT_MAXILLA_MIN_VOXELS = 10000
DEFAULT_CANAL_LEFT_MIN_VOXELS = 1000

_NON_TOOTH_CLEANING_RULES: dict[int, tuple[str, str | None]] = {
    33: ("keep_largest_component_if_at_least_min_voxels", "maxilla_min_voxels"),
    34: ("keep_largest_component", None),
    35: ("remove_components_smaller_than_min_voxels", "canal_left_min_voxels"),
    36: ("keep_largest_component", None),
}


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise InferenceError(f"{name} 必须为正整数")
    return int(value)


def _clean_fine_teeth(fine: np.ndarray, min_component_voxels: int, connectivity: int = 1) -> tuple[np.ndarray, dict[str, int]]:
    structure = ndimage.generate_binary_structure(3, connectivity)
    cleaned = fine.copy()
    stats = {"components_removed": 0, "voxels_removed": 0, "labels_cleared": 0}
    for label in TOOTH_LABELS:
        mask = fine == label
        if not mask.any():
            continue
        # 只对牙齿的包围盒做连通域标记：盒外全为背景，不改变 6-邻接连通关系，显著降低整例耗时
        zs = np.flatnonzero(mask.any(axis=(1, 2)))
        ys = np.flatnonzero(mask.any(axis=(0, 2)))
        xs = np.flatnonzero(mask.any(axis=(0, 1)))
        z0, z1 = int(zs[0]), int(zs[-1]) + 1
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        x0, x1 = int(xs[0]), int(xs[-1]) + 1
        labelled, count = ndimage.label(mask[z0:z1, y0:y1, x0:x1], structure=structure)
        sizes = np.bincount(labelled.ravel(), minlength=count + 1)
        sizes[0] = 0
        largest = int(sizes.argmax())
        keep = np.zeros(count + 1, dtype=bool)
        if sizes[largest] >= min_component_voxels:
            keep[largest] = True
        else:
            stats["labels_cleared"] += 1
        remove = ~keep
        remove[0] = False
        removed_ids = np.flatnonzero(remove)
        if len(removed_ids) == 0:
            continue
        # 该标签的另一连通域仅归零，不重标为别的牙位、不做形态学
        cleaned[z0:z1, y0:y1, x0:x1][remove[labelled]] = 0
        stats["components_removed"] += int(len(removed_ids))
        stats["voxels_removed"] += int(sizes[removed_ids].sum())
    return cleaned, stats


def _clean_non_tooth_structures(
    unified: np.ndarray,
    maxilla_min_voxels: int,
    canal_left_min_voxels: int,
    connectivity: int = 1,
) -> dict[str, dict[str, Any]]:
    """清理规范 33–36 的孤立连通块（原地修改 ``unified``），返回逐标签统计。

    只把选定连通块归零：牙齿 1–32、其他骨/管类别与背景都不变，不重标标签。
    """
    structure = ndimage.generate_binary_structure(3, connectivity)
    thresholds = {"maxilla_min_voxels": maxilla_min_voxels, "canal_left_min_voxels": canal_left_min_voxels}
    stats: dict[str, dict[str, Any]] = {}
    for label in COARSE_TO_CANONICAL36.values():
        rule, threshold_name = _NON_TOOTH_CLEANING_RULES[label]
        threshold = thresholds.get(threshold_name) if threshold_name else None
        entry: dict[str, Any] = {
            "rule": rule,
            "min_voxels": threshold,
            "input_components": 0,
            "kept_components": 0,
            "removed_components": 0,
            "removed_voxels": 0,
            "cleared": False,
        }
        mask = unified == label
        if not mask.any():
            stats[str(label)] = entry
            continue
        labelled, count = ndimage.label(mask, structure=structure)
        sizes = np.bincount(labelled.ravel(), minlength=count + 1)
        sizes[0] = 0
        keep = np.zeros(count + 1, dtype=bool)
        if label == 33:
            largest = int(sizes.argmax())
            if int(sizes[largest]) >= int(maxilla_min_voxels):
                keep[largest] = True
        elif label == 35:
            keep[sizes >= int(canal_left_min_voxels)] = True
        else:  # 34 下颌骨、36 右牙槽管：只保留最大连通块
            keep[int(sizes.argmax())] = True
        keep[0] = False
        remove = ~keep
        remove[0] = False
        removed_ids = np.flatnonzero(remove)
        if len(removed_ids):
            unified[remove[labelled]] = 0
        kept = int(count - len(removed_ids))
        entry.update(
            input_components=int(count),
            kept_components=kept,
            removed_components=int(len(removed_ids)),
            removed_voxels=int(sizes[removed_ids].sum()) if len(removed_ids) else 0,
            cleared=bool(kept == 0),
        )
        stats[str(label)] = entry
    return stats


def compose_unified36(
    coarse: np.ndarray,
    fine: np.ndarray,
    min_component_voxels: int = 500,
    *,
    maxilla_min_voxels: int = DEFAULT_MAXILLA_MIN_VOXELS,
    canal_left_min_voxels: int = DEFAULT_CANAL_LEFT_MIN_VOXELS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """将**原始** coarse 0–5 与 fine 0–32 预测合成为规范 36 类 uint8 数组。

    纯确定性规则：不重采样、不平滑、不改几何、不学习融合权重。详见模块文档。
    输入数组为 ``(Z, Y, X)``；返回同形状 ``uint8`` 与可 JSON 序列化统计。
    """
    min_voxels = _positive_int(min_component_voxels, "min_component_voxels")
    maxilla_voxels = _positive_int(maxilla_min_voxels, "maxilla_min_voxels")
    canal_voxels = _positive_int(canal_left_min_voxels, "canal_left_min_voxels")
    coarse = _validate_label_array(coarse, _COARSE_ALLOWED, "coarse")
    fine = _validate_label_array(fine, _FINE_ALLOWED, "fine")
    if coarse.shape != fine.shape:
        raise InferenceError(f"coarse/fine 预测形状不一致：{coarse.shape} vs {fine.shape}")

    cleaned, cleaning = _clean_fine_teeth(fine, min_voxels)
    cleaned = cleaned.astype(np.uint8, copy=False)
    fine_mask = cleaned != 0

    # 先映射 coarse 非牙（2..5 → 33..36）；背景和将被弃用的合并牙(1)均为 0。
    unified = np.zeros(coarse.shape, dtype=np.uint8)
    coarse_counts: dict[str, int] = {}
    for source in range(6):
        mask = coarse == source
        coarse_counts[str(source)] = int(np.count_nonzero(mask))
        if source in COARSE_TO_CANONICAL36:
            unified[mask] = COARSE_TO_CANONICAL36[source]

    overlap_by_target: dict[str, int] = {}
    for target in COARSE_TO_CANONICAL36.values():
        overlap_by_target[str(target)] = int(np.count_nonzero((unified == target) & fine_mask))
    overlap_total = int(np.count_nonzero((unified != 0) & fine_mask))
    # cleaned fine 逐牙优先，覆盖与 coarse 非牙冲突的体素
    unified[fine_mask] = cleaned[fine_mask]
    # 覆盖完成后再清理 33–36 的孤立碎片；只删连通块，不触碰 1–32 牙齿
    non_tooth_cleaning = _clean_non_tooth_structures(unified, maxilla_voxels, canal_voxels)

    coarse_teeth = coarse == 1
    coarse_teeth_total = int(np.count_nonzero(coarse_teeth))
    coarse_teeth_covered = int(np.count_nonzero(coarse_teeth & fine_mask))
    raw_fine_fg = int(np.count_nonzero(fine))
    clean_fine_fg = int(np.count_nonzero(fine_mask))
    stats: dict[str, Any] = {
        "fine_cleaning": cleaning,
        "raw_fine_foreground_voxels": raw_fine_fg,
        "cleaned_fine_foreground_voxels": clean_fine_fg,
        "raw_fine_predicted_labels": [int(v) for v in np.unique(fine) if int(v) != 0],
        "cleaned_fine_predicted_labels": [int(v) for v in np.unique(cleaned) if int(v) != 0],
        "coarse_source_voxels": coarse_counts,
        "coarse_merged_teeth_discarded_voxels": coarse_teeth_total,
        "coarse_merged_teeth_covered_by_cleaned_fine_voxels": coarse_teeth_covered,
        "coarse_merged_teeth_uncovered_mapped_to_background_voxels": coarse_teeth_total - coarse_teeth_covered,
        "fine_overrides_coarse_non_tooth_voxels": overlap_total,
        "fine_overrides_coarse_non_tooth_by_canonical_label": overlap_by_target,
        "non_tooth_cleaning": non_tooth_cleaning,
        "non_tooth_fragment_voxels_removed": int(
            sum(item["removed_voxels"] for item in non_tooth_cleaning.values())
        ),
        "unified_foreground_voxels": int(np.count_nonzero(unified)),
        "output_present_labels": [int(v) for v in np.unique(unified) if int(v) != 0],
    }
    return unified, stats


def _composition_rule_fingerprint(cfg: InferenceConfig) -> str:
    """把实际生效的组合/碎片清理规则序列化为短指纹，随预测报告留档。"""
    payload = {
        "rules": "unified36-postproc-2",
        "connectivity": 1,
        "fine_tooth_min_component_voxels": int(cfg.min_component_voxels),
        "maxilla": {
            "rule": "largest_component_if_at_least_min_voxels",
            "min_voxels": int(cfg.maxilla_min_voxels),
        },
        "mandible": {"rule": "largest_component"},
        "canal_left": {
            "rule": "remove_components_smaller_than_min_voxels",
            "min_voxels": int(cfg.canal_left_min_voxels),
        },
        "canal_right": {"rule": "largest_component"},
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


# --------------------------------------------------------------------------
# ASCII 暂存与子进程执行
# --------------------------------------------------------------------------


def ascii_scratch_parent(config: InferenceConfig) -> str:
    """找一个可用的全 ASCII 目录作为 nnU-Net 临时输入/输出父目录。"""
    candidates: list[str] = []
    for key in ("ORAL_SEG_ASCII_TMPDIR", "TEMP", "TMP"):
        value = os.environ.get(key)
        if value:
            candidates.append(value)
    candidates.append(tempfile.gettempdir())
    # 本地训练数据根通常已是 ASCII；作为系统临时目录不可用时的退路
    candidates.append(str(Path(config.nnunet_results).parent.parent))
    candidates.append(str(Path(config.nnunet_results).parent))
    for candidate in candidates:
        if candidate and str(os.path.abspath(candidate)).isascii() and os.path.isdir(candidate):
            return str(os.path.abspath(candidate))
    raise InferenceUnavailable(
        "找不到全 ASCII 的可写暂存父目录；请设置 ORAL_SEG_ASCII_TMPDIR 指向一个 ASCII 目录。"
    )


def _read_label_volume(path: str | os.PathLike[str]) -> tuple[np.ndarray, np.ndarray]:
    """读取**标签** NIfTI 并保留整型 dtype 与 affine；不做图像强度转 float32。

    ``oral_segmentation.nifti.read_nifti`` 面向影像显示会把数组统一转 float32，不能用来
    检查“模型预测是否为整型标签”。这里通过 nibabel 读取原始 dataobj（Unicode 路径安全）。
    """
    try:
        import nibabel as nib  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - requirements 固定包含 nibabel
        raise InferenceUnavailable("读取预测标签需要 nibabel，请先安装 requirements。") from exc
    try:
        image = nib.load(str(path))
        raw = np.asanyarray(image.dataobj)
    except Exception as exc:
        raise InferenceError(f"无法读取标签 NIfTI（{path}）：{exc}") from exc
    if raw.ndim == 4 and raw.shape[-1] == 1:
        raw = raw[..., 0]
    if raw.ndim != 3:
        raise InferenceError(f"标签 NIfTI 必须为三维体数据，读到 shape={raw.shape}：{path}")
    array = np.asanyarray(raw).transpose(2, 1, 0)
    affine = np.asarray(image.affine, dtype=float).copy()
    return array, affine


def _sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class Unified36Predictor:
    """对单个 NIfTI 影像运行现有 coarse + fine 流程并写出规范 36 类病例。"""

    def __init__(self, config: InferenceConfig | None = None) -> None:
        self.config = config or InferenceConfig.from_env()

    def _stage_settings(self, stage: str) -> tuple[str, str, str, str, str, int, int]:
        cfg = self.config
        if stage == "coarse":
            return (
                str(cfg.coarse_dataset), cfg.coarse_plans, cfg.coarse_trainer,
                cfg.coarse_config, cfg.coarse_checkpoint, 3, 38,
            )
        return (
            str(cfg.fine_dataset), cfg.fine_plans, cfg.fine_trainer,
            cfg.fine_config, cfg.fine_checkpoint, 40, 85,
        )

    def _run_nnunet(
        self,
        stage: str,
        input_dir: Path,
        output_dir: Path,
        log_path: Path,
        progress: ProgressCallback | None,
    ) -> None:
        """在外部 nnU-Net 环境中执行一个阶段，支持进度心跳和取消时终止子进程。"""
        dataset, plans, trainer, config_name, checkpoint, pct, _ = self._stage_settings(stage)
        desc = "coarse 五类模型推理" if stage == "coarse" else "fine 逐牙模型推理"
        output_dir.mkdir(parents=True, exist_ok=True)
        command = [
            str(self.config.nnunet_python),
            "-X", "utf8", "-c", _NNUNET_ENTRYPOINT_CODE,
            "-i", str(input_dir),
            "-o", str(output_dir),
            "-d", dataset, "-p", plans, "-tr", trainer, "-c", config_name,
            "-f", str(self.config.fold), "-chk", checkpoint,
            "-device", self.config.device, "-step_size", str(self.config.step_size),
            "--disable_progress_bar",
        ]
        if self.config.low_vram:
            command.append("--not_on_device")
        env = os.environ.copy()
        env.update(
            {
                "nnUNet_raw": str(self.config.nnunet_raw),
                "nnUNet_preprocessed": str(self.config.nnunet_preprocessed),
                "nnUNet_results": str(self.config.nnunet_results),
                # fine uses the project's custom trainer class; nnU-Net's built-in lookup
                # falls back to this directory when it cannot find it in the installed package.
                "nnUNet_extTrainer": str(self.config.ext_trainer_dir().resolve()),
                "nnUNet_compile": "0",
                "PYTHONUNBUFFERED": "1",
                "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8",
                # 推理子进程会导入随包/随仓库的自定义 trainer；不写 __pycache__，避免修改只读安装目录或工作区
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8", errors="replace") as log:
            log.write(f"\n===== {stage} =====\n$ " + " ".join(command) + "\n\n")
            log.flush()
            started = time.monotonic()
            last_tick = started
            try:
                process = subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, env=env, cwd=str(output_dir.parent),
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                )
            except OSError as exc:
                raise InferenceUnavailable(
                    f"无法启动 {stage} 模型的外部 Python 进程：{exc}\n请检查 nnunet_python 配置。"
                ) from exc
            lines: queue.Queue[str | None] = queue.Queue()
            recent: list[str] = []

            def _reader() -> None:
                try:
                    assert process.stdout is not None
                    for line in process.stdout:
                        lines.put(line)
                finally:
                    lines.put(None)

            reader = threading.Thread(target=_reader, name=f"oral-seg-{stage}-log", daemon=True)
            reader.start()
            _emit(progress, pct, f"{desc}运行中…")
            try:
                while True:
                    try:
                        line = lines.get(timeout=0.2)
                    except queue.Empty:
                        now = time.monotonic()
                        if now - last_tick >= 1.0:
                            _emit(
                                progress, pct,
                                f"{desc}运行中…已用 {int(now - started)} s（GUI 可取消）",
                            )
                            last_tick = now
                        continue
                    if line is None:
                        break
                    log.write(line)
                    log.flush()
                    compact = line.replace("\r", " ").strip()
                    if compact:
                        recent.append(compact[:240])
                        if len(recent) > 12:
                            del recent[0]
                returncode = process.wait()
            except BaseException:
                # 自然取消/用户中断/回调异常：不让 nnU-Net 子进程变孤儿继续占显存
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        try:
                            process.wait(timeout=5)
                        except Exception:  # pragma: no cover - 极端 OS 错误路径
                            pass
                raise
            finally:
                reader.join(timeout=3.0)
                if process.poll() is None:  # pragma: no cover - 仅异常清理兜底
                    process.kill()
            if returncode != 0:
                tail = " | ".join(recent[-5:])
                raise InferenceError(
                    f"{stage} 模型推理失败（子进程退出码 {returncode}）。\n"
                    f"诊断日志：{log_path}\n{tail}"
                )
        elapsed = time.monotonic() - started
        _emit(progress, self._stage_settings(stage)[6], f"{desc}完成（{elapsed:.1f} s）")

    def predict(
        self,
        image_path: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        case_id: str | None = None,
        progress: ProgressCallback | None = None,
        overwrite: bool = False,
    ) -> PredictionResult:
        """单个 ``*.nii.gz`` → 现有模型 → 规范 36 类病例目录 + 预测报告。"""
        cfg = self.config
        started_at = _utc_now()
        t0 = time.perf_counter()

        source = Path(os.path.abspath(os.fspath(image_path)))
        if not source.is_file():
            raise InferenceError(f"输入影像不存在：{source}")
        if not source.name.lower().endswith(".nii.gz"):
            raise InferenceError(
                f"当前 P3 封装仅接受已脱敏的单个 .nii.gz 文件：{source.name}；"
                "请由 P1 完成格式转换/命名，其他格式不在此封装范围。"
            )
        if case_id is None:
            stem = source.name[: -len(".nii.gz")]
            if stem.endswith("_0000"):
                stem = stem[: -len("_0000")]
            case_id = stem
        case_id = str(case_id).strip()
        if not CASE_ID_PATTERN.fullmatch(case_id):
            raise InferenceError(
                f"case_id 必须是 ASCII 字母/数字/下划线/连字符且不以符号开头，当前为 {case_id!r}；"
                "请把文件重命名为 case001_0000.nii.gz 这类 ASCII 名称，或显式传入 case_id。"
            )

        destination = Path(os.path.abspath(os.fspath(output_dir)))
        if destination.exists():
            if not destination.is_dir():
                raise InferenceError(f"输出路径已存在且不是目录：{destination}")
            if any(destination.iterdir()) and not overwrite:
                raise InferenceOutputExists(
                    f"输出目录已有内容且未允许覆盖：{destination}\n"
                    "请指定新的输出目录，或显式选择允许覆盖（--overwrite）。"
                )

        try:
            _emit(progress, 0, "检查输入影像与模型运行环境…")
            cfg.validate_runtime()
            try:
                input_info = nifti.read_nifti(str(source))
            except Exception as exc:
                raise InferenceError(f"无法读取输入 NIfTI（{source.name}）：{exc}") from exc
            input_array = np.asarray(input_info["array"])
            if input_array.ndim != 3 or input_array.size == 0:
                raise InferenceError(f"输入影像必须为三维非空 NIfTI，当前 shape={input_array.shape}")
            if not np.isfinite(input_array).all():
                raise InferenceError("输入影像包含 NaN/Inf；请先由 P1/P2 修复数据。")
            input_affine = np.asarray(input_info["affine"], dtype=float)
            if any(float(s) <= 0 for s in input_info["spacing"]):
                raise InferenceError(f"输入影像 spacing 非法：{input_info['spacing']}")
            input_shape = tuple(int(v) for v in input_array.shape)
            input_dtype = str(input_info["dtype"])
        except InferenceError as exc:
            if isinstance(exc, InferenceUnavailable):
                raise
            raise InferenceError(f"{exc}") from exc

        # 输出目录检查与创建只发生在输入/环境检查之后
        destination.mkdir(parents=True, exist_ok=True)
        owns_output = True
        canonical_image = destination / f"{case_id}_0000.nii.gz"
        seg_path = destination / f"{case_id}_seg.nii.gz"
        report_path = destination / "prediction_report.json"
        log_path = destination / "inference.log"
        raw_coarse = destination / "raw" / "coarse" / f"{case_id}.nii.gz"
        raw_fine = destination / "raw" / "fine" / f"{case_id}.nii.gz"

        report: dict[str, Any] = {
            "schema": PREDICTION_SCHEMA,
            "generator": {
                "app_version": APP_VERSION,
                "interface_version": INTERFACE_VERSION,
                "frozen": resources.is_frozen(),
            },
            "case_id": case_id,
            "status": "running",
            "started_at_utc": started_at,
            "framework": "existing coarse + fine nnU-Net models (offline composed, not an end-to-end 36-class model)",
            "input": {
                "source_file_name": source.name,
                "sha256": _sha256_file(source),
                "shape_zyx": list(input_shape),
                "spacing_mm_zyx": [float(v) for v in input_info["spacing"]],
                "dtype": input_dtype,
            },
            "models": {
                "coarse": {
                    "dataset_id": cfg.coarse_dataset, "trainer": cfg.coarse_trainer,
                    "plans": cfg.coarse_plans, "configuration": cfg.coarse_config,
                    "fold": cfg.fold, "checkpoint": cfg.coarse_checkpoint,
                    "device": cfg.device, "step_size": cfg.step_size, "low_vram": cfg.low_vram,
                },
                "fine": {
                    "dataset_id": cfg.fine_dataset, "trainer": cfg.fine_trainer,
                    "plans": cfg.fine_plans, "configuration": cfg.fine_config,
                    "fold": cfg.fold, "checkpoint": cfg.fine_checkpoint,
                    "device": cfg.device, "step_size": cfg.step_size, "low_vram": cfg.low_vram,
                },
                "composition": {
                    "min_component_voxels": cfg.min_component_voxels,
                    "maxilla_min_voxels": cfg.maxilla_min_voxels,
                    "canal_left_min_voxels": cfg.canal_left_min_voxels,
                    "connectivity": 6,
                    "fine_overrides_coarse": True,
                    "coarse_merged_teeth_label_1": "discarded (uncovered voxels become background)",
                    "non_tooth_cleaning": {
                        "33": {"rule": "largest_component_if_at_least_min_voxels", "min_voxels": cfg.maxilla_min_voxels},
                        "34": {"rule": "largest_component"},
                        "35": {"rule": "remove_components_smaller_than_min_voxels", "min_voxels": cfg.canal_left_min_voxels},
                        "36": {"rule": "largest_component"},
                    },
                    "rule_fingerprint": _composition_rule_fingerprint(cfg),
                },
            },
            "artifacts": {
                "image": canonical_image.name,
                "seg": seg_path.name,
                "coarse_raw": raw_coarse.relative_to(destination).as_posix(),
                "fine_raw": raw_fine.relative_to(destination).as_posix(),
                "report": report_path.name,
                "log": log_path.name,
            },
            "quality": {
                "flags": [],
                "flag_messages": [],
                "notes": [
                    "此结果为逐牙模型与颌骨/牙槽管模型的离线组合，不是单个端到端 36 类模型。",
                    "33–36 来自颌骨/牙槽管分支模型：上颌骨与左/右牙槽管仅作可视化参考；验证显示上颌骨绝对精度不足、右牙槽管明显不可靠。",
                    "33–36 已做连通域碎片清理：下颌骨、右牙槽管仅保留最大连通块；上颌骨仅保留达到阈值的最大连通块（否则清空）；左牙槽管去掉小于阈值的孤立碎片。清理只减少碎片，不提升诊断精度，右牙槽管清理后的重叠指标反而下降，仍不可用于临床避让。",
                    "逐牙 Dice 因牙位/病例而异，本封装未做临床验证，不能替代医师复核。",
                    "未进行自交/最小壁厚/打印验证；生成文件不等于可打印或可直接用于临床。",
                ],
            },
        }

        tmp_final = destination / f".{case_id}_seg.partial.nii.gz"
        try:
            try:
                if os.path.normcase(str(canonical_image)) != os.path.normcase(str(source)):
                    shutil.copyfile(source, canonical_image)
                else:  # pragma: no cover - 仅当显式原地覆盖时触发
                    shutil.copyfile(source, canonical_image.with_name(canonical_image.name + ".copy_tmp.nii.gz"))
                    os.replace(canonical_image.with_name(canonical_image.name + ".copy_tmp.nii.gz"), canonical_image)
            except OSError as exc:
                raise InferenceError(f"无法把输入影像复制到病例目录（{destination}）：{exc}") from exc
            report["artifacts"]["image_sha256"] = _sha256_file(canonical_image)

            scratch_parent = ascii_scratch_parent(cfg)
            with tempfile.TemporaryDirectory(prefix="oral_seg_infer_", dir=scratch_parent) as tmp:
                scratch = Path(tmp)
                stage_input = scratch / "input"
                stage_input.mkdir()
                staged_input = stage_input / f"{case_id}_0000.nii.gz"
                shutil.copyfile(canonical_image, staged_input)

                stage_outputs: dict[str, Path] = {}
                timings: dict[str, float] = {}
                for stage in ("coarse", "fine"):
                    stage_out = scratch / stage
                    stage_out.mkdir()
                    _emit(progress, self._stage_settings(stage)[5], f"启动 {stage} 模型…")
                    stage_t0 = time.perf_counter()
                    self._run_nnunet(stage, stage_input, stage_out, log_path, progress)
                    timings[stage] = round(time.perf_counter() - stage_t0, 3)
                    produced = stage_out / f"{case_id}.nii.gz"
                    if not produced.is_file():
                        raise InferenceError(
                            f"{stage} 模型进程正常退出，但没有生成预测文件 {produced.name}；"
                            f"请检查日志 {log_path}。"
                        )
                    raw_destination = raw_coarse if stage == "coarse" else raw_fine
                    raw_destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(produced, raw_destination)
                    stage_outputs[stage] = produced

                _emit(progress, 87, "校验两路预测的几何与标签范围，执行确定性组合…")
                compose_t0 = time.perf_counter()
                coarse_array, coarse_affine = _read_label_volume(stage_outputs["coarse"])
                fine_array, fine_affine = _read_label_volume(stage_outputs["fine"])
                for stage, array, affine in (
                    ("coarse", coarse_array, coarse_affine), ("fine", fine_array, fine_affine),
                ):
                    if tuple(int(v) for v in array.shape) != input_shape:
                        raise InferenceError(
                            f"{stage} 预测形状 {array.shape} 与输入 {input_shape} 不一致，拒绝写出。"
                        )
                    if not np.allclose(affine, input_affine, rtol=1e-4, atol=1e-4):
                        raise InferenceError(f"{stage} 预测的几何/affine 与输入不一致，拒绝写出。")

                unified, composition = compose_unified36(
                    coarse_array,
                    fine_array,
                    cfg.min_component_voxels,
                    maxilla_min_voxels=cfg.maxilla_min_voxels,
                    canal_left_min_voxels=cfg.canal_left_min_voxels,
                )
                timings["compose"] = round(time.perf_counter() - compose_t0, 3)

            _emit(progress, 92, "写出并回读校验规范 36 类统一标签…")
            # 中间诊断已写入报告；最终标签为规范 uint8 NIfTI（nibabel 支持中文父目录）。
            try:
                nifti.write_volume(str(tmp_final), unified, affine=input_affine, dtype=np.uint8)
                values, readback_affine = _read_label_volume(tmp_final)
                if values.dtype != np.uint8:
                    raise InferenceError(f"写出后的标签 dtype 为 {values.dtype}，预期 uint8。")
                if tuple(int(v) for v in values.shape) != input_shape:
                    raise InferenceError("写出后的标签形状与输入不一致。")
                if not np.allclose(readback_affine, input_affine, rtol=1e-4, atol=1e-4):
                    raise InferenceError("写出后的标签几何/affine 与输入不一致。")
                if not np.array_equal(values, unified):
                    raise InferenceError("写出后的标签数组与内存组合结果不一致。")
                if any(int(v) < 0 or int(v) > 36 for v in np.unique(values)):
                    raise InferenceError("写出后的标签值超出规范 0–36。")
                os.replace(tmp_final, seg_path)
            except InferenceError:
                raise
            except Exception as exc:
                raise InferenceError(f"无法写出/校验规范 36 类 NIfTI：{exc}") from exc
            finally:
                if tmp_final.exists():
                    tmp_final.unlink()

            flags: list[str] = []
            flag_messages: list[str] = []
            if not composition["cleaned_fine_predicted_labels"]:
                flags.append("NO_TEETH_PREDICTED")
                flag_messages.append(
                    "清理后没有任何牙齿标签（1–32）；不能当作有效的逐牙分割，请人工复核输入与结果。"
                )
            report["quality"]["flags"] = flags
            report["quality"]["flag_messages"] = flag_messages
            report["composition"] = composition
            report["timings_seconds"] = {
                **timings,
                "total": round(time.perf_counter() - t0, 3),
            }
            report["output"] = {
                "dtype": "uint8",
                "present_labels": composition["output_present_labels"],
                "sha256": _sha256_file(seg_path),
                "geometry_preserved_from_input": True,
                "array_roundtrip_verified": True,
            }
            report["status"] = "completed"
            report["finished_at_utc"] = _utc_now()
            _write_json_atomic(report_path, report)
        except BaseException as exc:
            if owns_output:
                try:
                    cancelled = exc.__class__.__name__ in {"WorkerCancelled", "KeyboardInterrupt"}
                    report["status"] = "cancelled" if cancelled else "failed"
                    report["finished_at_utc"] = _utc_now()
                    report["elapsed_seconds_before_failure"] = round(time.perf_counter() - t0, 3)
                    report["error"] = {"type": exc.__class__.__name__, "message": str(exc)}
                    _write_json_atomic(report_path, report)
                except Exception:
                    pass
                if tmp_final.exists():
                    try:
                        tmp_final.unlink()
                    except OSError:
                        pass
            raise
        _emit(progress, 100, "现有预测流程完成：已生成规范 36 类标签（仅供参考/复核）")
        return PredictionResult(
            case_id=case_id,
            output_dir=str(destination),
            image_path=str(canonical_image),
            seg_path=str(seg_path),
            coarse_raw_path=str(raw_coarse),
            fine_raw_path=str(raw_fine),
            report_path=str(report_path),
            report=report,
        )
