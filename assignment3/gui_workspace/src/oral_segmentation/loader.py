"""P1-lite：影像导入与完整性校验（原型内最小实现）。

对应接口文档 §3 的 ``P1 loader.py``：读取 NIfTI、创建 :class:`CaseModel`、
提供体素数组与完整几何信息、坏文件明确报错。DICOM 序列与采集设备重传
（SSR-1.1/1.4 的设计保留部分）不在原型范围内。

轴序约定（同时写入 ``meta``，便于 P2/P3 复核，避免"静默重排"）：

* ``image`` 数组形状 ``(Z, Y, X)``，``seg`` 与影像同形状；
* ``spacing`` = ``(sz, sy, sx)``，单位 mm；
* ``origin`` / ``direction`` 原样保存 SimpleITK 的返回值（X, Y, Z 顺序），
  不做任何重排；物理坐标换算由使用方按此约定处理。
"""

from __future__ import annotations

import os
import warnings as _warnings
from typing import Iterable

import numpy as np

from . import nifti
from .case_model import LABEL_SCHEME, LABELS, CaseModel, element_key, label_name

SEG_SUFFIX = "_seg.nii.gz"
CHANNEL_SUFFIX = "_0000.nii.gz"


def _sitk():
    """仅保留给需要显式 SimpleITK 的调用方（读写走 :mod:`oral_segmentation.nifti`）。"""
    try:
        import SimpleITK as sitk  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - 环境缺依赖时的明确提示
        raise RuntimeError(
            "需要 SimpleITK：请先 pip install -r requirements.txt"
        ) from exc
    return sitk


# --------------------------------------------------------------------------
# 读取
# --------------------------------------------------------------------------


def read_nifti(path: str) -> dict:
    """读取单个 NIfTI 文件，返回数组与几何信息。

    实际后端（nibabel 优先、SimpleITK 回退）与"中文路径"处理都在
    :mod:`oral_segmentation.nifti` 里；这里只做转发，保持 P1 的对外签名稳定。

    返回字典键：``array``(Z,Y,X) / ``spacing``(sz,sy,sx) / ``origin`` /
    ``direction`` / ``affine`` / ``meta`` / ``dtype``。
    """
    return nifti.read_nifti(path)


def derive_case_id(path: str) -> str:
    """从文件名推导 ASCII 病例代号（``case001_0000.nii.gz`` → ``case001``）。"""
    name = os.path.basename(path)
    for suffix in (CHANNEL_SUFFIX, SEG_SUFFIX, ".nii.gz", ".nii"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    if not name.isascii():
        raise ValueError(
            f"病例代号必须为 ASCII（接口文档 §4）：{name!r}。"
            "请把文件重命名为 case001_0000.nii.gz 这类形式，"
            "或在调用时显式传入 case_id。"
        )
    return name


def find_case_files(case_dir: str, case_id: str | None = None) -> dict:
    """在病例目录里找影像与标签文件（遵循接口文档 §4 的命名约定）。"""
    if not os.path.isdir(case_dir):
        raise NotADirectoryError(f"病例目录不存在：{case_dir}")

    def _ordered(names: Iterable[str]) -> list[str]:
        return sorted(names)

    nifti = [
        entry
        for entry in _ordered(os.listdir(case_dir))
        if entry.lower().endswith((".nii.gz", ".nii"))
    ]
    image_path = seg_path = None

    if case_id:
        candidate = os.path.join(case_dir, f"{case_id}{CHANNEL_SUFFIX}")
        if os.path.isfile(candidate):
            image_path = candidate
        candidate_seg = os.path.join(case_dir, f"{case_id}{SEG_SUFFIX}")
        if os.path.isfile(candidate_seg):
            seg_path = candidate_seg

    if image_path is None:
        for entry in nifti:
            if entry.endswith(CHANNEL_SUFFIX):
                image_path = os.path.join(case_dir, entry)
                break
    if seg_path is None:
        for entry in nifti:
            if entry.endswith(SEG_SUFFIX):
                seg_path = os.path.join(case_dir, entry)
                break
    if image_path is None:
        for entry in nifti:
            if not entry.endswith(SEG_SUFFIX):
                image_path = os.path.join(case_dir, entry)
                break

    return {"image_path": image_path, "seg_path": seg_path, "nifti_files": nifti}


# --------------------------------------------------------------------------
# 组装的 CaseModel
# --------------------------------------------------------------------------


def load_case(
    image_path: str,
    seg_path: str | None = None,
    case_id: str | None = None,
    strict_labels: bool = False,
) -> CaseModel:
    """读取影像（可选标签）并返回已校验的 :class:`CaseModel`。"""
    case_id = case_id or derive_case_id(image_path)
    image_info = read_nifti(image_path)

    seg_array = None
    seg_meta: dict = {}
    if seg_path:
        seg_info = read_nifti(seg_path)
        values = np.asarray(seg_info["array"])
        if not np.allclose(values, np.round(values)):
            _warnings.warn(f"标签含非整数值，已四舍五入：{seg_path}", stacklevel=2)
        seg_array = np.round(values).astype(np.uint8)
        seg_meta = {
            "seg_source_path": os.path.abspath(seg_path),
            "labels": sorted(int(v) for v in np.unique(seg_array)),
        }

    meta = dict(image_info["meta"])
    meta.update(seg_meta)
    meta["label_scheme"] = LABEL_SCHEME
    meta["loader"] = "P1-lite（原型内最小实现；DICOM 序列与设备重传未实现）"

    case = CaseModel(
        case_id=case_id,
        image=image_info["array"],
        spacing=image_info["spacing"],
        origin=image_info["origin"],
        direction=image_info["direction"],
        seg=seg_array,
        meta=meta,
        paths={
            "input": os.path.abspath(image_path),
            "seg_input": os.path.abspath(seg_path) if seg_path else None,
        },
    )
    warnings = case.validate(strict_labels=strict_labels)
    meta["warnings"] = warnings
    return case


def load_case_dir(
    case_dir: str,
    case_id: str | None = None,
    strict_labels: bool = False,
) -> CaseModel:
    """按病例目录加载（影像必需、标签可选）。"""
    files = find_case_files(case_dir, case_id)
    if not files["image_path"]:
        raise FileNotFoundError(
            f"病例目录里没有 NIfTI 影像：{case_dir}（期望 {case_id or 'caseXXX'}_0000.nii.gz）"
        )
    if not files["seg_path"]:
        _warnings.warn(
            f"病例目录里没有分割标签（{case_dir}）：只能浏览影像，"
            "元素树/网格/导出不可用",
            stacklevel=2,
        )
    return load_case(files["image_path"], files["seg_path"], case_id, strict_labels)


def known_label_set() -> set[int]:
    """当前 v2 基线已知的规范标签值集合（背景 0 + 32 牙位 + 4 个非牙结构）。"""
    return set(LABELS)


def describe_labels(seg: np.ndarray) -> list[dict]:
    """列出分割里出现的元素（供元素树/自检使用）。"""
    return [
        {
            "label": int(value),
            "key": element_key(value),
            "name": label_name(int(value)),
            "voxels": int(np.count_nonzero(seg == value)),
        }
        for value in np.unique(seg)
        if int(value) != 0
    ]
