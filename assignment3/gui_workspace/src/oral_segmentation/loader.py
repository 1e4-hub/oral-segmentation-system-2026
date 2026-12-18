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
import shutil
import warnings as _warnings
from typing import Iterable

import numpy as np

from . import nifti
from .case_model import (
    LABEL_SCHEME,
    LABELS,
    CaseModel,
    element_key,
    label_name,
    looks_like_ct_intensity,
)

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
    # 同时识别 Windows 与 POSIX 分隔符：Linux 上 os.path.basename 不把反斜杠当分隔符
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1]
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

    kind = "nifti" if image_path else ("dicom" if find_dicom_files(case_dir) else None)
    return {
        "image_path": image_path,
        "seg_path": seg_path,
        "nifti_files": nifti,
        "kind": kind,
        "dicom_files": find_dicom_files(case_dir) if kind == "dicom" else [],
    }


# --------------------------------------------------------------------------
# DICOM 序列（P1 的可选输入；验收要求以 NIfTI 为主）
# --------------------------------------------------------------------------

DICOM_SUFFIXES = (".dcm", ".dicom", ".ima", ".nrrd")


def is_dicom_file(path: str) -> bool:
    """按文件头判断是否 DICOM（偏移 128 处的 ``DICM`` 魔数）。"""
    try:
        with open(path, "rb") as handle:
            head = handle.read(132)
    except OSError:
        return False
    return len(head) >= 132 and head[128:132] == b"DICM"


def find_dicom_files(directory: str) -> list[str]:
    """列出目录下的 DICOM 文件（含无扩展名但带头部魔数的文件）。"""
    if not os.path.isdir(directory):
        return []
    found: list[str] = []
    for entry in sorted(os.listdir(directory)):
        full = os.path.join(directory, entry)
        if not os.path.isfile(full):
            continue
        lowered = entry.lower()
        if lowered.endswith(DICOM_SUFFIXES) or is_dicom_file(full):
            found.append(full)
    return found


def read_dicom_series(directory: str, series_index: int = 0) -> dict:
    """读取 DICOM 序列，返回与 :func:`read_nifti` 同构的字典。

    路径含非 ASCII 字符时，先把序列复制到 ASCII 临时目录再交给 SimpleITK
    （ITK 的 DICOM IO 在 Windows 上同样受窄字符路径限制）。
    """
    if not os.path.isdir(directory):
        raise NotADirectoryError(f"DICOM 目录不存在：{directory}")
    sitk = _sitk()

    staged_dir = None
    read_dir = directory
    if not os.path.abspath(directory).isascii():
        root = nifti._ascii_temp_dir()
        if root is None:
            raise RuntimeError(
                "路径含非 ASCII 字符，SimpleITK 的 DICOM 读取在 Windows 上打不开这类目录。\n"
                "解决办法（任选其一）：把序列复制到 ASCII 路径；或设置环境变量 "
                "ORAL_SEG_ASCII_TMPDIR 指向一个 ASCII 临时目录。\n"
                f"当前目录：{directory}"
            )
        staged_dir = nifti._make_temp_dir(root)
        for index, source in enumerate(find_dicom_files(directory)):
            shutil.copyfile(source, os.path.join(staged_dir, f"slice_{index:05d}.dcm"))
        read_dir = staged_dir

    try:
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(read_dir)
        if not series_ids:
            raise ValueError(f"目录里没有可读的 DICOM 序列：{directory}")
        if series_index >= len(series_ids):
            raise IndexError(
                f"该目录有 {len(series_ids)} 个序列，请求的是第 {series_index} 个：{directory}"
            )
        series_id = series_ids[series_index]
        names = reader.GetGDCMSeriesFileNames(read_dir, series_id)
        if not names:
            raise ValueError(f"DICOM 序列为空：{directory}（series {series_id}）")
        reader.SetFileNames(names)
        image = reader.Execute()
    finally:
        if staged_dir:
            shutil.rmtree(staged_dir, ignore_errors=True)

    array = _clean_dicom_array(sitk.GetArrayFromImage(image), directory)
    spacing_xyz = tuple(float(v) for v in image.GetSpacing())
    if any(v <= 0 for v in spacing_xyz):
        raise ValueError(f"DICOM spacing 非法：{spacing_xyz}（{directory}）")
    spacing = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    origin = tuple(float(v) for v in image.GetOrigin())
    direction = tuple(float(v) for v in image.GetDirection())
    affine = nifti.affine_from_geometry(spacing, origin, direction)
    return {
        "array": np.asarray(array, dtype=np.float32),
        "spacing": spacing,
        "origin": origin,
        "direction": direction,
        "affine": affine,
        "dtype": str(np.asarray(array).dtype),
        "meta": {
            "source_path": os.path.abspath(directory),
            "kind": "dicom",
            "backend": "simpleitk",
            "series_id": series_id,
            "slice_count": int(len(names)),
            "axis_order": "Z,Y,X",
            "spacing_order": "sz,sy,sx",
        },
    }


def _clean_dicom_array(array: np.ndarray, source: str) -> np.ndarray:
    if array.ndim == 4 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 3:
        raise ValueError(f"仅支持三维 DICOM 序列，读到的形状为 {array.shape}（{source}）")
    if array.size == 0:
        raise ValueError(f"DICOM 序列为空：{source}")
    return array


def load_dicom_dir(
    directory: str,
    case_id: str | None = None,
    series_index: int = 0,
    seg_path: str | None = None,
    strict_labels: bool = False,
) -> CaseModel:
    """读取 DICOM 序列并组装 CaseModel（DICOM 一般没有分割标签）。"""
    case_id = case_id or derive_case_id(directory.rstrip("\\/") + "_0000")
    info = read_dicom_series(directory, series_index=series_index)
    seg_array = None
    seg_meta: dict = {}
    if seg_path:
        seg_info = read_nifti(seg_path)
        seg_array = np.round(np.asarray(seg_info["array"])).astype(np.uint8)
        seg_meta = {"seg_source_path": os.path.abspath(seg_path)}

    meta = dict(info["meta"])
    meta.update(seg_meta)
    meta["intensity"] = _intensity_stats(info["array"])
    meta["loader"] = "P1：DICOM 序列（SimpleITK ImageSeriesReader）"
    case = CaseModel(
        case_id=case_id,
        image=info["array"],
        spacing=info["spacing"],
        origin=info["origin"],
        direction=info["direction"],
        seg=seg_array,
        meta=meta,
        paths={"input": os.path.abspath(directory), "seg_input": os.path.abspath(seg_path) if seg_path else None},
    )
    case.meta["warnings"] = case.validate(strict_labels=strict_labels)
    return case


def _intensity_stats(array: np.ndarray) -> dict:
    sample = array[::2, ::2, ::2] if array.size > 2_000_000 else array
    return {
        "p01": float(np.percentile(sample, 1)),
        "p50": float(np.percentile(sample, 50)),
        "p99": float(np.percentile(sample, 99)),
        "min": float(np.min(sample)),
        "max": float(np.max(sample)),
    }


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
    meta["loader"] = (
        "P1 影像导入适配（NIfTI 单文件/目录、DICOM 序列可选、基本信息与完整性校验；"
        "设备重传属设计保留）"
    )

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
    series_index: int = 0,
) -> CaseModel:
    """按病例目录加载：优先 NIfTI，其次 DICOM 序列（影像必需、标签可选）。"""
    files = find_case_files(case_dir, case_id)
    if files["kind"] == "dicom":
        return load_dicom_dir(
            case_dir,
            case_id=case_id,
            series_index=series_index,
            seg_path=files.get("seg_path"),
            strict_labels=strict_labels,
        )
    if not files["image_path"]:
        dicom_note = ""
        if files["dicom_files"]:
            dicom_note = f"（该目录有 {len(files['dicom_files'])} 个 DICOM 文件，但未能识别为序列）"
        raise FileNotFoundError(
            f"病例目录里既没有 NIfTI 影像、也没有可读的 DICOM 序列：{case_dir}"
            f"（期望 {case_id or 'caseXXX'}_0000.nii.gz）{dicom_note}"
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


def case_info(case: CaseModel) -> dict:
    """P1 验收要求的"基本信息"：尺寸 / 间距 / HU 范围 / 元素 / 来源。

    HU 范围来自影像强度统计（``meta["intensity"]``）；是否像 CT 由参考范围判断，
    避免把已归一化的数据当 HU 解读。
    """
    intensity = dict(case.meta.get("intensity") or {})
    spacing = tuple(float(v) for v in case.spacing)
    extent = {
        axis: round(float(case.shape[i] * spacing[i]), 3)
        for i, axis in enumerate(("z", "y", "x"))
    }
    looks_like_ct = looks_like_ct_intensity(intensity.get("min"), intensity.get("max"))
    return {
        "case_id": case.case_id,
        "kind": case.meta.get("kind", "nifti"),
        "backend": case.meta.get("backend", "nibabel"),
        "source": case.paths.get("input"),
        "shape_zyx": list(case.shape),
        "voxels": case.n_voxels,
        "spacing_mm": list(spacing),
        "extent_mm": extent,
        "origin_mm": [float(v) for v in (case.origin or (0.0, 0.0, 0.0))],
        "direction_identity": bool(case.meta.get("direction_identity", np.allclose(
            np.asarray(case.direction or np.eye(3).ravel(), dtype=float).reshape(3, 3), np.eye(3)
        ))),
        "hu_range": {
            "min": intensity.get("min"),
            "max": intensity.get("max"),
            "p01": intensity.get("p01"),
            "p50": intensity.get("p50"),
            "p99": intensity.get("p99"),
            "looks_like_ct": bool(looks_like_ct),
        },
        "has_seg": case.has_seg,
        "elements": [
            {"label": int(v), "key": element_key(v), "name": LABELS.get(int(v), f"细类 {int(v)}"),
             "voxels": int(np.count_nonzero(case.seg == v))}
            for v in case.element_values()
        ],
        "warnings": list(case.meta.get("warnings") or []),
        "files": dict(case.paths or {}),
    }


def format_info_lines(info: dict) -> list[tuple[str, str]]:
    """把基本信息压成"项目 / 数值"两列，供 CLI 与界面展示。"""
    hu = info.get("hu_range", {})
    rows = [
        ("病例代号", str(info["case_id"])),
        ("来源类型", f"{info['kind']}（{info['backend']}）"),
        ("来源路径", str(info.get("source") or "—")),
        ("尺寸 (Z,Y,X)", ", ".join(str(v) for v in info["shape_zyx"])),
        ("体素数", f"{info['voxels']:,}"),
        ("体素间距 mm", ", ".join(f"{v:.3f}" for v in info["spacing_mm"])),
        ("物理尺寸 mm", ", ".join(f"{k}={v}" for k, v in info["extent_mm"].items())),
        (
            "HU 范围",
            f"min={hu.get('min')} max={hu.get('max')} p1={hu.get('p01')} "
            f"p50={hu.get('p50')} p99={hu.get('p99')}（看起来像 CT："
            f"{'是' if hu.get('looks_like_ct') else '否'}）"
        ),
        ("方向矩阵为单位阵", "是" if info["direction_identity"] else "否（三视图按轴对齐渲染）"),
        ("分割标签", "有" if info["has_seg"] else "无（只能浏览影像）"),
    ]
    if info["elements"]:
        rows.append(
            (
                "元素",
                "；".join(
                    f"{item['name']}({item['key']}) {item['voxels']:,} 体素" for item in info["elements"]
                ),
            )
        )
    for warning in info.get("warnings", []):
        rows.append(("提示", warning))
    return rows
