"""NIfTI 读写后端（P1 / P6 / 合成数据共用）。

为什么要两个后端
----------------
仓库目录与仓库内的相对路径已统一为 ASCII；但用户把病例放在中文目录、或把仓库
检出到含中文的父目录时，绝对路径仍可能非 ASCII。实测（Windows + SimpleITK 2.5.8）：
SimpleITK 的 NIfTI 引擎（ITK 内嵌的 nifti 库）用窄字符路径打开文件，
**非 ASCII 路径会直接读写失败**，而 nibabel 走 Python 的文件 API，Unicode 路径正常。
因此这里**优先用 nibabel**（nnU-Net 生态本身也依赖它），仅在 nibabel 缺失时回退
SimpleITK；实际使用的后端写在 ``meta["backend"]`` 里，便于排查。
建议仍把仓库检出到全 ASCII 路径（如 ``D:/oral-segmentation-system-2026``），
并尽量使用 ``assignment3/gui_workspace``、``D:/nnunet_tf2`` 等 ASCII 路径。

若只有 SimpleITK 且路径非 ASCII，则退化为"复制到 ASCII 临时目录再读写"，
并要求 ``ORAL_SEG_ASCII_TMPDIR`` 或系统临时目录可用；否则给出明确报错，
不静默失败。

轴序与几何约定（与接口文档一致）
--------------------------------
* 对外数组一律 ``(Z, Y, X)``；
* ``spacing`` = ``(sz, sy, sx)``，单位 mm；
* ``origin`` = 仿射矩阵的平移列（X, Y, Z 顺序）；
* ``direction`` = 仿射旋转部分按列归一化后展开（9 个数、行优先），与 SimpleITK
  的 ``GetDirection()`` 同构；
* ``affine`` = 4×4 仿射矩阵：写回标签时原样使用，保证几何信息不被静默丢弃或重排。
"""

from __future__ import annotations

import os
import shutil
import tempfile

import numpy as np

UNIT_MM = "mm"


# --------------------------------------------------------------------------
# 后端选择
# --------------------------------------------------------------------------


def available_backend() -> str:
    """返回实际可用的后端：``nibabel`` / ``simpleitk`` / ``none``。"""
    try:
        import nibabel  # noqa: F401

        return "nibabel"
    except ImportError:
        pass
    try:
        import SimpleITK  # noqa: F401

        return "simpleitk"
    except ImportError:
        return "none"


def _require_backend() -> str:
    backend = available_backend()
    if backend == "none":
        raise RuntimeError(
            "读取/写出 NIfTI 需要 nibabel 或 SimpleITK："
            "请先 pip install -r requirements.txt"
        )
    return backend


def _ascii_temp_dir() -> str | None:
    """找一个 ASCII 路径的临时目录（仅 SimpleITK 回退路径需要）。"""
    candidates = (
        os.environ.get("ORAL_SEG_ASCII_TMPDIR"),
        os.environ.get("TEMP"),
        os.environ.get("TMP"),
        tempfile.gettempdir(),
    )
    for candidate in candidates:
        if candidate and str(candidate).isascii() and os.path.isdir(candidate):
            return str(candidate)
    return None


def _make_temp_dir(root: str) -> str:
    """在 ``root`` 下建一个**确认可写**的临时目录。

    某些受限环境里 ``tempfile.mkdtemp`` 建出来的目录反而不可写/不可删
    （沙箱实测），因此建完做一次写探测，失败就退回 ``os.makedirs`` 唯一目录名。
    """
    import uuid

    try:
        candidate = tempfile.mkdtemp(prefix="oral_seg_", dir=root)
        probe = os.path.join(candidate, ".write_probe")
        with open(probe, "w", encoding="utf-8") as handle:
            handle.write("ok")
        os.remove(probe)
        return candidate
    except Exception:
        pass
    fallback = os.path.join(root, f"oral_seg_{uuid.uuid4().hex[:10]}")
    os.makedirs(fallback, exist_ok=True)
    return fallback


def _ascii_temp_copy(source: str) -> tuple[str, str] | None:
    """把文件复制到 ASCII 临时路径，返回 (临时文件, 临时目录)。

    临时文件名固定为 ``volume.nii.gz``：**原文件名可能含非 ASCII 字符**，
    照搬过去仍会让 SimpleITK 失败。
    """
    root = _ascii_temp_dir()
    if root is None:
        return None
    temp_dir = _make_temp_dir(root)
    try:
        name = "volume" + (".nii.gz" if source.lower().endswith(".gz") else ".nii")
        target = os.path.join(temp_dir, name)
        shutil.copyfile(source, target)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return target, temp_dir


# --------------------------------------------------------------------------
# 几何换算
# --------------------------------------------------------------------------


def affine_from_geometry(spacing: tuple, origin: tuple | None, direction) -> np.ndarray:
    """由 ``spacing=(sz,sy,sx)`` / ``origin`` / ``direction`` 组装 4×4 仿射矩阵。"""
    spacing = tuple(float(v) for v in spacing)
    origin = tuple(float(v) for v in (origin or (0.0, 0.0, 0.0)))
    if direction is None:
        rot = np.eye(3)
    else:
        rot = np.asarray(direction, dtype=float).reshape(3, 3)
    spacing_xyz = np.array([spacing[2], spacing[1], spacing[0]], dtype=float)
    affine = np.eye(4)
    affine[:3, :3] = rot * spacing_xyz[None, :]
    affine[:3, 3] = origin
    return affine


def direction_from_affine(affine: np.ndarray, zooms: tuple) -> tuple[float, ...]:
    """仿射矩阵 → 与 SimpleITK 同构的方向矩阵（按列归一化后行优先展开）。"""
    rot = np.array(np.asarray(affine, dtype=float)[:3, :3], copy=True)
    scale = np.array([float(v) for v in zooms], dtype=float)
    scale[scale == 0] = 1.0
    rot = rot / scale[None, :]
    return tuple(float(v) for v in rot.ravel())


def geometry_from_affine(affine: np.ndarray, zooms: tuple) -> tuple[tuple, tuple, tuple]:
    """仿射矩阵 + 体素尺寸 → ``(spacing(sz,sy,sx), origin, direction)``。"""
    affine = np.asarray(affine, dtype=float)
    zooms = np.array([float(v) for v in zooms], dtype=float)
    spacing_xyz = np.abs(zooms)
    if np.any(spacing_xyz <= 0):
        raise ValueError(f"体素尺寸非法（必须为正数）：{zooms}")
    spacing = (float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0]))
    origin = tuple(float(v) for v in affine[:3, 3])
    direction = direction_from_affine(affine, spacing_xyz)
    return spacing, origin, direction


def case_affine(case) -> np.ndarray:
    """取病例的仿射矩阵：优先 ``meta["affine"]``，否则由几何字段重建。"""
    stored = (case.meta or {}).get("affine")
    if stored is not None:
        return np.asarray(stored, dtype=float).reshape(4, 4)
    return affine_from_geometry(case.spacing, case.origin, case.direction)


# --------------------------------------------------------------------------
# 读
# --------------------------------------------------------------------------


def read_nifti(path: str) -> dict:
    """读取 NIfTI，返回统一结构的字典（见模块文档）。"""
    if not path:
        raise FileNotFoundError("影像路径为空")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"影像文件不存在：{path}")
    if os.path.getsize(path) == 0:
        raise ValueError(f"影像文件为空（0 字节）：{path}")

    backend = _require_backend()
    try:
        if backend == "nibabel":
            info = _read_nibabel(path)
        else:
            info = _read_simpleitk(path)
    except Exception as exc:
        # 坏文件必须给出可读报错（含路径与底层原因），而不是让底层异常裸奔
        raise ValueError(
            f"无法读取影像文件（可能已损坏、被截断或不是 NIfTI/DICOM）：{path}\n"
            f"底层错误：{type(exc).__name__}: {exc}"
        ) from exc

    array = np.asarray(info["array"], dtype=np.float32)
    finite = np.isfinite(array)
    n_nonfinite = int(array.size - np.count_nonzero(finite))
    if n_nonfinite:
        import warnings

        warnings.warn(
            f"{path} 含 {n_nonfinite} 个非有限值，已按最小值填充", stacklevel=2
        )
        array = np.where(finite, array, np.nanmin(array[finite]) if np.any(finite) else 0.0)

    if array.size == 0:
        raise ValueError(f"体数据为空：{path}")

    sample = array[::2, ::2, ::2] if array.size > 2_000_000 else array
    intensity = {
        "p01": float(np.percentile(sample, 1)),
        "p50": float(np.percentile(sample, 50)),
        "p99": float(np.percentile(sample, 99)),
        "min": float(np.min(sample)),
        "max": float(np.max(sample)),
    }

    size_zyx = [int(v) for v in array.shape]
    meta = {
        "source_path": os.path.abspath(path),
        "path_is_ascii": bool(os.path.abspath(path).isascii()),
        "backend": backend,
        "axis_order": "Z,Y,X",
        "spacing_order": "sz,sy,sx",
        "geometry_order": "affine（X,Y,Z 世界坐标）",
        "size_zyx": size_zyx,
        "size_xyz": [size_zyx[2], size_zyx[1], size_zyx[0]],
        "spacing_xyz": [float(info["spacing"][2]), float(info["spacing"][1]), float(info["spacing"][0])],
        "dtype": str(info["dtype"]),
        "affine": [[float(v) for v in row] for row in np.asarray(info["affine"], dtype=float)],
        "intensity": intensity,
    }
    return {
        "array": array,
        "spacing": tuple(float(v) for v in info["spacing"]),
        "origin": tuple(float(v) for v in info["origin"]),
        "direction": tuple(float(v) for v in info["direction"]),
        "affine": np.asarray(info["affine"], dtype=float),
        "dtype": str(info["dtype"]),
        "meta": meta,
    }


def _clean_array(data: np.ndarray, path: str, transpose: bool = True) -> np.ndarray:
    """整理后端读到的原始数组。

    ``transpose=True``：nibabel 的轴序是 ``(X, Y, Z)``，需要转成对外的 ``(Z, Y, X)``；
    SimpleITK 的 ``GetArrayFromImage`` **本来就是** ``(Z, Y, X)``，必须传
    ``transpose=False``，否则会再把 Z/X 换一次（实测过这个错）。
    """
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"仅支持三维体数据，读到的数组形状为 {data.shape}（{path}）")
    array = np.asarray(data)
    return array.transpose(2, 1, 0) if transpose else array


def _read_nibabel(path: str) -> dict:
    import nibabel as nib

    image = nib.load(path)
    raw = np.asanyarray(image.dataobj)
    array = _clean_array(raw, path)
    zooms = tuple(float(v) for v in np.asarray(image.header.get_zooms())[:3])
    affine = np.asarray(image.affine, dtype=float)
    spacing, origin, direction = geometry_from_affine(affine, zooms)
    return {
        "array": array,
        "spacing": spacing,
        "origin": origin,
        "direction": direction,
        "affine": affine,
        "dtype": str(raw.dtype),
        "backend": "nibabel",
    }


def _read_simpleitk(path: str) -> dict:
    import SimpleITK as sitk

    cleanup_dir = None
    read_path = path
    if not os.path.abspath(path).isascii():
        staged = _ascii_temp_copy(path)
        if staged is None:
            raise RuntimeError(
                "路径含非 ASCII 字符，而 SimpleITK 的 NIfTI 引擎在 Windows 上打不开这类路径。\n"
                "解决办法（任选其一）：\n"
                "  1) pip install nibabel（推荐，纯 Python I/O）；\n"
                "  2) 设置环境变量 ORAL_SEG_ASCII_TMPDIR 指向一个 ASCII 路径的临时目录。\n"
                f"当前路径：{path}"
            )
        read_path, cleanup_dir = staged

    try:
        image = sitk.ReadImage(read_path)
    finally:
        if cleanup_dir:
            shutil.rmtree(cleanup_dir, ignore_errors=True)

    array = _clean_array(sitk.GetArrayFromImage(image), path, transpose=False)
    spacing_xyz = tuple(float(v) for v in image.GetSpacing())
    if any(v <= 0 for v in spacing_xyz):
        raise ValueError(f"spacing 非法（必须为正数）：{spacing_xyz}（{path}）")
    origin = tuple(float(v) for v in image.GetOrigin())
    direction = tuple(float(v) for v in image.GetDirection())
    spacing = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    affine = affine_from_geometry(spacing, origin, direction)
    return {
        "array": array,
        "spacing": spacing,
        "origin": origin,
        "direction": direction,
        "affine": affine,
        "dtype": str(sitk.GetArrayFromImage(image).dtype),
        "backend": "simpleitk",
    }


# --------------------------------------------------------------------------
# 写
# --------------------------------------------------------------------------


def write_volume(
    path: str,
    array_zyx: np.ndarray,
    affine: np.ndarray | None = None,
    spacing: tuple | None = None,
    origin: tuple | None = None,
    direction=None,
    dtype=np.uint8,
) -> str:
    """把 ``(Z, Y, X)`` 体数据写成 NIfTI（.nii.gz）。

    几何信息优先按 ``affine`` 原样写出（保证与输入同一物理空间）；
    没有 affine 时用 ``spacing`` / ``origin`` / ``direction`` 现组。
    """
    array = np.asarray(array_zyx)
    if array.ndim != 3:
        raise ValueError(f"只能写三维体数据，当前 ndim={array.ndim}")
    if affine is None:
        affine = affine_from_geometry(spacing or (1.0, 1.0, 1.0), origin, direction)
    affine = np.asarray(affine, dtype=float).reshape(4, 4)
    dtype = np.dtype(dtype)

    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)

    backend = _require_backend()
    if backend == "nibabel":
        import nibabel as nib

        data = np.ascontiguousarray(array.astype(dtype)).transpose(2, 1, 0)
        image = nib.Nifti1Image(data, affine)
        image.set_data_dtype(dtype)
        image.header.set_xyzt_units(UNIT_MM)
        nib.save(image, path)
    else:
        import SimpleITK as sitk

        target = path
        cleanup_dir = None
        if not os.path.abspath(path).isascii():
            root = _ascii_temp_dir()
            if root is None:
                raise RuntimeError(
                    "路径含非 ASCII 字符，而 SimpleITK 的 NIfTI 引擎在 Windows 上写不了这类路径；"
                    "请 pip install nibabel，或设置 ORAL_SEG_ASCII_TMPDIR。\n"
                    f"当前路径：{path}"
                )
            cleanup_dir = _make_temp_dir(root)
            name = "volume" + (".nii.gz" if path.lower().endswith(".gz") else ".nii")
            target = os.path.join(cleanup_dir, name)
        zooms = np.linalg.norm(affine[:3, :3], axis=0)
        spacing_geo, origin_geo, direction_geo = geometry_from_affine(affine, zooms)
        image = sitk.GetImageFromArray(np.ascontiguousarray(array.astype(dtype)))
        image.SetSpacing((spacing_geo[2], spacing_geo[1], spacing_geo[0]))
        image.SetOrigin(origin_geo)
        image.SetDirection(direction_geo)
        try:
            sitk.WriteImage(image, target, useCompression=True)
            if target != path:
                shutil.move(target, path)
        finally:
            if cleanup_dir:
                shutil.rmtree(cleanup_dir, ignore_errors=True)

    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise IOError(f"写出 NIfTI 失败：{path}")
    return path
