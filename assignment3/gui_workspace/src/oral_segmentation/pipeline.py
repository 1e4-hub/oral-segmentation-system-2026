"""后端串联：GUI 的统一入口 ``run(case_dir) -> CaseModel``。

对应接口文档 §3 的 pipeline 约定：对外唯一入口是 ``run(case_dir)``，
错误要记录并反馈给 GUI。原型当前的实现边界（接口基线 v2）：

* **已接入**：读取已分割好的规范 36 类 ``{case_id}_seg.nii.gz``（32 个 FDI
  逐牙标签 + 上颌骨/下颌骨/左右牙槽管），并做导入校验与客观测量；
  旧版 coarse 0–5 与 v2 数值重叠但语义不同，必须经显式转换/重新预测后才能载入；
* **未接入**：P3 推理封装（李霁早）与 P2 预处理。缺标签时**明确报错**，
  而不是给空数组装作成功（接口文档 §1 的硬要求）。
"""

from __future__ import annotations

import os

from . import loader as loader_module
from .case_model import CaseModel
from .metrics import compute_metrics
from .session import CaseSession


class PipelineUnavailable(RuntimeError):
    """链路缺环时抛出（附带可读的下一步指引）。"""


def run(
    case_dir: str,
    case_id: str | None = None,
    strict_labels: bool = False,
    require_seg: bool = True,
    compute_metrics_now: bool = True,
) -> CaseModel:
    """病例目录 → 已校验的 :class:`CaseModel`（接口文档约定的唯一入口）。"""
    if not os.path.isdir(case_dir):
        raise PipelineUnavailable(f"病例目录不存在：{case_dir}")

    files = loader_module.find_case_files(case_dir, case_id)
    if not files["image_path"]:
        raise PipelineUnavailable(
            f"目录里没有 NIfTI 影像（期望 {case_id or 'caseXXX'}_0000.nii.gz）：{case_dir}"
        )
    if require_seg and not files["seg_path"]:
        raise PipelineUnavailable(
            "该病例还没有分割结果，无法进入三视图/3D 展示：\n"
            f"  目录：{case_dir}\n"
            "  期望文件：{case_id}_seg.nii.gz\n"
            "  推理封装（P3，李霁早）尚未接入本原型，请先放入规范 36 类（0–36）的 seg 文件，"
            "或改用 --demo 载入合成演示数据。"
        )
    return open_files(
        files["image_path"],
        files["seg_path"],
        case_id=case_id,
        strict_labels=strict_labels,
        compute_metrics_now=compute_metrics_now,
    )


def open_files(
    image_path: str,
    seg_path: str | None = None,
    case_id: str | None = None,
    strict_labels: bool = False,
    compute_metrics_now: bool = True,
) -> CaseModel:
    """显式给出影像/标签文件时的入口（"打开影像与标签"用）。"""
    if not seg_path:
        import warnings

        warnings.warn(
            "没有提供分割标签：只能浏览影像，元素树/网格/导出不可用",
            stacklevel=2,
        )
    case = loader_module.load_case(
        image_path, seg_path=seg_path, case_id=case_id, strict_labels=strict_labels
    )
    if compute_metrics_now and case.has_seg:
        case.metrics = compute_metrics(case)
    return case


def load_demo_case(case_id: str = "demo001", with_metrics: bool = True) -> CaseModel:
    """载入合成演示病例（不读任何真实患者数据）。"""
    from .synthetic import make_synthetic_case

    return make_synthetic_case(case_id=case_id, with_metrics=with_metrics)


def build_session(case: CaseModel, undo_limit: int = 50, max_triangles: int = 1_500_000) -> CaseSession:
    """把病例包成 GUI 会话对象。"""
    return CaseSession(case, undo_limit=undo_limit, max_triangles=max_triangles)
