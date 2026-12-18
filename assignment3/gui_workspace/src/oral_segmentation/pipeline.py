"""后端串联：GUI 的统一入口 ``run(case_dir) -> CaseModel`` 与现有模型预测入口。

对应接口文档 §3 的 pipeline 约定，错误要记录并反馈给 GUI。原型当前边界：

* **已接入**：读取已分割好的规范 36 类 ``{case_id}_seg.nii.gz``（32 个 FDI
  逐牙标签 + 上颌骨/下颌骨/左右牙槽管），并做导入校验与客观测量；
  旧版 coarse 0–5 与 v2 数值重叠但语义不同，必须经显式转换/重新预测后才能载入；
* **P3 现有流程已封装**：:func:`predict_case` 调用 :mod:`oral_segmentation.inference`，
  在外部 nnU-Net 环境中运行已训练的 coarse + fine、执行既定的逐牙主连通域清理与
  规范 36 类组合，最后仍通过 P1 读取规范标签并返回普通 :class:`CaseModel`。
  这是对**既有两模型离线流程**的封装，不是端到端联合训练的新模型；
* **P1/P2 已实现**：DICOM 序列导入、覆盖率判定（FU2.1）、0.30 mm 重采样与
  强度归一化见 :mod:`oral_segmentation.loader` / :mod:`oral_segmentation.preprocess`
  （GUI「文件 → 预处理（P2…）」、CLI ``scripts/preprocess_case.py`` / ``inspect_case.py``）。
  注意：P3（:func:`predict_case`）仍把**原始强度**的单个 ``.nii.gz`` 交给 nnU-Net
  内部预处理，**不要喂 P2 的 ``*_norm`` 产物**，否则会双重归一化。
  缺标签时 ``run`` 仍**明确报错**，而不是给空数组装作成功（接口文档 §1 的硬要求）。
"""

from __future__ import annotations

import os
import time

from . import loader as loader_module
from . import resources
from .case_model import CaseModel
from .metrics import compute_metrics
from .session import CaseSession

PROJECT_ROOT = str(resources.source_root())


class PipelineUnavailable(RuntimeError):
    """链路缺环时抛出（附带可读的下一步指引）。"""


def run(
    case_dir: str,
    case_id: str | None = None,
    strict_labels: bool = False,
    require_seg: bool = True,
    compute_metrics_now: bool = True,
    series_index: int = 0,
) -> CaseModel:
    """病例目录 → 已校验的 :class:`CaseModel`（接口文档约定的唯一入口）。

    支持 NIfTI 病例目录与 DICOM 序列目录。默认 ``require_seg=True``（已有完整
    分割结果的查看/导出场景）；只生成影像、查看原始输入或做 P2/P3 预处理/预测时，
    显式传 ``require_seg=False``。
    """
    if not os.path.isdir(case_dir):
        raise PipelineUnavailable(f"病例目录不存在：{case_dir}")

    files = loader_module.find_case_files(case_dir, case_id)
    if not files["image_path"] and files["kind"] != "dicom":
        raise PipelineUnavailable(
            f"目录里没有可用的 NIfTI 影像或 DICOM 序列"
            f"（NIfTI 期望 {case_id or 'caseXXX'}_0000.nii.gz）：{case_dir}"
        )
    if require_seg and not files["seg_path"]:
        raise PipelineUnavailable(
            "该病例还没有分割结果，无法进入三视图/3D 展示：\n"
            f"  目录：{case_dir}\n"
            "  期望文件：{case_id}_seg.nii.gz\n"
            "  请先放入规范 36 类（0–36）的 seg 文件，或在 GUI「文件 → 用现有模型预测新病例…」"
            "运行已封装的 coarse+fine 流程（先完成运行环境配置），也可改用 --demo 载入合成演示数据。"
        )
    if files["kind"] == "dicom":
        case = loader_module.load_case_dir(
            case_dir,
            case_id=case_id,
            strict_labels=strict_labels,
            series_index=series_index,
        )
        if compute_metrics_now and case.has_seg:
            case.metrics = compute_metrics(case)
        return case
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


def _reserve_prediction_dir(output_root: str, case_id: str) -> str:
    """为 GUI 的新预测保留一个新的空目录，不覆盖已有输出/人工修正。"""
    os.makedirs(output_root, exist_ok=True)
    base = f"{case_id}_prediction"
    candidate = os.path.join(output_root, base)
    if not os.path.exists(candidate):
        os.makedirs(candidate)
        return candidate
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for index in range(1, 1000):
        suffix = stamp if index == 1 else f"{stamp}_{index}"
        candidate = os.path.join(output_root, f"{base}_{suffix}")
        if not os.path.exists(candidate):
            os.makedirs(candidate)
            return candidate
    raise PipelineUnavailable("无法为预测结果分配新的输出目录，请清理 output/predictions 后重试。")


def predict_case(
    image_path: str,
    output_dir: str | None = None,
    output_root: str | None = None,
    case_id: str | None = None,
    predictor=None,
    progress=None,
    overwrite: bool = False,
) -> CaseModel:
    """P3 现有模型封装入口：已脱敏 NIfTI → coarse+fine → 规范 36 类 ``CaseModel``。

    * ``output_dir`` 指定时写入该病例目录（非空目录默认拒绝，除非 ``overwrite=True``）；
      否则在 ``output_root``（默认 ``<GUI_工作区>/output/predictions``）下保留一个新的
      ``{case_id}_prediction[_时间戳]`` 目录，避免覆盖先前结果或人工修正。
    * ``predictor`` 可注入 :class:`oral_segmentation.inference.Unified36Predictor`（测试用）。
    * ``progress(percent, message)`` 可取消：回调抛异常时底层会终止 nnU-Net 子进程并清理暂存。
    * 返回的仍是既有 P1/GUI 的普通 :class:`CaseModel`；输出固定在统一命名空间 0–36，
      所有公开字段/标签语义不变。模型/环境限制记录在 ``meta['prediction']`` 与报告里。
    """
    from .inference import InferenceConfig, Unified36Predictor

    if predictor is None:
        predictor = Unified36Predictor(InferenceConfig.from_env())
    if output_dir is None:
        if output_root is None:
            output_root = str(resources.default_output_root() / "predictions")
        if case_id is None:
            case_id = loader_module.derive_case_id(image_path)
        output_dir = _reserve_prediction_dir(output_root, case_id)
        overwrite = False
    result = predictor.predict(
        image_path, output_dir, case_id=case_id, progress=progress, overwrite=overwrite
    )
    case = open_files(result.image_path, result.seg_path, case_id=result.case_id)
    quality = result.report.get("quality") or {}
    prediction = {
        "source": "existing_coarse_fine_offline",
        "status": result.report.get("status"),
        "flags": list(quality.get("flags") or []),
        "flag_messages": list(quality.get("flag_messages") or []),
        "notes": list(quality.get("notes") or []),
        "output_dir": result.output_dir,
        "report_path": result.report_path,
        "elapsed_seconds": (result.report.get("timings_seconds") or {}).get("total"),
        "models": result.report.get("models"),
    }
    case.meta["data_origin"] = "model_prediction:existing_coarse+fine_offline"
    case.meta["prediction"] = prediction
    # 供界面进一步追溯的产物路径；不改变公共核心字段
    case.paths.update(
        {
            "prediction_case_dir": result.output_dir,
            "prediction_seg": result.seg_path,
            "prediction_report": result.report_path,
            "prediction_raw_coarse": result.coarse_raw_path,
            "prediction_raw_fine": result.fine_raw_path,
        }
    )
    return case
