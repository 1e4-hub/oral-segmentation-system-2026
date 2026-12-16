"""应用服务层的异步包装（QThread + 信号槽）。

CDR 文档 §六 要求"导入/预处理/推理全部异步，界面永不卡死，进度回调可取消"。
本模块提供最小可用的 :class:`FunctionWorker`：把一个普通函数放到线程里跑，
用信号回传进度/结果/错误；重活（载入病例、重算网格、导出）都走它。
"""

from __future__ import annotations

import traceback
from typing import Any, Callable

from PySide6 import QtCore


class WorkerCancelled(RuntimeError):
    """任务在进度回调处发现取消请求时抛出，用于尽快停止长任务。"""


class FunctionWorker(QtCore.QThread):
    """在线程里执行 ``fn``，通过信号回传结果。"""

    progressed = QtCore.Signal(int, str)  # 0–100, 文本
    completed = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    #: 用户主动取消：与"失败"分开，避免取消也弹出错误框
    cancelled = QtCore.Signal(str)

    def __init__(self, fn: Callable[..., Any], *args, parent=None, **kwargs) -> None:
        super().__init__(parent)
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._cancel_requested = False

    # -- 进度回调 -------------------------------------------------------
    def report(self, percent: int, message: str = "") -> None:
        """进度回调；如果已经请求取消就抛 :class:`WorkerCancelled` 让任务尽快退出。"""
        if self._cancel_requested:
            raise WorkerCancelled("任务已取消")
        self.progressed.emit(int(percent), str(message))

    def cancel(self) -> None:
        self._cancel_requested = True

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested

    def _accepts_progress(self) -> bool:
        try:
            import inspect

            return "progress" in inspect.signature(self._fn).parameters
        except (TypeError, ValueError):
            return False

    # -- 执行 -----------------------------------------------------------
    def run(self) -> None:  # noqa: D102 (QThread 钩子)
        try:
            if self._accepts_progress():
                result = self._fn(*self._args, progress=self.report, **self._kwargs)
            else:
                result = self._fn(*self._args, **self._kwargs)
        except WorkerCancelled:
            self.cancelled.emit("操作已取消（未写入任何结果）")
            return
        except Exception as exc:  # 错误必须回传成可读文本，而不是静默
            self.failed.emit(f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}")
            return
        if self._cancel_requested:
            self.cancelled.emit("操作已取消（未写入任何结果）")
            return
        self.completed.emit(result)


def run_async(fn: Callable[..., Any], *args, on_progress=None, on_result=None, on_error=None, parent=None, **kwargs) -> FunctionWorker:
    """便捷封装：创建 worker、接好信号并启动。"""
    worker = FunctionWorker(fn, *args, parent=parent, **kwargs)
    if on_progress is not None:
        worker.progressed.connect(on_progress)
    if on_result is not None:
        worker.completed.connect(on_result)
    if on_error is not None:
        worker.failed.connect(on_error)
    worker.start()
    return worker
