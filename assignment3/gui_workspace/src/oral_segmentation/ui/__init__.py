"""PySide6 桌面界面包（结果呈现与交互流程）。

模块划分：

* :mod:`~oral_segmentation.ui.slice_view` —— 三视图切片（翻页、标签叠加、画笔修正）
* :mod:`~oral_segmentation.ui.view3d` —— PyVista/VTK 三维网格视图（分元素显隐、剖切）
* :mod:`~oral_segmentation.ui.element_tree` —— 左元素树（显隐、体积、牙位占位）
* :mod:`~oral_segmentation.ui.metrics_panel` —— 底部客观测量与导出面板
* :mod:`~oral_segmentation.ui.workers` —— QThread 异步包装（界面永不卡死）
* :mod:`~oral_segmentation.ui.main_window` —— 主窗口装配
* :mod:`~oral_segmentation.ui.app` —— 应用程序入口
"""
