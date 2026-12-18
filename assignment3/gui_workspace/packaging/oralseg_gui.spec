# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir spec：OralSeg.exe（GUI，windowed）。

权重、独立推理运行时和交付清单由 packaging/build_release.ps1 在 PyInstaller 之后装配。
"""

from pathlib import Path

spec_dir = Path(SPECPATH).resolve()
gui_root = spec_dir.parent

datas = [
    (str(gui_root / "config" / "preprocess.json"), "config"),
    (str(gui_root / "trainers" / "nnUNetTrainer_ClassBalancedTooth.py"), "trainers"),
]

hiddenimports = [
    "oral_segmentation.ui.app",
    "oral_segmentation.ui.main_window",
    "oral_segmentation.inference",
    "oral_segmentation.version",
    "oral_segmentation.resources",
]

a = Analysis(
    [str(gui_root / "run_gui.py")],
    pathex=[str(gui_root / "src")],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest", "_pytest", "torch", "torchvision", "nnunetv2", "IPython", "jupyter",
        "tkinter", "PyQt5", "PyQt6",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OralSeg",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    contents_directory="_internal",
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    a.zipfiles,
    a.dependencies,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="OralSeg",
)
