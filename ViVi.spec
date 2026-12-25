# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path
import sqlite_vec
from PyInstaller.utils.hooks import collect_dynamic_libs


torchvision_binaries = collect_dynamic_libs(
    'torchvision', search_patterns=['*.dll', '*.pyd']
)
sqlite_vec_extension = Path(sqlite_vec.__file__).with_name('vec0.dll')

a = Analysis(
    ['src/ui/app.py'],
    pathex=['src', 'src/ui'],
    binaries=torchvision_binaries + [(str(sqlite_vec_extension), 'sqlite_vec')],
    datas=[('src/vivi', 'src/vivi'), ('src/assets/icons', 'src/assets/icons')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='ViVi',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    contents_directory='.',
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='ViVi',
)
