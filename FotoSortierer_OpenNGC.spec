# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

datas = [
    (r'tools\astap', r'tools\astap'),
    (r'OpenNGC\OpenNGC-master\database_files', r'OpenNGC\OpenNGC-master\database_files'),
    (r'OpenNGC\OpenNGC-master\LICENSES', r'OpenNGC\OpenNGC-master\LICENSES'),
    (r'OpenNGC\OpenNGC-master\README.md', r'OpenNGC\OpenNGC-master'),
    (r'OpenNGC\OpenNGC-master\AUTHORS', r'OpenNGC\OpenNGC-master'),
    (r'OpenNGC\OpenNGC-master\NGC_guide.txt', r'OpenNGC\OpenNGC-master'),
    ('Hinweise_OpenNGC.txt', '.'),
]
binaries = []
hiddenimports = []
for paket in ('transformers', 'pillow_heif'):
    paket_datas, paket_binaries, paket_hiddenimports = collect_all(paket)
    datas += paket_datas
    binaries += paket_binaries
    hiddenimports += paket_hiddenimports

a = Analysis(
    ['fotos_auto_gruppieren.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name='FotoSortierer_OpenNGC',
    debug=False, bootloader_ignore_signals=False, strip=False, upx=True,
    console=False, disable_windowed_traceback=False, argv_emulation=False,
    target_arch=None, codesign_identity=None, entitlements_file=None,
)
coll = COLLECT(
    exe, a.binaries, a.datas, strip=False, upx=True, upx_exclude=[],
    name='FotoSortierer_OpenNGC',
)
