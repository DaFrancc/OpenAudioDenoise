# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build for the GUI.

    python -m PyInstaller denoise-mic.spec

Produces dist/denoise-mic.exe -- one self-contained file, no Python needed on
the target machine. VB-Audio Virtual Cable is still a separate driver install;
nothing bundled here can substitute for it.

Two things this spec deliberately does by hand rather than trusting hooks to:

* The three native libraries (RNNoise, PortAudio, libsndfile) live in data
  directories beside their packages, not inside them. Listing them explicitly
  means the build does not silently lose audio support if a hook changes.
* `torch` is excluded, so the DeepFilterNet engine is not in the exe. Including
  it would add well over a gigabyte and several seconds of startup to ship an
  engine most users will not select. The two DeepFilterNet slider positions fall
  back to Balanced and say so. Run from source if you want DeepFilterNet.
"""

import importlib.util
from pathlib import Path

PROJECT = Path(SPECPATH)


def package_dir(name):
    """Directory containing an installed package, or None if it is absent."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    return Path(spec.origin).parent


datas = []
binaries = []

# -- RNNoise ---------------------------------------------------------------
# We ship pyrnnoise's prebuilt DLL and load it with ctypes; none of its Python
# code is bundled. rnnoise_engine looks in sys._MEIPASS first when frozen.
rnnoise = package_dir("pyrnnoise")
if rnnoise and (rnnoise / "rnnoise.dll").exists():
    binaries.append((str(rnnoise / "rnnoise.dll"), "."))
else:
    raise SystemExit(
        "pyrnnoise is not installed, so the default engine would be missing "
        "from the build.\n    pip install --no-deps pyrnnoise"
    )

# -- PortAudio (sounddevice) ----------------------------------------------
sd_dir = package_dir("sounddevice")
if sd_dir:
    portaudio = sd_dir / "_sounddevice_data" / "portaudio-binaries"
    for dll in portaudio.glob("*.dll"):
        binaries.append((str(dll), "_sounddevice_data/portaudio-binaries"))

# -- libsndfile (soundfile), optional: enables mp3/flac/ogg on the File tab --
sf_dir = package_dir("soundfile")
if sf_dir:
    for dll in (sf_dir / "_soundfile_data").glob("*.dll"):
        binaries.append((str(dll), "_soundfile_data"))

a = Analysis(
    ["denoise_gui.py"],
    pathex=[str(PROJECT)],
    binaries=binaries,
    datas=datas,
    # The engine registry imports these inside factory functions; list them so
    # the build does not depend on bytecode scanning finding them.
    hiddenimports=[
        "micdenoise.engines.rnnoise_engine",
        "micdenoise.engines.spectral",
        "micdenoise.engines.passthrough",
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        # DeepFilterNet's stack: gigabytes, and unused in the frozen build.
        "torch", "torchaudio", "df", "deepfilternet",
        # pyrnnoise's own dependency chain. We use only its DLL.
        "av", "audiolab",
        # Commonly pulled in by numpy/soundfile metadata, never used here.
        "matplotlib", "scipy", "PIL", "tkinter", "pytest", "IPython",
        "PySide6.QtQml", "PySide6.QtQuick", "PySide6.Qt3DCore",
        "PySide6.QtMultimedia", "PySide6.QtNetwork", "PySide6.QtSql",
        "PySide6.QtTest", "PySide6.QtWebSockets",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="OpenAudioDenoise",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    # UPX is off on purpose: it saves little on Qt and is a common trigger for
    # antivirus false positives on a freshly built, unsigned exe.
    upx=False,
    runtime_tmpdir=None,
    console=False,          # GUI app: no console window behind it
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(PROJECT / "assets" / "icon.ico"),
)
