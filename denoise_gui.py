#!/usr/bin/env python3
"""Launch the graphical front end.

    python denoise_gui.py
    python denoise_gui.py --start     # open with the denoiser already running

--start uses the microphone, output device and quality remembered from the last
session, which is what makes the app usable from a Windows startup shortcut.
See micdenoise/gui/__init__.py for the full option list.

The command-line tool remains at denoise_mic.py; the two share the same engines,
pipeline and offline processing code.

There is also a packaging self-check:

    denoise-mic.exe --check [report.txt]

A windowed build has no console, so a bundled build that cannot find its native
libraries would otherwise fail silently at the moment the user presses Start.
--check loads every engine, enumerates devices and writes the result to a file,
which is how the build is verified after PyInstaller runs.
"""

import sys
from pathlib import Path


def self_check(report_path: str | None = None) -> int:
    """Verify a built app can reach everything it needs. Returns an exit code."""
    import numpy as np

    lines: list[str] = []
    failures = 0

    def record(label: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        if not ok:
            failures += 1
        lines.append(f"[{'ok ' if ok else 'FAIL'}] {label}" + (f": {detail}" if detail else ""))

    frozen = getattr(sys, "frozen", False)
    lines.append(f"frozen: {frozen}")
    if frozen:
        lines.append(f"bundle: {getattr(sys, '_MEIPASS', '?')}")
    lines.append(f"python: {sys.version.split()[0]}")

    try:
        from PySide6 import QtCore
        record("PySide6", True, QtCore.__version__)
    except Exception as exc:
        record("PySide6", False, str(exc))

    # Engines: actually push a frame through, so a DLL that loads but is the
    # wrong build still fails here rather than on the user's first call.
    from micdenoise.engines import REGISTRY, create_engine
    from micdenoise.engines.base import EngineUnavailable

    frame = np.zeros(480, dtype=np.float32)
    for name in REGISTRY:
        if name == "deepfilternet":
            continue   # deliberately excluded from the frozen build
        try:
            with create_engine(name) as engine:
                out = engine.process(frame)
            record(f"engine {name}", len(out) == 480, f"{len(out)} samples out")
        except EngineUnavailable as exc:
            record(f"engine {name}", False, str(exc).splitlines()[0])
        except Exception as exc:
            record(f"engine {name}", False, f"{type(exc).__name__}: {exc}")

    try:
        from micdenoise import devices as dev
        ins = dev.devices_for("input")
        outs = dev.devices_for("output")
        record("portaudio", bool(ins or outs), f"{len(ins)} inputs, {len(outs)} outputs")
        cable = dev.find_cable_output()
        lines.append(f"       VB-Cable: {cable.label() if cable else 'not installed'}")
    except Exception as exc:
        record("portaudio", False, f"{type(exc).__name__}: {exc}")

    from micdenoise import offline
    record("soundfile (mp3/flac/ogg)", offline.have_soundfile(),
           "not bundled; wav only" if not offline.have_soundfile() else "")

    lines.append("")
    lines.append(f"{'FAILED' if failures else 'PASSED'} - {failures} problem(s)")
    text = "\n".join(lines)

    if report_path is None:
        base = Path(sys.executable if frozen else __file__).parent
        report_path = str(base / "denoise-mic-check.txt")
    try:
        Path(report_path).write_text(text, encoding="utf-8")
    except OSError:
        pass
    print(text)
    return 1 if failures else 0


def main(argv: list[str]) -> int:
    args = argv[1:]
    if args and args[0] in ("--check", "-c"):
        return self_check(args[1] if len(args) > 1 else None)

    from micdenoise.gui import main as gui_main
    return gui_main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
