"""PySide6 front end for the denoiser.

The GUI is a client of :mod:`micdenoise.pipeline` and :mod:`micdenoise.offline`
exactly as :mod:`micdenoise.cli` is; it holds no audio logic of its own. Import
of PySide6 is deferred to :func:`main` so that importing this package on a
machine without Qt fails with a usable message rather than a traceback.
"""

from __future__ import annotations


def main(argv: list[str] | None = None) -> int:
    try:
        from .app import main as _main
    except ImportError as exc:  # pragma: no cover - depends on the environment
        import sys

        print(
            f"The GUI needs PySide6, which is not importable here ({exc}).\n"
            "Install it with:\n\n    pip install PySide6-Essentials\n\n"
            "The command-line tool (denoise_mic.py) works without it.",
            file=sys.stderr,
        )
        return 2
    return _main(argv)


__all__ = ["main"]
