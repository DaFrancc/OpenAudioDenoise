"""PySide6 front end for the denoiser.

The GUI is a client of :mod:`micdenoise.pipeline` and :mod:`micdenoise.offline`
exactly as :mod:`micdenoise.cli` is; it holds no audio logic of its own. Import
of PySide6 is deferred to :func:`main` so that importing this package on a
machine without Qt fails with a usable message rather than a traceback.

Command-line parsing lives here rather than in :mod:`micdenoise.gui.app` for the
same reason: it is the one part of the front end that can be imported, and
tested, on a machine with no Qt at all.
"""

from __future__ import annotations

import argparse
import sys

PROG = "OpenAudioDenoise"


def build_parser() -> argparse.ArgumentParser:
    """Flags the window itself understands. Qt's own flags pass through."""
    p = argparse.ArgumentParser(
        prog=PROG,
        description="Denoise your microphone and send the result to a virtual "
                    "audio device, so call apps can use it as a normal mic.",
        epilog=(
            "  --check [FILE]   verify the build and exit; handled by the "
            "launcher before\n                   the window is created\n\n"
            "Unrecognised options are handed to Qt (e.g. -style, -platform)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # No short form. Qt spells its own options with a single dash (-style,
    # -platform), and a "-s" here would let argparse eat the "s" off the front
    # of "-style" and hand Qt "-tyle".
    p.add_argument(
        "--start", action="store_true",
        help="switch denoising on as soon as the window opens, using the mic, "
             "output and quality remembered from last time",
    )
    return p


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Split `argv` into our own options and the ones Qt should see.

    ``parse_known_args`` rather than ``parse_args`` because QApplication takes
    its own command line (``-style``, ``-platform``, ``--platformpluginpath``),
    and rejecting those here would mean re-declaring Qt's interface to keep it
    working. Returns ``(args, qt_argv)``, where ``qt_argv`` keeps argv[0].
    """
    args, rest = build_parser().parse_known_args(argv[1:])
    return args, [argv[0], *rest]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    args, qt_argv = parse_args(argv)

    try:
        from .app import main as _main
    except ImportError as exc:  # pragma: no cover - depends on the environment
        print(
            f"The GUI needs PySide6, which is not importable here ({exc}).\n"
            "Install it with:\n\n    pip install PySide6-Essentials\n\n"
            "The command-line tool (denoise_mic.py) works without it.",
            file=sys.stderr,
        )
        return 2
    return _main(qt_argv, autostart=args.start)


__all__ = ["main", "build_parser", "parse_args"]
