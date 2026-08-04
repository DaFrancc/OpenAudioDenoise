"""Generate assets/icon.ico from the same power glyph the app draws.

Run this only when the mark changes:

    python tools/make_icon.py

Writes a real multi-resolution .ico so Windows picks a sharp size for the
taskbar, the title bar and Explorer. The container is assembled by hand rather
than via Pillow: PNG-compressed frames inside an ICO are valid on Vista and
later, and doing it here keeps image handling out of the dependency list.
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QBuffer, QByteArray, Qt  # noqa: E402
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen, QPixmap  # noqa: E402

SIZES = (16, 24, 32, 48, 64, 128, 256)
GREEN = QColor("#3ddc84")
PLATE = QColor("#1e2128")


def render(size: int) -> bytes:
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)

    # Rounded plate so the mark stays legible on any desktop wallpaper.
    p.setPen(Qt.NoPen)
    p.setBrush(PLATE)
    radius = size * 0.22
    p.drawRoundedRect(0, 0, size, size, radius, radius)

    stroke = max(1.6, size * 0.085)
    pen = QPen(GREEN, stroke)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)

    r = size * 0.26
    cx = cy = size / 2.0
    # Ring broken at the top, with a stem through the gap.
    p.drawArc(int(cx - r), int(cy - r + size * 0.03), int(r * 2), int(r * 2),
              120 * 16, 300 * 16)
    p.drawLine(int(cx), int(cy - r * 1.30), int(cx), int(cy - r * 0.05))
    p.end()

    # The QByteArray must outlive the QBuffer that wraps it -- passing a
    # temporary here hands Qt a dangling reference and crashes on write.
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QBuffer.WriteOnly)
    pix.save(buf, "PNG")
    buf.close()
    return bytes(data)


def build_ico(frames: dict[int, bytes]) -> bytes:
    count = len(frames)
    header = struct.pack("<HHH", 0, 1, count)          # reserved, type=icon, count
    offset = len(header) + 16 * count
    entries, payload = b"", b""
    for size, png in sorted(frames.items()):
        entries += struct.pack(
            "<BBBBHHII",
            size if size < 256 else 0,   # 0 means 256
            size if size < 256 else 0,
            0,                            # palette colours (0 = truecolour)
            0,                            # reserved
            1,                            # colour planes
            32,                           # bits per pixel
            len(png),
            offset,
        )
        payload += png
        offset += len(png)
    return header + entries + payload


def main() -> int:
    # Must be held: an unreferenced QGuiApplication is collected immediately and
    # takes the Qt runtime down with it before anything can be painted.
    app = QGuiApplication(sys.argv)
    out = Path(__file__).resolve().parent.parent / "assets" / "icon.ico"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = {size: render(size) for size in SIZES}
    out.write_bytes(build_ico(frames))
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KB, "
          f"{len(frames)} sizes: {', '.join(map(str, SIZES))})")
    del app
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
