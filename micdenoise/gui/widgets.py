"""Painted widgets: the power button and the level meters.

Both are drawn rather than assembled from stock widgets because they have to
read at a glance -- this is a thing you check mid-call without looking closely.
The power button in particular carries four states, and colour plus shape says
that faster than any amount of label text.
"""

from __future__ import annotations

import math

from PySide6.QtCore import Property, QEasingCurve, QPropertyAnimation, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QAbstractButton, QSizePolicy, QWidget

from . import theme

# Power-button states.
OFF = "off"
STARTING = "starting"
ON = "on"
ERROR = "error"

_STATE_COLOR = {
    OFF: theme.TEXT_FAINT,
    STARTING: theme.WARN,
    ON: theme.OK,
    ERROR: theme.ERROR,
}


class PowerButton(QAbstractButton):
    """A round power toggle.

    Click semantics are deliberately *not* QAbstractButton's `checkable`: the
    button reports intent (`toggled_on` / `toggled_off`) and the window sets the
    visual state once the pipeline has actually started or failed. A button that
    latches "on" while the stream is still failing to open would be lying.
    """

    toggled_on = Signal()
    toggled_off = Signal()

    def __init__(self, parent: QWidget | None = None, diameter: int = 132) -> None:
        super().__init__(parent)
        self._diameter = diameter
        self._state = OFF
        self._glow = 0.0
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.setFocusPolicy(Qt.StrongFocus)

        # A slow breathing glow while starting, so a stream that takes a moment
        # to open looks busy rather than stuck.
        self._pulse = QPropertyAnimation(self, b"glow", self)
        self._pulse.setDuration(900)
        self._pulse.setStartValue(0.15)
        self._pulse.setEndValue(1.0)
        self._pulse.setEasingCurve(QEasingCurve.InOutSine)
        self._pulse.setLoopCount(-1)

        self.clicked.connect(self._on_click)

    # ---------------------------------------------------------------- state
    def sizeHint(self) -> QSize:
        return QSize(self._diameter, self._diameter)

    def state(self) -> str:
        return self._state

    def set_state(self, state: str) -> None:
        if state == self._state:
            return
        self._state = state
        if state == STARTING:
            self._pulse.start()
        else:
            self._pulse.stop()
            self._glow = 1.0 if state == ON else 0.0
        self.update()

    def get_glow(self) -> float:
        return self._glow

    def set_glow(self, value: float) -> None:
        self._glow = float(value)
        self.update()

    glow = Property(float, get_glow, set_glow)

    def _on_click(self) -> None:
        # Starting is a transient the user should wait out; ignore clicks so a
        # double-click cannot interleave a stop into a half-open stream.
        if self._state == STARTING:
            return
        if self._state == ON:
            self.toggled_off.emit()
        else:
            self.toggled_on.emit()

    # ---------------------------------------------------------------- paint
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        side = min(self.width(), self.height())
        cx, cy = self.width() / 2.0, self.height() / 2.0
        r = side / 2.0 - 6.0
        color = _STATE_COLOR[self._state]

        # Halo. Only meaningful when lit, but drawing it at alpha 0 keeps the
        # geometry identical across states so nothing shifts on toggle.
        if self._glow > 0.01:
            halo = QRadialGradient(cx, cy, r * 1.55)
            lit = QColor(color)
            lit.setAlphaF(0.30 * self._glow)
            halo.setColorAt(0.55, lit)
            halo.setColorAt(1.0, QColor(color.red(), color.green(), color.blue(), 0))
            p.setPen(Qt.NoPen)
            p.setBrush(halo)
            p.drawEllipse(int(cx - r * 1.55), int(cy - r * 1.55),
                          int(r * 3.1), int(r * 3.1))

        # Body.
        body = QRadialGradient(cx, cy - r * 0.35, r * 1.6)
        body.setColorAt(0.0, theme.BG_RAISED.lighter(125))
        body.setColorAt(1.0, theme.BG_RAISED.darker(115))
        p.setBrush(body)
        p.setPen(QPen(theme.BORDER, 1.5))
        p.drawEllipse(int(cx - r), int(cy - r), int(r * 2), int(r * 2))

        # State ring.
        ring = QPen(color, 3.0)
        ring.setCapStyle(Qt.RoundCap)
        p.setPen(ring)
        p.setBrush(Qt.NoBrush)
        rr = r - 2.0
        p.drawEllipse(int(cx - rr), int(cy - rr), int(rr * 2), int(rr * 2))

        if self.hasFocus():
            fp = QPen(theme.ACCENT, 1.0, Qt.DotLine)
            p.setPen(fp)
            p.drawEllipse(int(cx - r - 4), int(cy - r - 4),
                          int((r + 4) * 2), int((r + 4) * 2))

        # Power glyph: a ring broken at the top with a stem through the gap.
        gr = r * 0.42
        glyph = QPen(color, 4.0)
        glyph.setCapStyle(Qt.RoundCap)
        p.setPen(glyph)
        # Qt angles are 1/16 degree, counter-clockwise from 3 o'clock.
        p.drawArc(int(cx - gr), int(cy - gr), int(gr * 2), int(gr * 2),
                  int(120 * 16), int(300 * 16))
        p.drawLine(int(cx), int(cy - gr * 1.42), int(cx), int(cy - gr * 0.15))
        p.end()


class LevelMeter(QWidget):
    """A horizontal peak meter in dBFS, with a decaying peak-hold tick.

    Fed from the pipeline's stats at ~30 Hz. Peak hold decays rather than
    resetting instantly, because a clip that flashes for one frame at 30 Hz is
    easy to miss entirely -- and missing clipping is the failure this widget
    exists to prevent.
    """

    #: dB the held peak falls per second once the signal drops below it.
    DECAY_DB_PER_S = 24.0

    def __init__(self, label: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._label = label
        self._db = theme.METER_FLOOR_DB
        self._peak_db = theme.METER_FLOOR_DB
        self._clipped = False
        self.setMinimumHeight(26)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_level(self, peak: float, dt: float = 1.0 / 30.0) -> None:
        """Feed a linear peak in 0..1 (or above 1 when clipping)."""
        db = 20.0 * math.log10(peak) if peak > 1e-9 else theme.METER_FLOOR_DB
        self._db = max(theme.METER_FLOOR_DB, min(db, 6.0))
        if self._db >= self._peak_db:
            self._peak_db = self._db
        else:
            self._peak_db = max(self._db, self._peak_db - self.DECAY_DB_PER_S * dt)
        self._clipped = peak >= 0.999
        self.update()

    def reset(self) -> None:
        self._db = self._peak_db = theme.METER_FLOOR_DB
        self._clipped = False
        self.update()

    def _fraction(self, db: float) -> float:
        floor = theme.METER_FLOOR_DB
        return max(0.0, min(1.0, (db - floor) / (0.0 - floor)))

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        label_w = 34 if self._label else 0
        read_w = 62
        x0 = label_w
        bar_w = max(10, self.width() - label_w - read_w)
        bar_h = 10
        y = (self.height() - bar_h) / 2.0

        if self._label:
            p.setPen(theme.TEXT_FAINT)
            f = QFont(self.font())
            f.setPointSizeF(max(7.5, f.pointSizeF() - 1.5))
            p.setFont(f)
            p.drawText(0, 0, label_w - 6, self.height(),
                       Qt.AlignVCenter | Qt.AlignRight, self._label)

        p.setPen(Qt.NoPen)
        p.setBrush(theme.BG_SUNKEN)
        p.drawRoundedRect(x0, int(y), bar_w, bar_h, 5, 5)

        # Fill. The gradient spans the whole bar, not the filled part, so a
        # given colour always means the same level.
        frac = self._fraction(self._db)
        if frac > 0.001:
            grad = QLinearGradient(x0, 0, x0 + bar_w, 0)
            grad.setColorAt(0.0, theme.METER_LOW)
            grad.setColorAt(self._fraction(-18.0), theme.METER_LOW)
            grad.setColorAt(self._fraction(-9.0), theme.METER_MID)
            grad.setColorAt(1.0, theme.METER_HIGH)
            p.setBrush(grad)
            p.drawRoundedRect(x0, int(y), max(3, int(bar_w * frac)), bar_h, 5, 5)

        # -18 dBFS reference: a healthy speaking level lands near here.
        ref_x = x0 + bar_w * self._fraction(-18.0)
        p.setPen(QPen(theme.BORDER, 1))
        p.drawLine(int(ref_x), int(y) - 2, int(ref_x), int(y + bar_h) + 2)

        if self._peak_db > theme.METER_FLOOR_DB + 0.5:
            px = x0 + bar_w * self._fraction(self._peak_db)
            p.setPen(QPen(theme.ERROR if self._clipped else theme.TEXT, 2))
            p.drawLine(int(px), int(y) - 1, int(px), int(y + bar_h) + 1)

        p.setPen(theme.ERROR if self._clipped else theme.TEXT_DIM)
        f = QFont("Consolas")
        f.setPointSizeF(max(7.5, self.font().pointSizeF() - 1.0))
        p.setFont(f)
        text = "CLIP" if self._clipped else (
            "--" if self._db <= theme.METER_FLOOR_DB + 0.1 else f"{self._db:.0f} dB"
        )
        p.drawText(x0 + bar_w + 8, 0, read_w - 10, self.height(),
                   Qt.AlignVCenter | Qt.AlignLeft, text)
        p.end()
