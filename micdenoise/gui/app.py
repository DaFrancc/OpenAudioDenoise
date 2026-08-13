"""The application window: Live, Record and File tabs.

Layout decisions worth stating, since they are not obvious from the code:

* The microphone picker lives in the header, above the tabs, because Live,
  Test and Record all capture from the same mic. Duplicating it per tab would
  invite the three to disagree.
* The quality/speed slider is on the Live tab but applies everywhere. The other
  two tabs show what it currently resolves to rather than offering their own
  copy of the control.
* Recording and file processing both write to a temp file first and move it
  where the user asks afterwards. That is what makes "choose the name when you
  stop" possible, and it means a cancelled save dialog loses nothing.
"""

from __future__ import annotations

import html
import math
import os
import shutil
import sys
import tempfile
import time
import wave

import numpy as np
from PySide6.QtCore import QObject, QSettings, QTimer, Qt, Signal
from PySide6.QtGui import QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QSizePolicy, QSlider, QTabWidget, QVBoxLayout,
    QWidget,
)

from .. import devices as dev
from .. import offline
from . import hotplug, quality, theme
from .widgets import ERROR, OFF, ON, STARTING, LevelMeter, PowerButton
from .workers import (
    FileWorker, LiveWorker, RecordWorker, TestWorker, deepfilternet_installed,
)

ORG, APP = "micdenoise", "MicDenoise"

#: Where the app sends people who need to install something. Rendered as real
#: clickable links rather than text they have to retype into a browser.
VBCABLE_URL = "https://vb-audio.com/Cable/"
DFN_URL = "https://github.com/Rikorose/DeepFilterNet"
#: GUI poll rate for meters and health. Fast enough to look live, slow enough
#: that the GIL time it takes is invisible next to the audio path.
TICK_MS = 33


class AppState(QObject):
    """Settings shared across tabs."""

    presetChanged = Signal()
    devicesChanged = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.preset_index = quality.DEFAULT_INDEX
        #: None until the background probe answers.
        self.dfn_available: bool | None = None
        self.dfn_note = ""
        self.input_index: int | None = None
        self.tempdir = tempfile.mkdtemp(prefix="micdenoise-")

    def resolved(self):
        """(preset, note). Treats an unfinished probe as "not available yet"."""
        return quality.resolve(self.preset_index, bool(self.dfn_available))

    def preset(self):
        return self.resolved()[0]

    def cleanup(self) -> None:
        shutil.rmtree(self.tempdir, ignore_errors=True)


# --------------------------------------------------------------------- helpers
def _hline() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setStyleSheet(f"color: {theme.BORDER.name()};")
    return line


def _dbfs(peak: float) -> float:
    return 20.0 * math.log10(peak) if peak > 1e-9 else -120.0


def _link(url: str, text: str) -> str:
    """An anchor styled for the dark palette. Qt's default link blue is unreadable."""
    return f'<a href="{url}" style="color:{theme.ACCENT.name()};">{text}</a>'


def _dim(text: str, size: float = 0.0) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")
    # Wrap by default: nearly every dim label is prose, and a truncated
    # explanation is worse than a two-line one.
    label.setWordWrap(True)
    # Rich text so these can carry clickable links; opening them hands the URL
    # to the system browser rather than trying to render a page in-app.
    label.setTextFormat(Qt.RichText)
    label.setOpenExternalLinks(True)
    if size:
        font = QFont(label.font())
        font.setPointSizeF(size)
        label.setFont(font)
    return label


def _fill_device_combo(combo: QComboBox, kind: str, prefer_name: str | None) -> bool:
    """Repopulate `combo` with connected devices, re-selecting `prefer_name`.

    Selection is stored as the device index (stable until the next
    re-enumeration) but matched back by name, because indices shift whenever
    anything is plugged in.

    Returns True if `prefer_name` was still present -- False means the device
    the user had chosen has gone away and the selection had to move.
    """
    combo.blockSignals(True)
    combo.clear()
    chosen = -1
    for d in dev.selectable_devices(kind):
        combo.addItem(d.name, d.index)
        # Truncation-tolerant, so a name saved while the picker still showed
        # MME entries still resolves to the same hardware.
        if prefer_name and chosen < 0 and dev.names_match(d.name, prefer_name):
            chosen = combo.count() - 1
    kept = chosen >= 0

    if chosen < 0:
        preferred = dev.find_cable_output() if kind == "output" else None
        if preferred is None:
            preferred = dev.default_selectable(kind)
        if preferred is not None:
            chosen = combo.findData(preferred.index)
            if chosen < 0:
                # The preferred device was reported under another host API, so
                # its index is not in this list. Find the same hardware by name
                # rather than falling through to whatever sorted first.
                for i in range(combo.count()):
                    if dev.names_match(combo.itemText(i), preferred.name):
                        chosen = i
                        break
    combo.setCurrentIndex(max(0, chosen))
    combo.blockSignals(False)
    return kept or prefer_name is None


def _app_icon() -> QIcon:
    """A power glyph, drawn rather than shipped as a file."""
    pix = QPixmap(64, 64)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(theme.OK, 6)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.drawArc(16, 16, 32, 32, 120 * 16, 300 * 16)
    p.drawLine(32, 10, 32, 30)
    p.end()
    return QIcon(pix)


# -------------------------------------------------------------------- live tab
class LiveTab(QWidget):
    """Power toggle, quality slider, meters, and the live test."""

    log = Signal(str)

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self.worker: LiveWorker | None = None
        self.test: TestWorker | None = None
        self._last_tick = time.monotonic()
        self._test_last_tick = time.monotonic()
        self._test_seq = 0

        root = QVBoxLayout(self)
        root.setSpacing(14)

        # -- output routing ------------------------------------------------
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Send denoised audio to"))
        self.out_combo = QComboBox()
        self.out_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        out_row.addWidget(self.out_combo, 1)
        root.addLayout(out_row)

        self.cable_hint = _dim("")
        self.cable_hint.setWordWrap(True)
        root.addWidget(self.cable_hint)

        # -- power ---------------------------------------------------------
        self.power = PowerButton()
        power_row = QHBoxLayout()
        power_row.addStretch(1)
        power_row.addWidget(self.power)
        power_row.addStretch(1)
        root.addLayout(power_row)

        self.status = QLabel("Off")
        self.status.setAlignment(Qt.AlignCenter)
        f = QFont(self.status.font())
        f.setPointSizeF(f.pointSizeF() + 3)
        f.setWeight(QFont.DemiBold)
        self.status.setFont(f)
        root.addWidget(self.status)

        self.substatus = _dim("Click to start denoising")
        self.substatus.setAlignment(Qt.AlignCenter)
        self.substatus.setWordWrap(True)
        root.addWidget(self.substatus)

        # -- quality slider ------------------------------------------------
        root.addWidget(_hline())
        slider_box = QVBoxLayout()
        slider_box.setSpacing(4)

        ends = QHBoxLayout()
        ends.addWidget(_dim("Quality"))
        ends.addStretch(1)
        self.preset_name = QLabel()
        self.preset_name.setStyleSheet(f"color: {theme.TEXT.name()}; font-weight: 600;")
        ends.addWidget(self.preset_name)
        ends.addStretch(1)
        ends.addWidget(_dim("Speed"))
        slider_box.addLayout(ends)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(len(quality.PRESETS) - 1)
        self.slider.setPageStep(1)
        self.slider.setTickPosition(QSlider.TicksBelow)
        self.slider.setTickInterval(1)
        self.slider.setToolTip(
            "Left removes more background noise. Right uses less of your "
            "computer."
        )
        slider_box.addWidget(self.slider)

        # Only ever carries a dependency message. Reserved height so the layout
        # does not jump when one appears.
        self.preset_note = _dim("")
        self.preset_note.setMinimumHeight(32)
        slider_box.addWidget(self.preset_note)
        root.addLayout(slider_box)

        # -- meters --------------------------------------------------------
        root.addWidget(_hline())
        self.meter_in = LevelMeter("In")
        self.meter_out = LevelMeter("Out")
        root.addWidget(self.meter_in)
        root.addWidget(self.meter_out)

        self.health = _dim("")
        self.health.setStyleSheet(
            f"color: {theme.TEXT_FAINT.name()}; font-family: Consolas, monospace;"
        )
        root.addWidget(self.health)

        # -- test ----------------------------------------------------------
        test_box = QGroupBox("Test the noise reduction")
        grid = QGridLayout(test_box)
        grid.setHorizontalSpacing(10)
        grid.addWidget(QLabel("Record"), 0, 0)
        self.test_secs = QDoubleSpinBox()
        self.test_secs.setRange(1.0, 30.0)
        self.test_secs.setValue(5.0)
        self.test_secs.setSuffix(" s")
        self.test_secs.setDecimals(0)
        grid.addWidget(self.test_secs, 0, 1)
        grid.addWidget(QLabel("then play on"), 0, 2)
        self.play_combo = QComboBox()
        grid.addWidget(self.play_combo, 0, 3)
        self.test_btn = QPushButton("Test")
        grid.addWidget(self.test_btn, 0, 4)
        grid.setColumnStretch(3, 1)

        self.test_status = _dim("Records you, denoises it, then plays it back.")
        self.test_status.setWordWrap(True)
        grid.addWidget(self.test_status, 1, 0, 1, 5)
        self.test_meter = LevelMeter("")
        self.test_meter.setVisible(False)
        grid.addWidget(self.test_meter, 2, 0, 1, 5)
        root.addWidget(test_box)
        root.addStretch(1)

        # -- wiring --------------------------------------------------------
        self.power.toggled_on.connect(self.start)
        self.power.toggled_off.connect(self.stop)
        self.slider.valueChanged.connect(self._on_slider)
        self.out_combo.currentIndexChanged.connect(self._check_cable)
        self.test_btn.clicked.connect(self._on_test)

        self.timer = QTimer(self)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self._tick)
        self.test_timer = QTimer(self)
        self.test_timer.setInterval(TICK_MS)
        self.test_timer.timeout.connect(self._test_tick)

        self.slider.setValue(self.state.preset_index)
        self._on_slider(self.state.preset_index)

    # ------------------------------------------------------------ devices
    def refresh_devices(self, out_name: str | None = None,
                        play_name: str | None = None) -> None:
        _fill_device_combo(self.out_combo, "output", out_name)
        # Test playback should default to real speakers, never the cable --
        # otherwise the test appears to do nothing.
        cable = dev.find_cable_output()
        default_play = play_name
        if default_play is None:
            d = dev.default_selectable("output")
            # Compare by name, not index: the cable and the default may be
            # reported under different host APIs with different indices.
            if d is not None and not (cable and dev.names_match(d.name, cable.name)):
                default_play = d.name
        _fill_device_combo(self.play_combo, "output", default_play)
        self._check_cable()

    def _check_cable(self) -> None:
        cable = dev.find_cable_output()
        if cable is None:
            self.cable_hint.setText(
                "To use this in Zoom, Discord or Teams you need VB-Audio "
                "Virtual Cable. "
                + _link(VBCABLE_URL, "Download it here")
                + ", install it and reboot. Until then you can still pick any "
                "output above and listen to yourself."
            )
            self.cable_hint.setStyleSheet(f"color: {theme.WARN.name()};")
        elif self.out_combo.currentData() == cable.index:
            self.cable_hint.setText(
                'Ready. In your call app, choose "CABLE Output" as the microphone.'
            )
            self.cable_hint.setStyleSheet(f"color: {theme.TEXT_FAINT.name()};")
        else:
            self.cable_hint.setText(
                f'Not routed to the virtual cable. Pick "{html.escape(cable.name)}" '
                "above to make this audible to Zoom, Discord or Teams."
            )
            self.cable_hint.setStyleSheet(f"color: {theme.WARN.name()};")

    # ------------------------------------------------------------- presets
    def _on_slider(self, index: int) -> None:
        self.state.preset_index = index
        _preset, note = self.state.resolved()
        wanted = quality.preset_at(index)
        self.preset_name.setText(wanted.label)

        # The slider explains itself through its two end labels; the only thing
        # worth spending words on is something the user has to act on.
        if note:
            self.preset_note.setText(f"{note} {_link(DFN_URL, 'How to install')}")
            self.preset_note.setStyleSheet(f"color: {theme.WARN.name()};")
        else:
            self.preset_note.setText("")

        self.state.presetChanged.emit()
        if self.worker is not None:
            self.substatus.setText(
                "Setting changes apply the next time you switch this on."
            )

    def on_probe_finished(self) -> None:
        self._on_slider(self.slider.value())

    # -------------------------------------------------------------- run/stop
    def start(self) -> None:
        if self.worker is not None:
            return
        preset, note = self.state.resolved()
        if note:
            self.log.emit(f"[note] {note}")
        out_index = self.out_combo.currentData()
        self.power.set_state(STARTING)
        self.status.setText("Starting...")
        self.substatus.setText(
            "Loading DeepFilterNet, this takes a few seconds."
            if preset.engine == "deepfilternet" else "Opening audio streams."
        )
        self.meter_in.reset()
        self.meter_out.reset()

        self.worker = LiveWorker(preset, self.state.input_index, out_index)
        self.worker.log.connect(self.log)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self.worker.start()
        self._last_tick = time.monotonic()
        self.timer.start()

    def stop(self) -> None:
        if self.worker is None:
            return
        self.power.set_state(STARTING)
        self.status.setText("Stopping...")
        self.substatus.setText("")
        self.worker.request_stop()

    def _on_failed(self, message: str) -> None:
        self.power.set_state(ERROR)
        self.status.setText("Could not start")
        self.substatus.setText(message.splitlines()[0])
        self.log.emit(f"[error] {message}")

    def _on_finished(self) -> None:
        self.timer.stop()
        self.worker = None
        self.meter_in.reset()
        self.meter_out.reset()
        self.health.setText("")
        if self.power.state() != ERROR:
            self.power.set_state(OFF)
            self.status.setText("Off")
            self.substatus.setText("Click to start denoising")

    def is_running(self) -> bool:
        return self.worker is not None

    # ------------------------------------------------------------------ tick
    def _tick(self) -> None:
        worker = self.worker
        if worker is None:
            return
        pipe = worker.pipeline
        if pipe is None:
            return

        now = time.monotonic()
        dt = max(1e-3, now - self._last_tick)
        self._last_tick = now

        stats = pipe.stats()
        self.meter_in.set_level(stats.peak_in, dt)
        self.meter_out.set_level(stats.peak_out, dt)

        if pipe.is_running() and self.power.state() != ON:
            self.power.set_state(ON)
            self.status.setText("Denoising")
            preset = self.state.preset()
            self.substatus.setText(f"{preset.label} · click to stop")

        frame_ms = pipe.engine.frame_ms
        mean_ms = stats.mean_proc_ms()
        rtf = mean_ms / frame_ms if frame_ms else 0.0
        xruns = stats.input_overflows + stats.output_underflows
        parts = [
            f"cpu {rtf * 100:4.1f}%",
            f"buf {pipe.buffer_depth():2d}",
            f"xrun {xruns}",
        ]
        if stats.buffer_drops or stats.buffer_starves:
            parts.append(f"drop {stats.buffer_drops} starve {stats.buffer_starves}")
        if stats.reconnects:
            parts.append(f"reconnects {stats.reconnects}")
        self.health.setText("   ".join(parts))

    # ------------------------------------------------------------------ test
    def _on_test(self) -> None:
        if self.test is not None:
            self.test.request_stop()
            return
        if self.worker is not None:
            QMessageBox.information(
                self, "Switch off first",
                "Turn the denoiser off before running the test: both want "
                "exclusive use of the microphone.",
            )
            return

        preset, note = self.state.resolved()
        if note:
            self.log.emit(f"[note] {note}")
        self._test_seq += 1
        temp = os.path.join(self.state.tempdir, f"test-{self._test_seq}.wav")

        self.test_meter.setVisible(True)
        self.test_meter.reset()
        self.test_btn.setText("Cancel")
        self.test = TestWorker(
            preset, self.state.input_index, self.play_combo.currentData(), temp,
            seconds=self.test_secs.value(),
        )
        self.test.phase.connect(self._on_test_phase)
        self.test.log.connect(self.log)
        self.test.failed.connect(self._on_test_failed)
        self.test.done.connect(self._on_test_done)
        self.test.finished.connect(self._on_test_finished)
        self.test.start()
        self._test_last_tick = time.monotonic()
        self.test_timer.start()

    def _on_test_phase(self, text: str) -> None:
        self.test_status.setText(text)
        self.test_status.setStyleSheet(f"color: {theme.TEXT.name()};")

    def _on_test_failed(self, message: str) -> None:
        self.test_status.setText(message.splitlines()[0])
        self.test_status.setStyleSheet(f"color: {theme.ERROR.name()};")
        self.log.emit(f"[error] test: {message}")

    def _on_test_done(self, audio, sr: int, info: dict) -> None:
        out_db = _dbfs(float(np.max(np.abs(audio))) if len(audio) else 0.0)
        parts = [
            f"Done. {info['seconds']:.1f}s",
            f"peak in {_dbfs(info['peak_in']):.0f} dBFS",
            f"out {out_db:.0f} dBFS",
        ]
        if info["xruns"] or info["drops"]:
            parts.append(f"{info['xruns']} xruns, {info['drops']} drops")
        self.test_status.setText(" · ".join(parts))
        self.test_status.setStyleSheet(f"color: {theme.OK.name()};")

    def _test_tick(self) -> None:
        """Drive the test meter from the same stats the Live tab reads."""
        worker = self.test
        if worker is None or worker.pipeline is None:
            return
        now = time.monotonic()
        dt = max(1e-3, now - self._test_last_tick)
        self._test_last_tick = now
        self.test_meter.set_level(worker.pipeline.stats().peak_out, dt)

    def _on_test_finished(self) -> None:
        self.test_timer.stop()
        self.test = None
        self.test_btn.setText("Test")
        self.test_meter.setVisible(False)

    def shutdown(self) -> None:
        if self.test is not None:
            self.test.request_stop()
            self.test.wait(3000)
        if self.worker is not None:
            self.worker.request_stop()
            self.worker.wait(4000)


# ------------------------------------------------------------------ record tab
class RecordTab(QWidget):
    """Record denoised audio for as long as you like, then choose where it goes."""

    log = Signal(str)

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self.worker: RecordWorker | None = None
        self.pending_path: str | None = None
        self._seq = 0
        self._failed = False
        self._last_tick = time.monotonic()

        root = QVBoxLayout(self)
        root.setSpacing(14)

        root.addWidget(_dim(
            "Records the denoised microphone straight to disk. Nothing is sent "
            "to the virtual cable while recording, so this will not interrupt a "
            "call app that is idle."
        ))
        self.using = _dim("")
        root.addWidget(self.using)
        root.addWidget(_hline())

        self.elapsed = QLabel("0:00.0")
        self.elapsed.setAlignment(Qt.AlignCenter)
        f = QFont("Consolas")
        f.setPointSizeF(34)
        self.elapsed.setFont(f)
        root.addWidget(self.elapsed)

        self.rec_status = _dim("Ready")
        self.rec_status.setAlignment(Qt.AlignCenter)
        self.rec_status.setWordWrap(True)
        root.addWidget(self.rec_status)

        self.meter = LevelMeter("Level")
        root.addWidget(self.meter)

        btns = QHBoxLayout()
        btns.addStretch(1)
        self.rec_btn = QPushButton("Start recording")
        self.rec_btn.setObjectName("primary")
        self.rec_btn.setMinimumWidth(160)
        btns.addWidget(self.rec_btn)
        self.save_btn = QPushButton("Save as...")
        self.save_btn.setEnabled(False)
        btns.addWidget(self.save_btn)
        self.discard_btn = QPushButton("Discard")
        self.discard_btn.setEnabled(False)
        btns.addWidget(self.discard_btn)
        btns.addStretch(1)
        root.addLayout(btns)
        root.addStretch(1)

        self.rec_btn.clicked.connect(self._toggle)
        self.save_btn.clicked.connect(self._save)
        self.discard_btn.clicked.connect(self._discard)
        self.state.presetChanged.connect(self._update_using)

        self.timer = QTimer(self)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self._tick)
        self._update_using()

    def _update_using(self) -> None:
        preset, note = self.state.resolved()
        if note:
            self.using.setText(f"{note} {_link(DFN_URL, 'How to install')}")
        else:
            self.using.setText(f"Quality: {preset.label}")
        self.using.setStyleSheet(
            f"color: {(theme.WARN if note else theme.TEXT_FAINT).name()};"
        )

    def is_running(self) -> bool:
        return self.worker is not None

    # ------------------------------------------------------------ start/stop
    def _toggle(self) -> None:
        if self.worker is not None:
            self.rec_btn.setEnabled(False)
            self.rec_status.setText("Finishing the file...")
            self.worker.request_stop()
            return
        self._discard_pending()

        self._seq += 1
        temp = os.path.join(self.state.tempdir, f"recording-{self._seq}.wav")
        preset, note = self.state.resolved()
        if note:
            self.log.emit(f"[note] {note}")

        self.meter.reset()
        self._failed = False
        self.elapsed.setText("0:00.0")
        self.rec_status.setText("Starting...")
        self.rec_status.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")
        self.save_btn.setEnabled(False)
        self.discard_btn.setEnabled(False)
        self.rec_btn.setText("Stop recording")

        self.worker = RecordWorker(preset, self.state.input_index, temp)
        self.worker.log.connect(self.log)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self.worker.start()
        self._last_tick = time.monotonic()
        self.timer.start()

    def _on_failed(self, message: str) -> None:
        self._failed = True
        self.rec_status.setText(message.splitlines()[0])
        self.rec_status.setStyleSheet(f"color: {theme.ERROR.name()};")
        self.log.emit(f"[error] {message}")

    def _on_finished(self) -> None:
        self.timer.stop()
        worker, self.worker = self.worker, None
        self.rec_btn.setText("Start recording")
        self.rec_btn.setEnabled(True)
        self.meter.reset()

        path = worker.temp_path if worker else None
        if path and os.path.exists(path) and os.path.getsize(path) > 44:
            self.pending_path = path
            seconds = _wav_seconds(path)
            self.elapsed.setText(_fmt_elapsed(seconds))
            self.rec_status.setText(f"Recorded {seconds:.1f}s. Choose where to save it.")
            self.rec_status.setStyleSheet(f"color: {theme.OK.name()};")
            self.save_btn.setEnabled(True)
            self.discard_btn.setEnabled(True)
            self._save()
        elif not self._failed:
            self.rec_status.setText("Nothing was recorded.")
            self.rec_status.setStyleSheet(f"color: {theme.WARN.name()};")

    def _tick(self) -> None:
        worker = self.worker
        if worker is None or worker.pipeline is None:
            return
        pipe = worker.pipeline
        now = time.monotonic()
        dt = max(1e-3, now - self._last_tick)
        self._last_tick = now

        stats = pipe.stats()
        self.meter.set_level(stats.peak_out, dt)
        self.elapsed.setText(_fmt_elapsed(pipe.recorded_seconds()))
        if pipe.is_running():
            self.rec_status.setText("Recording")
            self.rec_status.setStyleSheet(f"color: {theme.ERROR.name()};")

    # ----------------------------------------------------------------- save
    def _save(self) -> None:
        if not self.pending_path:
            return
        settings = QSettings(ORG, APP)
        last_dir = settings.value("record/dir", os.path.expanduser("~"))
        suggested = os.path.join(
            last_dir, time.strftime("denoised-%Y%m%d-%H%M%S.wav")
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Save recording", suggested, "WAV audio (*.wav)"
        )
        if not path:
            self.rec_status.setText(
                "Not saved yet - use Save as... when you are ready, or Discard."
            )
            self.rec_status.setStyleSheet(f"color: {theme.WARN.name()};")
            return
        if not path.lower().endswith(".wav"):
            path += ".wav"
        try:
            shutil.move(self.pending_path, path)
        except OSError as exc:
            QMessageBox.warning(self, "Could not save", str(exc))
            return
        settings.setValue("record/dir", os.path.dirname(path))
        self.pending_path = None
        self.save_btn.setEnabled(False)
        self.discard_btn.setEnabled(False)
        self.rec_status.setText(f"Saved to {path}")
        self.rec_status.setStyleSheet(f"color: {theme.OK.name()};")
        self.log.emit(f"saved recording: {path}")

    def _discard(self) -> None:
        self._discard_pending()
        self.rec_status.setText("Discarded.")
        self.rec_status.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")
        self.elapsed.setText("0:00.0")
        self.save_btn.setEnabled(False)
        self.discard_btn.setEnabled(False)

    def _discard_pending(self) -> None:
        if self.pending_path and os.path.exists(self.pending_path):
            try:
                os.remove(self.pending_path)
            except OSError:
                pass
        self.pending_path = None

    def shutdown(self) -> None:
        if self.worker is not None:
            self.worker.request_stop()
            self.worker.wait(4000)


# -------------------------------------------------------------------- file tab
class FileTab(QWidget):
    """Denoise an existing recording and save the result."""

    log = Signal(str)

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self.worker: FileWorker | None = None
        self.pending_path: str | None = None
        self.source: str | None = None
        self._seq = 0

        root = QVBoxLayout(self)
        root.setSpacing(14)

        formats = ", ".join(s.lstrip(".") for s in offline.readable_suffixes())
        root.addWidget(_dim(f"Denoise a file you already have. Reads {formats}; "
                            "always writes 16-bit WAV."))
        self.using = _dim("")
        root.addWidget(self.using)
        root.addWidget(_hline())

        pick = QHBoxLayout()
        self.src_label = QLabel("No file selected")
        self.src_label.setWordWrap(True)
        self.src_label.setStyleSheet(f"color: {theme.TEXT_DIM.name()};")
        pick.addWidget(self.src_label, 1)
        self.browse_btn = QPushButton("Choose file...")
        pick.addWidget(self.browse_btn)
        root.addLayout(pick)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        self.file_status = _dim("")
        self.file_status.setWordWrap(True)
        root.addWidget(self.file_status)

        btns = QHBoxLayout()
        btns.addStretch(1)
        self.process_btn = QPushButton("Process")
        self.process_btn.setObjectName("primary")
        self.process_btn.setMinimumWidth(140)
        self.process_btn.setEnabled(False)
        btns.addWidget(self.process_btn)
        self.save_btn = QPushButton("Save as...")
        self.save_btn.setEnabled(False)
        btns.addWidget(self.save_btn)
        btns.addStretch(1)
        root.addLayout(btns)
        root.addStretch(1)

        self.browse_btn.clicked.connect(self._browse)
        self.process_btn.clicked.connect(self._process)
        self.save_btn.clicked.connect(self._save)
        self.state.presetChanged.connect(self._update_using)
        self._update_using()

    def _update_using(self) -> None:
        preset, note = self.state.resolved()
        if note:
            self.using.setText(f"{note} {_link(DFN_URL, 'How to install')}")
        else:
            self.using.setText(f"Quality: {preset.label}")
        self.using.setStyleSheet(
            f"color: {(theme.WARN if note else theme.TEXT_FAINT).name()};"
        )

    def is_running(self) -> bool:
        return self.worker is not None

    def _browse(self) -> None:
        settings = QSettings(ORG, APP)
        last_dir = settings.value("file/dir", os.path.expanduser("~"))
        patterns = " ".join(f"*{s}" for s in offline.readable_suffixes())
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose an audio file", last_dir,
            f"Audio ({patterns});;All files (*)",
        )
        if not path:
            return
        settings.setValue("file/dir", os.path.dirname(path))
        self.source = path
        self.src_label.setText(path)
        self.src_label.setStyleSheet(f"color: {theme.TEXT.name()};")
        self.process_btn.setEnabled(True)
        self.save_btn.setEnabled(False)
        self.file_status.setText("")
        self._discard_pending()

    def _process(self) -> None:
        if self.worker is not None:
            self.worker.request_stop()
            return
        if not self.source:
            return
        self._discard_pending()
        self._seq += 1
        dst = os.path.join(self.state.tempdir, f"processed-{self._seq}.wav")

        preset, note = self.state.resolved()
        if note:
            self.log.emit(f"[note] {note}")
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.process_btn.setText("Cancel")
        self.save_btn.setEnabled(False)
        self.file_status.setText("Loading engine...")
        self.file_status.setStyleSheet(f"color: {theme.TEXT.name()};")

        self.worker = FileWorker(preset, self.source, dst)
        self.worker.progress.connect(
            lambda f: self.progress.setValue(int(f * 100))
        )
        self.worker.log.connect(self.log)
        self.worker.failed.connect(self._on_failed)
        self.worker.done.connect(self._on_done)
        self.worker.finished.connect(self._on_finished)
        self.worker.start()

    def _on_failed(self, message: str) -> None:
        self.file_status.setText(message.splitlines()[0])
        self.file_status.setStyleSheet(f"color: {theme.ERROR.name()};")
        self.log.emit(f"[error] {message}")

    def _on_done(self, path: str, info: dict) -> None:
        self.pending_path = path
        self.file_status.setText(
            f"Done. {info['seconds']:.1f}s at {info['samplerate']} Hz, "
            f"peak {_dbfs(info['peak']):.0f} dBFS. Choose where to save it."
        )
        self.file_status.setStyleSheet(f"color: {theme.OK.name()};")
        self.save_btn.setEnabled(True)
        self._save()

    def _on_finished(self) -> None:
        self.worker = None
        self.process_btn.setText("Process")
        self.progress.setVisible(False)

    def _save(self) -> None:
        if not self.pending_path:
            return
        settings = QSettings(ORG, APP)
        last_dir = settings.value("file/save_dir",
                                  settings.value("file/dir", os.path.expanduser("~")))
        stem = os.path.splitext(os.path.basename(self.source or "audio"))[0]
        suggested = os.path.join(last_dir, f"{stem}-denoised.wav")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save denoised audio", suggested, "WAV audio (*.wav)"
        )
        if not path:
            self.file_status.setText(
                "Not saved yet - use Save as... when you are ready."
            )
            self.file_status.setStyleSheet(f"color: {theme.WARN.name()};")
            return
        if not path.lower().endswith(".wav"):
            path += ".wav"
        try:
            shutil.move(self.pending_path, path)
        except OSError as exc:
            QMessageBox.warning(self, "Could not save", str(exc))
            return
        settings.setValue("file/save_dir", os.path.dirname(path))
        self.pending_path = None
        self.save_btn.setEnabled(False)
        self.file_status.setText(f"Saved to {path}")
        self.file_status.setStyleSheet(f"color: {theme.OK.name()};")
        self.log.emit(f"saved processed file: {path}")

    def _discard_pending(self) -> None:
        if self.pending_path and os.path.exists(self.pending_path):
            try:
                os.remove(self.pending_path)
            except OSError:
                pass
        self.pending_path = None

    def shutdown(self) -> None:
        if self.worker is not None:
            self.worker.request_stop()
            self.worker.wait(4000)


# ----------------------------------------------------------------- main window
def _fmt_elapsed(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, seconds), 60.0)
    return f"{int(minutes)}:{rest:04.1f}"


def _wav_seconds(path: str) -> float:
    try:
        with wave.open(path, "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return 0.0


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.state = AppState()
        self.setWindowTitle("OpenAudioDenoise")
        self.setWindowIcon(_app_icon())
        self.setMinimumSize(560, 780)

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(12)

        # Shared microphone picker: Live, Test and Record all use it.
        mic_row = QHBoxLayout()
        mic_row.addWidget(QLabel("Microphone"))
        self.mic_combo = QComboBox()
        self.mic_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        mic_row.addWidget(self.mic_combo, 1)
        self.device_note = _dim("")
        self.device_note.setVisible(False)
        mic_row.addWidget(self.device_note)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setToolTip(
            "Re-scan audio devices. This happens automatically when you plug "
            "something in, except while audio is running."
        )
        mic_row.addWidget(self.refresh_btn)
        root.addLayout(mic_row)

        self.tabs = QTabWidget()
        self.live = LiveTab(self.state)
        self.record = RecordTab(self.state)
        self.files = FileTab(self.state)
        self.tabs.addTab(self.live, "Live")
        self.tabs.addTab(self.record, "Record")
        self.tabs.addTab(self.files, "File")
        root.addWidget(self.tabs, 1)

        log_row = QHBoxLayout()
        self.log_btn = QPushButton("Details")
        self.log_btn.setCheckable(True)
        log_row.addWidget(self.log_btn)
        log_row.addStretch(1)
        self.engine_label = _dim("")
        log_row.addWidget(self.engine_label)
        root.addLayout(log_row)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        self.log_view.setFixedHeight(130)
        self.log_view.setVisible(False)
        root.addWidget(self.log_view)

        self.setCentralWidget(central)

        for tab in (self.live, self.record, self.files):
            tab.log.connect(self.append_log)
        self.mic_combo.currentIndexChanged.connect(self._on_mic_changed)
        self.refresh_btn.clicked.connect(lambda: self.refresh_devices())
        self.log_btn.toggled.connect(self.log_view.setVisible)
        self.tabs.currentChanged.connect(self._on_tab_changed)

        self._restore_settings()
        self.refresh_devices(initial=True)
        self._check_deepfilternet()

        # Hotplug. Re-enumerating tears PortAudio down, so a change that arrives
        # mid-stream is remembered and applied once the audio stops rather than
        # killing it. The pipeline handles a device vanishing under it on its
        # own, via its watchdog and reconnect path.
        self._devices_dirty = False
        self._hotplug_error_logged = False
        self.watcher = hotplug.install(QApplication.instance(), self)
        if self.watcher is not None:
            self.watcher.changed.connect(self._on_devices_changed)
        self._deferred = QTimer(self)
        self._deferred.setInterval(1500)
        self._deferred.timeout.connect(self._apply_deferred_refresh)
        self._deferred.start()

    # ------------------------------------------------------------- settings
    def _restore_settings(self) -> None:
        settings = QSettings(ORG, APP)
        index = settings.value("quality/index", quality.DEFAULT_INDEX, type=int)
        self.state.preset_index = quality.clamp_index(index)
        self.live.slider.setValue(self.state.preset_index)
        geometry = settings.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)

    def _save_settings(self) -> None:
        settings = QSettings(ORG, APP)
        settings.setValue("quality/index", self.state.preset_index)
        settings.setValue("window/geometry", self.saveGeometry())
        if self.mic_combo.currentIndex() >= 0:
            settings.setValue("devices/input_name", self.mic_combo.currentText())
        if self.live.out_combo.currentIndex() >= 0:
            settings.setValue("devices/output_name", self.live.out_combo.currentText())

    # -------------------------------------------------------------- devices
    def refresh_devices(self, initial: bool = False, interactive: bool = True) -> None:
        if self._busy():
            # Never re-enumerate under a live stream: dev.refresh() terminates
            # PortAudio and every stream with it.
            self._mark_devices_dirty()
            if interactive:
                QMessageBox.information(
                    self, "Busy",
                    "Audio is running, so the device list cannot be re-scanned "
                    "right now - it would interrupt the stream. This will "
                    "happen automatically when you stop.",
                )
            return

        settings = QSettings(ORG, APP)
        # Combo text is the plain device name, which is also what gets stored.
        mic_name = settings.value("devices/input_name") if initial else self.mic_combo.currentText()
        out_name = settings.value("devices/output_name") if initial else self.live.out_combo.currentText()
        play_name = None if initial else self.live.play_combo.currentText()

        if not initial:
            dev.refresh()
        kept = _fill_device_combo(self.mic_combo, "input", mic_name or None)
        self.live.refresh_devices(out_name or None, play_name or None)
        self._on_mic_changed()

        self._devices_dirty = False
        self.device_note.setVisible(False)
        if not initial:
            n_in, n_out = self.mic_combo.count(), self.live.out_combo.count()
            self.append_log(f"devices re-scanned: {n_in} inputs, {n_out} outputs")
            if not kept and mic_name:
                self._show_device_note("microphone disconnected", theme.WARN)
                self.append_log(
                    f"[warn] previously selected microphone {mic_name!r} is gone; "
                    f"switched to {self.mic_combo.currentText()!r}"
                )

    def _show_device_note(self, text: str, color) -> None:
        self.device_note.setText(text)
        self.device_note.setStyleSheet(f"color: {color.name()};")
        self.device_note.setVisible(True)

    def _mark_devices_dirty(self) -> None:
        self._devices_dirty = True
        self._show_device_note("devices changed", theme.WARN)

    def _on_devices_changed(self) -> None:
        """Something was plugged in or unplugged."""
        if self._busy():
            self._mark_devices_dirty()
            self.append_log("audio devices changed; will re-scan when idle")
            return
        self.refresh_devices(interactive=False)

    def _apply_deferred_refresh(self) -> None:
        # Automatic detection failing silently is exactly the bug that would
        # look like "the list just does not update", so say so once and point
        # at the manual button.
        if (self.watcher is not None and self.watcher.error
                and not self._hotplug_error_logged):
            self._hotplug_error_logged = True
            self.append_log(
                f"[warn] automatic device detection is not working "
                f"({self.watcher.error}); use Refresh after plugging things in"
            )
        if self._devices_dirty and not self._busy():
            self.refresh_devices(interactive=False)

    def _on_mic_changed(self) -> None:
        self.state.input_index = self.mic_combo.currentData()

    def _busy(self) -> bool:
        return (self.live.is_running() or self.record.is_running()
                or self.files.is_running() or self.live.test is not None)

    def start_denoising(self) -> None:
        """Switch the denoiser on without a click. Used by --start.

        Calls into the Live tab rather than clicking the power button: the
        button ignores clicks while a stream is opening, and a synthetic click
        would be swallowed if anything had already started one.
        """
        if self.live.is_running():
            return
        self.tabs.setCurrentWidget(self.live)
        self.append_log("--start: switching the denoiser on")
        self.live.start()

    def _on_tab_changed(self, _index: int) -> None:
        # Recording and live playback both grab the mic; warn rather than fail.
        if self.tabs.currentWidget() is self.record and self.live.is_running():
            self.record.rec_status.setText(
                "The denoiser is on. Switch it off on the Live tab before recording."
            )
            self.record.rec_status.setStyleSheet(f"color: {theme.WARN.name()};")

    # ---------------------------------------------------------------- engines
    def _check_deepfilternet(self) -> None:
        available, note = deepfilternet_installed()
        self.state.dfn_available = available
        self.state.dfn_note = note
        self.live.on_probe_finished()
        self.record._update_using()
        self.files._update_using()
        self.engine_label.setText(
            "DeepFilterNet available" if available else "DeepFilterNet not installed"
        )
        self.append_log(f"deepfilternet: {note}")

    # ------------------------------------------------------------------ log
    def append_log(self, message: str) -> None:
        self.log_view.appendPlainText(message.rstrip())

    def closeEvent(self, event) -> None:
        self._save_settings()
        for tab in (self.live, self.record, self.files):
            tab.shutdown()
        self.record._discard_pending()
        self.files._discard_pending()
        self.state.cleanup()
        super().closeEvent(event)


def main(argv: list[str] | None = None, *, autostart: bool = False) -> int:
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP)
    app.setOrganizationName(ORG)
    theme.apply(app)
    window = MainWindow()
    window.show()
    if autostart:
        # After show(), and through the event loop, so the window is painted
        # before the engine loads. DeepFilterNet takes seconds to import, and
        # doing that first would look like a launch that hung.
        QTimer.singleShot(0, window.start_denoising)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
