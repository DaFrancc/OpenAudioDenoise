"""Background threads.

Everything slow lives here: opening audio streams, loading DeepFilterNet (which
imports torch and can take seconds), denoising a file. The GUI thread only ever
polls cheap accessors and reacts to signals.

Two rules this module exists to enforce:

* No widget is touched off the GUI thread. Workers communicate only by emitting
  signals, which Qt queues onto the GUI thread automatically.
* Engines are constructed inside `run()`, never in `__init__`. Building one can
  block for seconds, and doing that in the caller would freeze the window at the
  exact moment the user clicked something.
"""

from __future__ import annotations

import sounddevice as sd
from PySide6.QtCore import QThread, Signal

from .. import devices as dev
from .. import offline, playback
from ..engines import create_engine
from ..engines.base import EngineUnavailable, NoiseEngine
from ..pipeline import DenoisePipeline, PipelineError
from .quality import Preset


def build_engine(preset: Preset) -> NoiseEngine:
    return create_engine(preset.engine, **preset.engine_kwargs)


class _PipelineWorker(QThread):
    """Shared shape for the two workers that run a DenoisePipeline.

    Live playback and recording differ only in whether `record_path` is set, so
    they differ only in what this base class is constructed with.
    """

    opened = Signal()            # about to start; the pipeline object exists
    failed = Signal(str)         # could not start, or died unrecoverably
    log = Signal(str)            # a line from the pipeline

    # Completion is QThread's own `finished`, which fires *after* run() returns.
    # A custom "done" signal emitted from inside run() would let the UI start a
    # second worker while this thread still held the microphone open.

    def __init__(self, preset: Preset, input_spec, output_spec,
                 record_path: str | None = None, parent=None) -> None:
        super().__init__(parent)
        self._preset = preset
        self._input_spec = input_spec
        self._output_spec = output_spec
        self._record_path = record_path
        self._stop_requested = False
        #: Set once the pipeline exists; the GUI polls it for meters. Written
        #: once from this thread, read from the GUI thread -- safe under the GIL.
        self.pipeline: DenoisePipeline | None = None
        self.engine: NoiseEngine | None = None

    def request_stop(self) -> None:
        """Safe to call at any point, including before the pipeline exists."""
        self._stop_requested = True
        pipe = self.pipeline
        if pipe is not None:
            pipe.stop()

    def run(self) -> None:
        try:
            try:
                self.engine = build_engine(self._preset)
            except EngineUnavailable as exc:
                self.failed.emit(str(exc))
                return

            if self._stop_requested:
                return

            self.pipeline = DenoisePipeline(
                self.engine,
                self._input_spec,
                self._output_spec,
                buffer_frames=self._preset.buffer_frames,
                target_frames=self._preset.target_frames,
                record_path=self._record_path,
                on_log=self.log.emit,
            )
            if self._stop_requested:
                return

            self.opened.emit()
            self.pipeline.run()
        except (PipelineError, dev.DeviceError) as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # a bug here must not take the window with it
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if self.engine is not None:
                try:
                    self.engine.close()
                except Exception:
                    pass


class LiveWorker(_PipelineWorker):
    """Mic -> denoise -> virtual cable."""

    def __init__(self, preset: Preset, input_spec, output_spec, parent=None) -> None:
        super().__init__(preset, input_spec, output_spec, None, parent)


class RecordWorker(_PipelineWorker):
    """Mic -> denoise -> WAV on disk.

    Writes to a temporary file. The window moves it wherever the user chooses
    once they stop, which is what makes "pick the name when you finish" work.
    """

    def __init__(self, preset: Preset, input_spec, temp_path: str, parent=None) -> None:
        super().__init__(preset, input_spec, None, temp_path, parent)
        self.temp_path = temp_path


class TestWorker(QThread):
    """Record a few seconds through the live pipeline, then play it back.

    This used to be a separate capture-process-play implementation, and that
    was a mistake: it opened the microphone with blocking reads and played the
    result through ``sd.play()`` on a single channel, so it sounded worse than
    live monitoring of the very same engine. Any bug fixed in one path stayed
    broken in the other.

    Now the recording half *is* :class:`DenoisePipeline` in record mode -- the
    same callbacks, ring buffer, DSP thread, clipping and limiting the Live tab
    uses -- and the playback half is :func:`micdenoise.playback.play_array`,
    which mirrors the pipeline's output stage. What you hear in the test is
    what the far end of a call hears, because it is the same code.
    """

    phase = Signal(str)             # human-readable stage
    done = Signal(object, int, dict)   # denoised audio, samplerate, summary
    failed = Signal(str)
    log = Signal(str)

    def __init__(self, preset: Preset, input_spec, playback_spec, temp_path: str,
                 seconds: float = 5.0, parent=None) -> None:
        super().__init__(parent)
        self._preset = preset
        self._input_spec = input_spec
        self._playback_spec = playback_spec
        self._temp_path = temp_path
        self._seconds = float(seconds)
        self._cancel = False
        #: Exposed so the window can drive the level meter from the same stats
        #: the Live tab reads. Set once recording starts.
        self.pipeline: DenoisePipeline | None = None

    def request_stop(self) -> None:
        self._cancel = True
        pipe = self.pipeline
        if pipe is not None:
            pipe.stop()

    def run(self) -> None:
        engine = None
        try:
            self.phase.emit("Loading engine...")
            try:
                engine = build_engine(self._preset)
            except EngineUnavailable as exc:
                self.failed.emit(str(exc))
                return
            if self._cancel:
                return

            sr = engine.sample_rate
            self.phase.emit("Recording... speak now")
            self.pipeline = DenoisePipeline(
                engine,
                self._input_spec,
                None,                       # record mode needs no output device
                buffer_frames=self._preset.buffer_frames,
                target_frames=self._preset.target_frames,
                record_path=self._temp_path,
                duration=self._seconds,
                reconnect=False,            # a short test should fail, not retry
                on_log=self.log.emit,
            )
            stats = self.pipeline.run()
            if self._cancel:
                return

            audio, file_sr = offline.load_audio(self._temp_path)
            if not len(audio):
                self.failed.emit("No audio was captured from the microphone.")
                return

            self.phase.emit("Playing back the denoised audio...")
            completed = playback.play_array(
                audio, file_sr, self._playback_spec,
                should_cancel=lambda: self._cancel,
            )
            if self._cancel or not completed:
                return
            self.done.emit(audio, file_sr, {
                "seconds": len(audio) / float(file_sr),
                "peak_in": stats.peak_in,
                "frames_in": stats.frames_in,
                "xruns": stats.input_overflows + stats.output_underflows,
                "drops": stats.buffer_drops,
            })
        except (PipelineError, dev.DeviceError, sd.PortAudioError) as exc:
            self.failed.emit(str(exc))
        except offline.AudioFileError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if engine is not None:
                try:
                    engine.close()
                except Exception:
                    pass


class FileWorker(QThread):
    """Denoise an audio file on disk into a temporary WAV."""

    progress = Signal(float)
    log = Signal(str)
    done = Signal(str, dict)     # temp output path, summary
    failed = Signal(str)

    def __init__(self, preset: Preset, src: str, dst: str, parent=None) -> None:
        super().__init__(parent)
        self._preset = preset
        self._src = src
        self._dst = dst
        self._cancel = False

    def request_stop(self) -> None:
        self._cancel = True

    def run(self) -> None:
        engine = None
        try:
            try:
                engine = build_engine(self._preset)
            except EngineUnavailable as exc:
                self.failed.emit(str(exc))
                return
            info = offline.denoise_file(
                self._src, self._dst, engine,
                progress=self.progress.emit,
                should_cancel=lambda: self._cancel,
                on_log=self.log.emit,
            )
            if self._cancel:
                return
            self.done.emit(self._dst, info)
        except offline.AudioFileError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if engine is not None:
                try:
                    engine.close()
                except Exception:
                    pass


def deepfilternet_installed() -> tuple[bool, str]:
    """Is DeepFilterNet importable? Returns (available, explanation).

    Checks for the modules rather than constructing the engine. Building one
    imports torch and loads model weights, which takes seconds -- far too slow
    to block the window opening, and awkward to do on a background thread
    because torch cannot be interrupted if the user closes the app mid-import.

    The trade is that a *present but broken* install reads as available here and
    only fails when the user actually starts it. That failure path already
    reports the real error, so the cost is one clear message at start time
    instead of a wrong label at launch.
    """
    import importlib.util

    for module, hint in (
        ("torch", "PyTorch is not installed"),
        ("df", "the deepfilternet package is not installed"),
    ):
        try:
            found = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            return False, f"not available: {hint}"
    return True, "available"
