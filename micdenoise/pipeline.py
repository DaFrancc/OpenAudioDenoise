"""The real-time audio path: mic -> denoiser -> virtual cable.

Structure
---------
Three threads, connected by two bounded ring buffers::

    [mic callback] --in_dq--> [DSP thread] --out_dq--> [cable callback]

Input and output are *separate* PortAudio streams rather than one duplex
stream, because they are different physical devices with independent clocks. A
duplex stream across two clocks either refuses to open or slowly drifts apart;
two streams plus a buffer between them lets us absorb the drift and, when the
buffer trends the wrong way, correct it explicitly (see ``_drift_correct``).

Denoising happens in the DSP thread, not in the mic callback. Missing an audio
callback deadline causes an audible glitch, and while RNNoise would fit
comfortably (~0.6 ms of a 10 ms budget), DeepFilterNet would not (~12 ms per
40 ms block, bursty). Keeping the model off the callback thread costs one frame
of latency and makes the engine's cost irrelevant to stream stability.

``collections.deque`` with ``maxlen`` is used instead of ``queue.Queue``: it
never blocks and takes no lock we could contend on inside a callback, and a full
deque drops its oldest item on append, which is the overrun behaviour we want
anyway.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass, field, fields

import numpy as np
import sounddevice as sd

from . import devices as dev
from .engines.base import NoiseEngine


@dataclass
class Stats:
    """Counters for the health of the stream. Ints only, so GIL-atomic."""

    frames_in: int = 0
    frames_out: int = 0
    input_overflows: int = 0      # PortAudio reported dropped input
    output_underflows: int = 0    # PortAudio reported starved output
    buffer_drops: int = 0         # our ring buffer overflowed (DSP too slow)
    buffer_starves: int = 0       # cable callback found nothing to play
    drift_drops: int = 0          # frames dropped to correct clock drift
    drift_pads: int = 0           # frames repeated to correct clock drift
    input_clips: int = 0
    output_clips: int = 0
    peak_in: float = 0.0
    peak_out: float = 0.0
    reconnects: int = 0
    proc_times: deque = field(default_factory=lambda: deque(maxlen=2000))

    def snapshot(self) -> "Stats":
        """A detached copy, safe to read from another thread.

        Every field is an int or a float, so each individual read is atomic
        under the GIL; copying them in one go just means a caller cannot see
        half of one update and half of the next.
        """
        copy = Stats(**{f: getattr(self, f) for f in _SCALAR_FIELDS})
        copy.proc_times = deque(self.proc_times, maxlen=self.proc_times.maxlen)
        return copy

    def mean_proc_ms(self) -> float:
        times = list(self.proc_times)
        return float(np.mean(times) * 1000.0) if times else 0.0

    def snapshot_line(self, engine: NoiseEngine, frame_ms: float, depth: int) -> str:
        times = list(self.proc_times)
        if times:
            arr = np.array(times) * 1000.0
            load = f"{arr.mean():.2f}/{np.percentile(arr, 95):.2f} ms (mean/p95, budget {frame_ms:.0f})"
            rtf = f"{arr.mean() / frame_ms:.2f}"
        else:
            load, rtf = "-", "-"
        prob = ""
        if engine.last_speech_prob is not None:
            prob = f" speech={engine.last_speech_prob:4.2f}"
        return (
            f"in {_dbfs(self.peak_in):>6.1f} dBFS  out {_dbfs(self.peak_out):>6.1f} dBFS{prob}  "
            f"buf {depth:>2}  load {load} rtf {rtf}  "
            f"xrun in/out {self.input_overflows}/{self.output_underflows}  "
            f"drop {self.buffer_drops} starve {self.buffer_starves} "
            f"drift -{self.drift_drops}/+{self.drift_pads}"
        )


#: Every Stats field except the proc_times deque, which needs copying by hand.
_SCALAR_FIELDS = tuple(f.name for f in fields(Stats) if f.name != "proc_times")


def _dbfs(peak: float) -> float:
    return 20.0 * np.log10(peak) if peak > 1e-9 else -120.0


class PipelineError(RuntimeError):
    pass


class _WaveSink:
    """16-bit PCM WAV writer used by --record.

    Opened once for the whole run, not once per session, so that reconnecting
    after a mic is unplugged appends to the recording instead of truncating it.
    """

    def __init__(self, path: str, samplerate: int, channels: int = 1) -> None:
        self.path = path
        self.samplerate = samplerate
        self._wav = wave.open(path, "wb")
        self._wav.setnchannels(channels)
        self._wav.setsampwidth(2)
        self._wav.setframerate(samplerate)
        self.frames_written = 0
        self._closed = False

    @property
    def seconds(self) -> float:
        return self.frames_written / float(self.samplerate)

    def write(self, frame: np.ndarray) -> None:
        pcm = (np.clip(frame, -1.0, 1.0) * 32767.0).astype("<i2")
        self._wav.writeframes(pcm.tobytes())
        self.frames_written += len(frame)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._wav.close()


class _StreamDied(Exception):
    """Internal: a stream stopped or the device went away; trigger reconnect."""


class DenoisePipeline:
    def __init__(
        self,
        engine: NoiseEngine,
        input_spec: str | int | None,
        output_spec: str | int | None,
        *,
        hostapi: str | None = None,
        samplerate: int | None = None,
        buffer_frames: int = 12,
        target_frames: int = 4,
        output_gain: float = 1.0,
        mix: float = 1.0,
        latency: str | float = "low",
        reconnect: bool = True,
        stats_interval: float = 0.0,
        clip_warn_interval: float = 3.0,
        duration: float = 0.0,
        record_path: str | None = None,
        on_log=None,
    ) -> None:
        self.duration = float(duration or 0.0)
        self.record_path = record_path
        #: True when writing to a file instead of an output device.
        self.recording = bool(record_path)
        self.engine = engine
        self.input_spec = input_spec
        self.output_spec = output_spec
        self.hostapi = hostapi
        self.samplerate = int(samplerate or engine.sample_rate)
        self.frame_size = engine.frame_size
        self.output_gain = float(output_gain)
        self.mix = float(np.clip(mix, 0.0, 1.0))
        self.latency = latency
        self.reconnect = reconnect
        self.stats_interval = stats_interval
        self.clip_warn_interval = clip_warn_interval
        self._log = on_log or (lambda msg: print(msg, file=sys.stderr, flush=True))

        if self.samplerate != engine.sample_rate:
            raise PipelineError(
                f"Engine {engine.name!r} requires {engine.sample_rate} Hz but "
                f"--samplerate {self.samplerate} was given."
            )

        # Ring buffers sized in frames. target_frames is the steady-state depth
        # we aim to keep in the output buffer: enough to ride out a late DSP
        # frame, small enough not to add pointless latency.
        self.buffer_frames = max(4, int(buffer_frames))
        self.target_frames = max(1, min(int(target_frames), self.buffer_frames - 2))

        self._in_dq: deque[np.ndarray] = deque(maxlen=self.buffer_frames)
        # When recording there is no output clock to stay in step with, only a
        # disk that can hiccup. Give the writer a couple of seconds of slack so
        # a stalled write costs latency rather than lost audio.
        out_cap = max(self.buffer_frames, 200) if self.recording else self.buffer_frames
        self._out_dq: deque[np.ndarray] = deque(maxlen=out_cap)
        self._sink: _WaveSink | None = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._stats = Stats()

        self._silence = np.zeros(self.frame_size, dtype=np.float32)
        self._primed = False
        self._last_input_time = 0.0
        self._last_clip_warn = 0.0
        self._stream_error: BaseException | None = None
        # Resolved device *names*, so a reconnect can re-find them after the
        # index list has been rebuilt.
        self._in_name: str | None = None
        self._out_name: str | None = None
        # Per-stream extra settings, decided when the format is checked. Not
        # None means the device only accepts our rate with Windows resampling
        # in the path, and the stream must be opened the same way it was
        # checked or the open fails.
        self._in_extra = None
        self._out_extra = None
        # True once streams have actually opened. Distinguishes "your flags are
        # wrong" (fail fast) from "the device went away" (worth retrying).
        self._ever_ran = False

    # ------------------------------------------------------------------ setup
    def _resolve(self) -> tuple[dev.Device, dev.Device, int]:
        in_dev = dev.resolve(self.input_spec, "input", self.hostapi)
        out_dev = dev.resolve(self.output_spec, "output", self.hostapi)
        out_ch = min(2, out_dev.max_output_channels) or 1
        self._in_extra = dev.check_samplerate(in_dev, "input", self.samplerate, 1)
        self._out_extra = dev.check_samplerate(out_dev, "output", self.samplerate, out_ch)
        return in_dev, out_dev, out_ch

    def _rate_note(self, device: dev.Device, extra) -> str:
        """Say so when Windows is resampling, rather than letting it be invisible.

        A converted stream is a working stream, but it is not free -- it costs a
        little latency and a little quality -- and it is worth knowing about
        when someone is chasing either.
        """
        if extra is None:
            return ""
        native = int(device.default_samplerate) if device.default_samplerate else 0
        src = f"{native} Hz" if native else "its own rate"
        return f"  [{src} -> {self.samplerate} Hz, converted by Windows]"

    # -------------------------------------------------------------- callbacks
    def _input_callback(self, indata, frames, time_info, status) -> None:
        self._last_input_time = time.monotonic()
        if status:
            if status.input_overflow:
                self._stats.input_overflows += 1
        mono = indata[:, 0]
        peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
        self._stats.peak_in = peak
        if peak >= 0.999:
            self._stats.input_clips += 1
        if len(self._in_dq) == self._in_dq.maxlen:
            self._stats.buffer_drops += 1
        # Must copy: PortAudio reuses this buffer after we return.
        self._in_dq.append(mono.copy())
        self._stats.frames_in += 1
        self._wake.set()

    def _output_callback(self, outdata, frames, time_info, status) -> None:
        if status and status.output_underflow:
            self._stats.output_underflows += 1

        if not self._primed:
            # Hold silence until the buffer has built up to its target depth,
            # otherwise we underrun continuously for the first few hundred ms.
            if len(self._out_dq) >= self.target_frames:
                self._primed = True
            else:
                outdata.fill(0.0)
                return

        try:
            frame = self._out_dq.popleft()
        except IndexError:
            self._stats.buffer_starves += 1
            outdata.fill(0.0)
            return

        n = min(len(frame), frames)
        outdata[:n] = frame[:n, None]
        if n < frames:
            outdata[n:] = 0.0
        self._stats.frames_out += 1

    # ------------------------------------------------------------- dsp thread
    def _drift_correct(self) -> bool:
        """Keep the output buffer near its target depth.

        The mic and the cable run off independent clocks. Even a few ppm of
        difference accumulates: the buffer creeps up (adding latency until it
        overflows) or down (until it starves). Correct by dropping a frame when
        we are too deep. Returns True if the caller should drop this frame.
        """
        if self.recording:
            # No second clock to drift against, and dropping frames here would
            # punch holes in the recording.
            return False
        depth = len(self._out_dq)
        if depth >= self.buffer_frames - 1:
            self._stats.drift_drops += 1
            return True
        return False

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Denoise one frame and apply mix, gain and limiting.

        Split out from the loop so it can be tested without threads or devices.
        """
        t0 = time.perf_counter()
        try:
            out = self.engine.process(frame)
        except Exception as exc:  # never let a model bug kill the audio path
            self._log(f"[warn] engine error, passing audio through: {exc}")
            out = frame
        self._stats.proc_times.append(time.perf_counter() - t0)

        if self.mix < 1.0:
            n = min(len(out), len(frame))
            out = out[:n] * self.mix + frame[:n] * (1.0 - self.mix)
        if self.output_gain != 1.0:
            out = out * self.output_gain

        peak = float(np.max(np.abs(out))) if len(out) else 0.0
        self._stats.peak_out = peak
        if peak >= 0.999:
            self._stats.output_clips += 1
            # Not in place: `out` may still be the engine's own buffer.
            out = np.clip(out, -1.0, 1.0)
            self._maybe_warn_clip(peak)

        return np.ascontiguousarray(out, dtype=np.float32)

    def _dsp_loop(self) -> None:
        while not self._stop.is_set():
            if not self._in_dq:
                self._wake.wait(0.05)
                self._wake.clear()
                continue
            try:
                frame = self._in_dq.popleft()
            except IndexError:
                continue

            out = self._process_frame(frame)
            if self._drift_correct():
                continue
            self._out_dq.append(out)

    def _record_loop(self, sink: _WaveSink) -> None:
        """Drain denoised frames to disk. Runs instead of the output stream."""
        while not self._stop.is_set():
            if not self._out_dq:
                time.sleep(0.005)
                continue
            try:
                frame = self._out_dq.popleft()
            except IndexError:
                continue
            try:
                sink.write(frame)
            except Exception as exc:
                self._log(f"[warn] could not write to {sink.path}: {exc}")
                return
            self._stats.frames_out += 1

    def _drain_to_sink(self, sink: _WaveSink) -> None:
        """Flush whatever is still buffered after the threads have stopped."""
        while self._out_dq:
            try:
                frame = self._out_dq.popleft()
            except IndexError:
                break
            try:
                sink.write(frame)
            except Exception:
                break
            self._stats.frames_out += 1

    def _maybe_warn_clip(self, peak: float) -> None:
        now = time.monotonic()
        if now - self._last_clip_warn < self.clip_warn_interval:
            return
        self._last_clip_warn = now
        src = "input" if self._stats.peak_in >= 0.999 else "output"
        extra = (
            " Lower the mic level in Windows Sound settings."
            if src == "input"
            else " Lower --output-gain."
        )
        self._log(
            f"[warn] {src} is clipping (peak {_dbfs(peak):.1f} dBFS, "
            f"{self._stats.input_clips} in / {self._stats.output_clips} out frames so far)."
            + extra
        )

    # ------------------------------------------------------------------- run
    def _finished(self, which: str):
        def _cb() -> None:
            if not self._stop.is_set():
                self._stream_error = _StreamDied(f"{which} stream stopped unexpectedly")
        return _cb

    def _begin_session(self) -> None:
        self._in_dq.clear()
        self._out_dq.clear()
        self._primed = False
        self._stream_error = None
        self._last_input_time = time.monotonic()
        self.engine.reset()

    def _open_input(self, in_dev: dev.Device):
        return sd.InputStream(
            device=in_dev.index,
            channels=1,
            samplerate=self.samplerate,
            blocksize=self.frame_size,
            dtype="float32",
            latency=self.latency,
            extra_settings=self._in_extra,
            callback=self._input_callback,
            finished_callback=self._finished("input"),
        )

    def _run_record_session(self) -> None:
        in_dev = dev.resolve(self.input_spec, "input", self.hostapi)
        self._in_extra = dev.check_samplerate(in_dev, "input", self.samplerate, 1)
        self._in_name = in_dev.name
        assert self._sink is not None

        self._log(f"  input : {in_dev.label()}{self._rate_note(in_dev, self._in_extra)}")
        self._log(f"  output: {self._sink.path} (16-bit WAV, {self.samplerate} Hz mono)")
        self._log(
            f"  engine: {self.engine.describe()}"
            + (f", mix {self.mix:.0%} wet" if self.mix < 1.0 else "")
        )

        self._begin_session()
        threads = [
            threading.Thread(target=self._dsp_loop, name="dsp", daemon=True),
            threading.Thread(target=self._record_loop, args=(self._sink,),
                             name="writer", daemon=True),
        ]
        for t in threads:
            t.start()

        try:
            with self._open_input(in_dev):
                self._ever_ran = True
                self._log("  recording. Ctrl+C to stop.")
                self._watchdog()
        finally:
            self._stop_threads(threads)
            self._drain_to_sink(self._sink)

    def _run_session(self) -> None:
        if self.recording:
            self._run_record_session()
            return

        in_dev, out_dev, out_ch = self._resolve()
        self._in_name, self._out_name = in_dev.name, out_dev.name

        self._log(f"  input : {in_dev.label()}{self._rate_note(in_dev, self._in_extra)}")
        self._log(
            f"  output: {out_dev.label()}  [{out_ch} ch]"
            f"{self._rate_note(out_dev, self._out_extra)}"
        )
        self._log(
            f"  engine: {self.engine.describe()}"
            + (f", mix {self.mix:.0%} wet" if self.mix < 1.0 else "")
        )

        self._begin_session()
        dsp = threading.Thread(target=self._dsp_loop, name="dsp", daemon=True)
        dsp.start()

        try:
            with self._open_input(in_dev), sd.OutputStream(
                device=out_dev.index,
                channels=out_ch,
                samplerate=self.samplerate,
                blocksize=self.frame_size,
                dtype="float32",
                latency=self.latency,
                extra_settings=self._out_extra,
                callback=self._output_callback,
                finished_callback=self._finished("output"),
            ):
                self._ever_ran = True
                buf_ms = self.target_frames * self.engine.frame_ms
                self._log(
                    f"  running. buffer target {self.target_frames} frames "
                    f"(~{buf_ms:.0f} ms), added latency ~"
                    f"{self.engine.latency_ms + buf_ms + self.engine.frame_ms:.0f} ms total."
                )
                self._log("  Ctrl+C to stop.")
                self._watchdog()
        finally:
            self._stop_threads([dsp])

    def _stop_threads(self, threads: list[threading.Thread]) -> None:
        self._stop.set()
        self._wake.set()
        for t in threads:
            t.join(timeout=2.0)
        self._stop.clear()

    def _stop_dsp(self, dsp: threading.Thread) -> None:
        self._stop_threads([dsp])

    # ------------------------------------------------------------ observation
    def stats(self) -> Stats:
        """A detached copy of the live counters. Safe from any thread.

        Front ends that poll (the GUI meters, at ~30 Hz) use this instead of
        touching ``_stats``, which the audio and DSP threads mutate constantly.
        """
        return self._stats.snapshot()

    def buffer_depth(self) -> int:
        """Frames currently queued for output. Rising means the DSP is behind."""
        return len(self._out_dq)

    def recorded_seconds(self) -> float:
        """Audio actually written to disk in record mode. 0.0 otherwise.

        Read from the sink rather than timed by the caller, so a stalled write
        or a mid-run reconnect shows up as a shorter file instead of being
        papered over by a wall clock that kept counting.
        """
        sink = self._sink
        return sink.seconds if sink is not None else 0.0

    def is_running(self) -> bool:
        return self._ever_ran and not self._stop.is_set()

    def _watchdog(self) -> None:
        """Poll for trouble while the streams run in PortAudio's threads."""
        next_stats = time.monotonic() + self.stats_interval if self.stats_interval else None
        stall_after = max(2.0, 40 * self.engine.frame_ms / 1000.0)
        deadline = time.monotonic() + self.duration if self.duration else None

        while not self._stop.is_set():
            time.sleep(0.2)
            if deadline and time.monotonic() >= deadline:
                self._log(f"  reached --duration {self.duration:g}s, stopping.")
                return
            if self._stream_error is not None:
                raise self._stream_error

            # A device that vanishes usually stops calling us rather than
            # raising, so treat silence from the mic as a dead stream.
            since = time.monotonic() - self._last_input_time
            if since > stall_after:
                raise _StreamDied(
                    f"no audio from the input device for {since:.1f}s (unplugged?)"
                )

            if next_stats and time.monotonic() >= next_stats:
                next_stats = time.monotonic() + self.stats_interval
                self._log(
                    "  "
                    + self._stats.snapshot_line(
                        self.engine, self.engine.frame_ms, len(self._out_dq)
                    )
                )

    def run(self) -> Stats:
        """Run until Ctrl+C, reconnecting on device loss if enabled."""
        if self.recording and self._sink is None:
            try:
                self._sink = _WaveSink(self.record_path, self.samplerate)
            except OSError as exc:
                raise PipelineError(f"cannot open {self.record_path} for writing: {exc}") from exc
        try:
            return self._run_forever()
        finally:
            if self._sink is not None:
                self._sink.close()
                if self._sink.frames_written:
                    self._log(
                        f"  wrote {self._sink.path}: {self._sink.seconds:.1f}s "
                        f"({self._sink.frames_written} samples)"
                    )
                else:
                    # Nothing was ever captured -- usually the device failed to
                    # open. Don't leave an empty file behind looking like a
                    # successful but silent recording.
                    try:
                        os.remove(self._sink.path)
                    except OSError:
                        pass

    def _run_forever(self) -> Stats:
        backoff = 1.0
        while True:
            try:
                self._run_session()
                return self._stats
            except KeyboardInterrupt:
                raise
            except (_StreamDied, sd.PortAudioError, dev.DeviceError) as exc:
                if not self.reconnect:
                    raise PipelineError(str(exc)) from exc
                if not self._ever_ran:
                    # Nothing ever opened, so this is a bad device selection or
                    # an unsupported format -- retrying cannot fix it, and
                    # looping forever hides the real error from the user.
                    raise PipelineError(str(exc)) from exc
                self._stats.reconnects += 1
                self._log(f"[warn] {exc}")
                self._log(f"[warn] reconnecting in {backoff:.0f}s (attempt {self._stats.reconnects})…")
                try:
                    time.sleep(backoff)
                except KeyboardInterrupt:
                    raise
                backoff = min(backoff * 2, 10.0)
                try:
                    dev.refresh()
                except Exception as refresh_exc:
                    self._log(f"[warn] device refresh failed: {refresh_exc}")
                # Prefer re-finding the same devices by name over stale indices.
                if self._in_name:
                    self.input_spec = self._in_name
                if self._out_name:
                    self.output_spec = self._out_name
            else:  # pragma: no cover - defensive
                backoff = 1.0

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
