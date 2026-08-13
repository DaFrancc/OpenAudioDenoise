#!/usr/bin/env python3
"""Test suite for micdenoise.

Runs standalone (``python tests.py``) with no third-party test runner, and also
works under pytest if you have it. Everything here is hardware-independent: the
pipeline tests drive the audio callbacks directly rather than opening devices,
so this suite passes on a machine with no microphone and no VB-Cable.
"""

from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from micdenoise import devices as dev
from micdenoise import offline
from micdenoise.cli import apply_config, build_parser, _synth_speechlike
from micdenoise.engines import REGISTRY, create_engine, probe_engines
from micdenoise.engines.base import EngineUnavailable
from micdenoise.engines.passthrough import PassthroughEngine
from micdenoise.gui import quality
from micdenoise.pipeline import DenoisePipeline


class Skip(Exception):
    """Raised to skip a test that needs an unavailable optional dependency."""


def rms_db(a: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(a.astype(np.float64) ** 2)) + 1e-12))


def available_engines() -> list[str]:
    return [name for name, ok, _ in probe_engines() if ok]


class FakeStatus:
    """Stand-in for sounddevice.CallbackFlags."""

    def __init__(self, input_overflow=False, output_underflow=False):
        self.input_overflow = input_overflow
        self.output_underflow = output_underflow

    def __bool__(self):
        return self.input_overflow or self.output_underflow


def make_pipeline(engine_name="passthrough", **kw) -> DenoisePipeline:
    engine = create_engine(engine_name)
    return DenoisePipeline(engine, None, None, **kw)


# ------------------------------------------------------------------- engines
def test_every_engine_honours_the_interface():
    for name in REGISTRY:
        try:
            engine = create_engine(name)
        except EngineUnavailable:
            continue  # optional backend not installed here
        try:
            n = engine.frame_size
            frame = (np.random.default_rng(0).standard_normal(n) * 0.1).astype(np.float32)
            out = engine.process(frame)
            assert len(out) == n, f"{name}: got {len(out)} samples, expected {n}"
            assert np.isfinite(out).all(), f"{name}: produced non-finite samples"
            assert np.max(np.abs(out)) <= 4.0, f"{name}: output wildly out of range"
            assert engine.frame_ms > 0 and engine.block_ms >= engine.frame_ms
            engine.reset()
            out2 = engine.process(frame)
            assert len(out2) == n
        finally:
            engine.close()
            engine.close()  # must be idempotent


def test_engine_does_not_mutate_caller_buffer():
    """An engine may return its input, but must never modify it in place.

    The pipeline hands engines a frame it still owns; silently rewriting it
    would corrupt the dry signal used by --mix.
    """
    for name in REGISTRY:
        try:
            engine = create_engine(name)
        except EngineUnavailable:
            continue
        try:
            n = engine.frame_size
            frame = (np.random.default_rng(2).standard_normal(n) * 0.2).astype(np.float32)
            before = frame.copy()
            engine.process(frame)
            assert np.array_equal(frame, before), f"{name}: mutated the caller's buffer"
        finally:
            engine.close()


def test_passthrough_is_exactly_identity():
    engine = create_engine("passthrough")
    try:
        frame = (np.random.default_rng(1).standard_normal(engine.frame_size) * 0.3).astype(np.float32)
        assert np.array_equal(engine.process(frame), frame)
    finally:
        engine.close()


def test_rnnoise_suppresses_broadband_noise():
    try:
        engine = create_engine("rnnoise")
    except EngineUnavailable as exc:
        raise Skip(str(exc).splitlines()[0])
    try:
        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(48000 * 2) * 0.06).astype(np.float32)
        n = engine.frame_size
        out = np.concatenate(
            [engine.process(noise[i : i + n]).copy() for i in range(0, len(noise) - n + 1, n)]
        )
        reduction = rms_db(out) - rms_db(noise)
        assert reduction < -20.0, f"expected strong suppression, got {reduction:.1f} dB"
    finally:
        engine.close()


def test_spectral_engine_preserves_a_clean_tone():
    engine = create_engine("spectral")
    try:
        sr, n = engine.sample_rate, engine.frame_size
        t = np.arange(sr) / sr
        tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        out = np.concatenate(
            [engine.process(tone[i : i + n]).copy() for i in range(0, len(tone) - n + 1, n)]
        )
        # Skip the priming frame and compare against the latency-shifted input.
        delay = n
        m = min(len(out) - delay, len(tone) - delay)
        a, b = out[delay : delay + m], tone[: m]
        corr = float(np.corrcoef(a, b)[0, 1])
        assert corr > 0.9, f"tone badly distorted, correlation {corr:.3f}"
    finally:
        engine.close()


def test_engines_tolerate_a_short_final_frame():
    for name in REGISTRY:
        try:
            engine = create_engine(name)
        except EngineUnavailable:
            continue
        try:
            short = np.zeros(engine.frame_size // 3, dtype=np.float32)
            out = engine.process(short)
            assert len(out) == len(short), f"{name}: short frame changed length"
            assert np.isfinite(out).all()
        finally:
            engine.close()


def test_unknown_engine_is_rejected():
    try:
        create_engine("nope")
    except EngineUnavailable as exc:
        assert "nope" in str(exc)
    else:
        raise AssertionError("expected EngineUnavailable")


# ------------------------------------------------------------------- devices
def test_device_listing_renders():
    text = dev.format_device_table()
    assert "idx" in text and "host api" in text


def test_resolve_by_index_and_name():
    inputs = dev.devices_for("input")
    if not inputs:
        raise Skip("no input devices on this machine")
    target = inputs[0]
    assert dev.resolve(target.index, "input").index == target.index
    assert dev.resolve(str(target.index), "input").index == target.index
    resolved = dev.resolve(target.name, "input")
    assert target.name.lower() in resolved.name.lower()


def test_resolve_rejects_unknown_and_wrong_kind():
    try:
        dev.resolve("definitely-not-a-device-xyz", "input")
    except dev.DeviceError:
        pass
    else:
        raise AssertionError("expected DeviceError for unknown name")

    outputs = dev.devices_for("output")
    only_out = [d for d in outputs if d.max_input_channels == 0]
    if only_out:
        try:
            dev.resolve(only_out[0].index, "input")
        except dev.DeviceError as exc:
            assert "no input channels" in str(exc).lower()
        else:
            raise AssertionError("expected DeviceError selecting an output as input")


def test_resolve_reports_ambiguity_instead_of_guessing():
    """A name matching several devices on one host API must not silently pick one."""
    from collections import Counter

    inputs = dev.devices_for("input")
    counts = Counter((d.name.lower(), d.hostapi) for d in inputs)
    dupe = next((key for key, c in counts.items() if c > 1), None)
    if dupe is None:
        raise Skip("no ambiguous device names on this machine")
    try:
        dev.resolve(dupe[0], "input", hostapi=dupe[1])
    except dev.DeviceError as exc:
        assert "several" in str(exc).lower()
    else:
        raise AssertionError("expected DeviceError for an ambiguous name")


# ------------------------------------------------------------- sample rates
def _fake_device(rate: float = 44100.0, hostapi: str = dev.ACTIVE_HOSTAPI) -> dev.Device:
    return dev.Device(index=7, name="USB MIC", hostapi=hostapi,
                      max_input_channels=1, max_output_channels=0,
                      default_samplerate=rate)


def _with_fake_check(fn):
    """Run `fn` with sounddevice's input-format check replaced. Restores it."""
    import sounddevice as sd

    original = sd.check_input_settings
    sd.check_input_settings = fn
    try:
        result = dev.check_samplerate(_fake_device(), "input", 48000, 1)
    finally:
        sd.check_input_settings = original
    return result


def test_matching_samplerate_is_opened_without_conversion():
    """When the device takes the rate as-is, nothing is inserted in the path."""
    calls = []

    def check(device=None, channels=None, samplerate=None, extra_settings=None):
        calls.append(extra_settings)

    assert _with_fake_check(check) is None
    assert calls == [None], "a working format must not be re-checked with a converter"


def test_refused_samplerate_falls_back_to_wasapi_conversion():
    """A 44.1 kHz mic must end up usable, not reported as an error.

    This is the "Invalid sample rate [PaErrorCode -9997]" case: WASAPI shared
    mode refuses any rate but the device's own, and the engines only run at
    48 kHz, so without conversion the two cannot meet.
    """
    import sounddevice as sd

    if getattr(sd, "WasapiSettings", None) is None:
        raise Skip("WASAPI auto-convert is Windows-only")

    calls = []

    def check(device=None, channels=None, samplerate=None, extra_settings=None):
        calls.append(extra_settings)
        if extra_settings is None:
            raise sd.PortAudioError("Invalid sample rate [PaErrorCode -9997]")

    extra = _with_fake_check(check)
    assert len(calls) == 2 and calls[0] is None, "direct format must be tried first"
    # The stream has to be opened exactly as it was checked, so the settings
    # object must come back rather than just a boolean.
    assert extra is not None and extra is calls[1]


def test_unconvertible_samplerate_still_explains_itself():
    """If even conversion fails, say what rate the device wants."""
    import sounddevice as sd

    def check(device=None, channels=None, samplerate=None, extra_settings=None):
        raise sd.PortAudioError("Invalid sample rate [PaErrorCode -9997]")

    try:
        _with_fake_check(check)
    except dev.DeviceError as exc:
        assert "44100" in str(exc), "the hint must name the rate the device runs at"
        assert "48000" in str(exc)
    else:
        raise AssertionError("expected DeviceError when no format works")


def test_non_wasapi_devices_are_not_offered_wasapi_settings():
    """MME resamples on its own; handing it WasapiSettings would just error."""
    assert dev.wasapi_autoconvert(_fake_device(hostapi="MME")) is None


# -------------------------------------------------------------------- config
def test_config_file_fills_gaps_but_flags_win():
    parser = build_parser()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "c.json"
        cfg.write_text(json.dumps({"engine": "spectral", "mix": 0.5, "stats": 7.0}))

        argv = ["--config", str(cfg)]
        args = parser.parse_args(argv)
        apply_config(args, parser, argv)
        assert args.engine == "spectral" and args.mix == 0.5 and args.stats == 7.0

        argv = ["--config", str(cfg), "--engine", "rnnoise"]
        args = parser.parse_args(argv)
        apply_config(args, parser, argv)
        assert args.engine == "rnnoise", "explicit flag must beat the config file"
        assert args.mix == 0.5, "unspecified options should still come from the file"


def test_config_rejects_unknown_keys():
    parser = build_parser()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "c.json"
        cfg.write_text(json.dumps({"not_an_option": 1}))
        argv = ["--config", str(cfg)]
        args = parser.parse_args(argv)
        try:
            apply_config(args, parser, argv)
        except SystemExit:
            pass  # argparse.error exits; that is the intended behaviour
        else:
            raise AssertionError("expected the parser to reject an unknown key")


# ------------------------------------------------------------------ pipeline
def test_input_callback_copies_the_buffer():
    p = make_pipeline()
    try:
        buf = np.full((p.frame_size, 1), 0.5, dtype=np.float32)
        p._input_callback(buf, p.frame_size, None, FakeStatus())
        buf.fill(-1.0)  # PortAudio reuses the buffer after the callback returns
        assert p._in_dq and float(p._in_dq[0][0]) == 0.5, "input frame was not copied"
    finally:
        p.engine.close()


def test_ring_buffer_overflow_is_counted_not_fatal():
    p = make_pipeline(buffer_frames=4)
    try:
        buf = np.zeros((p.frame_size, 1), dtype=np.float32)
        for _ in range(20):
            p._input_callback(buf, p.frame_size, None, FakeStatus())
        assert len(p._in_dq) == 4, "deque should be bounded"
        assert p._stats.buffer_drops > 0, "overflow should be counted"
        assert p._stats.frames_in == 20
    finally:
        p.engine.close()


def test_output_callback_primes_then_plays_and_counts_starves():
    p = make_pipeline(buffer_frames=8, target_frames=3)
    try:
        out = np.full((p.frame_size, 2), 7.0, dtype=np.float32)

        # Below target: must emit silence, not partial audio.
        p._out_dq.append(np.full(p.frame_size, 0.4, dtype=np.float32))
        p._output_callback(out, p.frame_size, None, FakeStatus())
        assert not out.any(), "should output silence while priming"
        assert not p._primed

        for _ in range(3):
            p._out_dq.append(np.full(p.frame_size, 0.4, dtype=np.float32))
        p._output_callback(out, p.frame_size, None, FakeStatus())
        assert p._primed and np.allclose(out, 0.4), "should play once primed"
        # Mono must be fanned out to every output channel.
        assert np.allclose(out[:, 0], out[:, 1])

        p._out_dq.clear()
        starves = p._stats.buffer_starves
        p._output_callback(out, p.frame_size, None, FakeStatus())
        assert p._stats.buffer_starves == starves + 1
        assert not out.any(), "starved output must be silence"
    finally:
        p.engine.close()


def test_portaudio_xrun_flags_are_recorded():
    p = make_pipeline()
    try:
        buf = np.zeros((p.frame_size, 1), dtype=np.float32)
        p._input_callback(buf, p.frame_size, None, FakeStatus(input_overflow=True))
        assert p._stats.input_overflows == 1
        out = np.zeros((p.frame_size, 2), dtype=np.float32)
        p._output_callback(out, p.frame_size, None, FakeStatus(output_underflow=True))
        assert p._stats.output_underflows == 1
    finally:
        p.engine.close()


def test_drift_correction_drops_when_buffer_is_full():
    p = make_pipeline(buffer_frames=6)
    try:
        for _ in range(5):
            p._out_dq.append(np.zeros(p.frame_size, dtype=np.float32))
        assert p._drift_correct() is True
        assert p._stats.drift_drops == 1
        p._out_dq.clear()
        assert p._drift_correct() is False
    finally:
        p.engine.close()


def test_clipping_is_detected_and_limited():
    p = make_pipeline(output_gain=10.0)
    try:
        loud = np.full(p.frame_size, 0.5, dtype=np.float32)
        out = p._process_frame(loud)
        assert p._stats.output_clips > 0, "clipping should be counted"
        assert np.max(np.abs(out)) <= 1.0, "output must be limited to full scale"
        assert np.array_equal(loud, np.full(p.frame_size, 0.5, dtype=np.float32)), \
            "limiting must not corrupt the caller's frame"
    finally:
        p.engine.close()


def test_mix_blends_wet_and_dry():
    engine = create_engine("passthrough")
    p = DenoisePipeline(engine, None, None, mix=0.25)
    try:
        frame = np.full(p.frame_size, 0.8, dtype=np.float32)
        # passthrough means wet == dry, so any blend returns the same signal
        assert np.allclose(p._process_frame(frame), 0.8, atol=1e-6)
    finally:
        engine.close()


def test_engine_failure_falls_back_to_passthrough():
    """A model that throws must not take the audio path down with it."""

    class Exploding(create_engine("passthrough").__class__):
        name = "exploding"

        def process(self, frame):
            raise RuntimeError("boom")

    engine = Exploding()
    logged: list[str] = []
    p = DenoisePipeline(engine, None, None, on_log=logged.append)
    try:
        frame = np.full(p.frame_size, 0.3, dtype=np.float32)
        out = p._process_frame(frame)
        assert np.allclose(out, 0.3), "audio should keep flowing after an engine error"
        assert any("engine error" in m for m in logged)
    finally:
        engine.close()


def test_pipeline_rejects_samplerate_mismatch():
    engine = create_engine("rnnoise") if "rnnoise" in available_engines() else create_engine("passthrough")
    try:
        DenoisePipeline(engine, None, None, samplerate=engine.sample_rate + 1000)
    except Exception as exc:
        assert "requires" in str(exc) or "Hz" in str(exc)
    else:
        raise AssertionError("expected a sample-rate mismatch to be rejected")
    finally:
        engine.close()


# ------------------------------------------------------------------ recording
def test_wave_sink_roundtrips_audio():
    from micdenoise.pipeline import _WaveSink

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out.wav"
        sink = _WaveSink(str(path), 48000)
        tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(4800) / 48000)).astype(np.float32)
        sink.write(tone)
        assert abs(sink.seconds - 0.1) < 1e-6
        sink.close()
        sink.close()  # idempotent

        import wave as _wave

        with _wave.open(str(path), "rb") as w:
            assert w.getnchannels() == 1 and w.getsampwidth() == 2
            assert w.getframerate() == 48000 and w.getnframes() == 4800
            got = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32767.0
        assert np.max(np.abs(got - tone)) < 1e-3, "audio did not survive the round trip"


def test_wave_sink_limits_instead_of_wrapping():
    """Out-of-range samples must clamp; int16 overflow would sound like noise."""
    from micdenoise.pipeline import _WaveSink

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "loud.wav"
        sink = _WaveSink(str(path), 48000)
        sink.write(np.array([3.0, -3.0, 0.0], dtype=np.float32))
        sink.close()
        import wave as _wave

        with _wave.open(str(path), "rb") as w:
            got = np.frombuffer(w.readframes(w.getnframes()), "<i2")
        assert got[0] == 32767 and got[1] == -32767, f"expected clamping, got {got}"


def test_record_mode_disables_drift_dropping():
    """Dropping frames is right for a live device, wrong for a recording."""
    with tempfile.TemporaryDirectory() as tmp:
        engine = create_engine("passthrough")
        p = DenoisePipeline(engine, None, None, buffer_frames=6,
                            record_path=str(Path(tmp) / "r.wav"))
        try:
            assert p.recording
            for _ in range(p._out_dq.maxlen):
                p._out_dq.append(np.zeros(p.frame_size, dtype=np.float32))
            assert p._drift_correct() is False, "must not drop frames while recording"
            assert p._stats.drift_drops == 0
            assert p._out_dq.maxlen >= 200, "recording needs slack for disk hiccups"
        finally:
            engine.close()


def test_record_writer_drains_the_buffer():
    from micdenoise.pipeline import _WaveSink

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "drain.wav"
        engine = create_engine("passthrough")
        p = DenoisePipeline(engine, None, None, record_path=str(path))
        try:
            sink = _WaveSink(str(path), p.samplerate)
            for _ in range(5):
                p._out_dq.append(np.full(p.frame_size, 0.25, dtype=np.float32))
            p._drain_to_sink(sink)
            assert not p._out_dq, "drain should empty the buffer"
            assert p._stats.frames_out == 5
            assert sink.frames_written == 5 * p.frame_size
            sink.close()
        finally:
            engine.close()


def test_startup_failure_fails_fast_instead_of_retrying():
    """A bad device selection can never be fixed by retrying; it must not loop."""
    import time

    from micdenoise.pipeline import PipelineError

    engine = create_engine("passthrough")
    p = DenoisePipeline(engine, "definitely-not-a-device-xyz", None, reconnect=True)
    try:
        started = time.monotonic()
        try:
            p.run()
        except (PipelineError, dev.DeviceError):
            pass
        else:
            raise AssertionError("expected an unresolvable device to raise")
        assert time.monotonic() - started < 5.0, "should fail fast, not back off forever"
    finally:
        engine.close()


def test_failed_recording_leaves_no_empty_file():
    from micdenoise.pipeline import PipelineError

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "never.wav"
        engine = create_engine("passthrough")
        p = DenoisePipeline(engine, "definitely-not-a-device-xyz", None,
                            record_path=str(path), reconnect=True)
        try:
            try:
                p.run()
            except (PipelineError, dev.DeviceError):
                pass
            assert not path.exists(), "an empty recording should be cleaned up"
        finally:
            engine.close()


def test_record_and_output_flags_conflict():
    parser = build_parser()
    import contextlib
    import io

    with contextlib.redirect_stderr(io.StringIO()):
        for argv in (["--record", "a.wav", "--output", "3"],
                     ["--record", "a.wav", "--process-file", "i.wav", "o.wav"]):
            try:
                from micdenoise.cli import main as cli_main

                cli_main(argv)
            except SystemExit as exc:
                assert exc.code != 0
            else:
                raise AssertionError(f"expected {argv} to be rejected")


# ------------------------------------------------------------------- signals
def test_synthetic_signal_has_speech_and_gaps():
    clean, voiced = _synth_speechlike(seconds=3.0)
    assert 0.2 < voiced.mean() < 0.9, "test signal should contain both speech and silence"
    assert np.max(np.abs(clean)) > 0.05
    assert np.isfinite(clean).all()
    assert rms_db(clean[voiced]) > rms_db(clean[~voiced]) + 10


# --------------------------------------------------------- offline processing
class _DelayedBlockEngine(PassthroughEngine):
    """A passthrough that buffers `block` frames before emitting anything.

    Stands in for DeepFilterNet, which is optional and slow to load, so the
    delay-compensation logic can be tested on every machine.
    """

    name = "delayed-block"

    def __init__(self, frames_per_block=4, **kw):
        super().__init__(**kw)
        self._per_block = frames_per_block
        self._pending: list[np.ndarray] = []
        self._fifo: list[np.ndarray] = []

    @property
    def output_delay_samples(self) -> int:
        return (self._per_block - 1) * self.frame_size

    def process(self, frame):
        self._pending.append(np.asarray(frame, dtype=np.float32).copy())
        if len(self._pending) >= self._per_block:
            self._fifo.extend(self._pending)
            self._pending = []
        if self._fifo:
            return self._fifo.pop(0)
        return np.zeros(len(frame), dtype=np.float32)


def test_offline_preserves_length_and_content():
    rng = np.random.default_rng(3)
    audio = rng.standard_normal(48000 * 2 + 137).astype(np.float32) * 0.2
    with create_engine("passthrough") as engine:
        out = offline.process_array(engine, audio)
    assert len(out) == len(audio), f"{len(out)} != {len(audio)}"
    assert np.allclose(out, audio, atol=1e-6)


def test_offline_undoes_block_engine_delay():
    """A block engine's priming silence must not shift the file in time."""
    rng = np.random.default_rng(4)
    audio = rng.standard_normal(48000).astype(np.float32) * 0.2
    with _DelayedBlockEngine(frames_per_block=4) as engine:
        out = offline.process_array(engine, audio)
    assert len(out) == len(audio)
    # Without the correction the first 1440 samples would be silence.
    assert np.allclose(out, audio, atol=1e-6), (
        f"misaligned: first sample {out[0]} vs {audio[0]}"
    )


def test_offline_cancel_returns_partial_audio():
    audio = np.ones(48000, dtype=np.float32) * 0.1
    state = {"n": 0}

    def cancel() -> bool:
        state["n"] += 1
        return state["n"] > 10

    with create_engine("passthrough") as engine:
        out = offline.process_array(engine, audio, should_cancel=cancel)
    assert 0 < len(out) < len(audio)


def test_offline_file_roundtrip_and_resample():
    rng = np.random.default_rng(5)
    audio = (rng.standard_normal(24000) * 0.2).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        src = str(Path(tmp) / "in.wav")
        dst = str(Path(tmp) / "out.wav")
        offline.write_wav(src, audio, 24000)   # half the engine rate

        loaded, sr = offline.load_audio(src)
        assert sr == 24000
        assert len(loaded) == len(audio)

        with create_engine("passthrough") as engine:
            info = offline.denoise_file(src, dst, engine)
        assert info["source_samplerate"] == 24000
        assert info["samplerate"] == 48000
        # Resampled 2x, so roughly double the samples.
        assert abs(info["samples"] - 2 * len(audio)) < 4


def test_offline_rejects_a_missing_file():
    with create_engine("passthrough") as engine:
        try:
            offline.denoise_file("no-such-file.wav", "out.wav", engine)
        except offline.AudioFileError:
            pass
        else:
            raise AssertionError("expected AudioFileError")


def test_stats_snapshot_is_detached_from_the_live_counters():
    pipe = make_pipeline()
    pipe._stats.frames_in = 7
    pipe._stats.peak_in = 0.5
    snap = pipe.stats()
    pipe._stats.frames_in = 99
    pipe._stats.peak_in = 0.9
    assert snap.frames_in == 7, "snapshot must not track later mutations"
    assert snap.peak_in == 0.5
    assert pipe.stats().frames_in == 99


def test_quality_presets_degrade_when_deepfilternet_is_missing():
    for index, preset in enumerate(quality.PRESETS):
        chosen, note = quality.resolve(index, dfn_available=False)
        assert chosen.engine != "deepfilternet", chosen.engine
        if preset.engine == "deepfilternet":
            assert note, "a downgrade must be explained to the user"
        else:
            assert note is None
            assert chosen.key == preset.key
    # With DFN present every position is honoured as written.
    for index, preset in enumerate(quality.PRESETS):
        chosen, note = quality.resolve(index, dfn_available=True)
        assert chosen.key == preset.key and note is None


def test_quality_presets_are_ordered_and_buffered_sanely():
    rtfs = [p.approx_rtf for p in quality.PRESETS]
    assert rtfs == sorted(rtfs, reverse=True), "slider must go heavy -> light"
    for preset in quality.PRESETS:
        # The pipeline clamps target to buffer-2; presets should not rely on it.
        assert preset.buffer_frames >= preset.target_frames + 2, preset.key


def test_gui_start_flag_parses_and_leaves_qt_options_alone():
    from micdenoise.gui import parse_args

    args, qt_argv = parse_args(["denoise_gui.py"])
    assert args.start is False
    assert qt_argv == ["denoise_gui.py"]

    args, qt_argv = parse_args(["denoise_gui.py", "--start"])
    assert args.start is True
    # --start is ours; QApplication must not be handed an option it will
    # complain about, and argv[0] has to survive.
    assert qt_argv == ["denoise_gui.py"]

    # Qt spells its own options with one dash. A short "-s" for --start would
    # let argparse strip the "s" and pass Qt a corrupted "-tyle".
    args, qt_argv = parse_args(["denoise_gui.py", "--start", "-style", "fusion"])
    assert args.start is True
    assert qt_argv == ["denoise_gui.py", "-style", "fusion"]


# ------------------------------------------------------- device list filtering
def test_selectable_devices_are_real_connected_and_unique():
    for kind in ("input", "output"):
        everything = dev.devices_for(kind)
        picked = dev.selectable_devices(kind)
        if not everything:
            continue
        assert picked, f"no selectable {kind} devices from {len(everything)}"

        indices = {d.index for d in everything}
        assert all(d.index in indices for d in picked), "must be a subset"

        names = [d.name.lower() for d in picked]
        assert len(names) == len(set(names)), f"duplicate {kind} names: {names}"

        for d in picked:
            assert not dev._is_router(d.name), f"router leaked through: {d.name}"

        # Where WASAPI exists it is the only source, so the list reflects what
        # is plugged in right now rather than MME's stale cache.
        if any(d.hostapi == dev.ACTIVE_HOSTAPI for d in everything):
            assert all(d.hostapi == dev.ACTIVE_HOSTAPI for d in picked)
            assert len(picked) <= len(everything)


def test_selectable_devices_falls_back_without_wasapi():
    """With WASAPI absent, dedupe by name and drop the pseudo-devices."""
    fake = [
        dev.Device(0, "Microsoft Sound Mapper - Input", "MME", 2, 0, 44100.0),
        dev.Device(1, "Microphone (USB)", "MME", 2, 0, 44100.0),
        dev.Device(2, "Microphone (USB)", "Windows DirectSound", 2, 0, 44100.0),
        dev.Device(3, "Line In", "Windows WDM-KS", 2, 0, 44100.0),
    ]
    original = dev.devices_for
    dev.devices_for = lambda kind: fake
    try:
        picked = dev.selectable_devices("input")
    finally:
        dev.devices_for = original

    names = [d.name for d in picked]
    assert "Microsoft Sound Mapper - Input" not in names, names
    assert names.count("Microphone (USB)") == 1, names
    assert "Line In" in names, names
    # DirectSound outranks WDM-KS, so the surviving duplicate is that one.
    usb = next(d for d in picked if d.name == "Microphone (USB)")
    assert usb.hostapi == "Windows DirectSound", usb.hostapi


def test_names_match_tolerates_mme_truncation():
    # MME truncates to 31 characters; the same speakers under WASAPI keep the
    # full name. These must be recognised as one device.
    assert dev.names_match("VG27A (NVIDIA High Definition A",
                           "VG27A (NVIDIA High Definition Audio)")
    assert dev.names_match("Microphone (CMTECK)", "Microphone (CMTECK)")
    assert dev.names_match("microphone (cmteck)", "Microphone (CMTECK)")
    # Genuinely different hardware must not collapse together.
    assert not dev.names_match("Headphones (Realtek(R) Audio)",
                               "Speakers (Steam Streaming Speakers)")
    # A short common prefix is not enough to claim a match.
    assert not dev.names_match("Speakers", "Speakers (Steam Streaming Speakers)")
    assert not dev.names_match("", "Microphone (CMTECK)")


def test_default_selectable_survives_the_hostapi_filter():
    """The Windows default is usually an MME index absent from the WASAPI list.

    Resolving it by index alone silently misses and leaves the caller pointing
    at whichever device sorted first -- a different piece of hardware.
    """
    fake_all = [
        dev.Device(1, "VG27A (NVIDIA High Definition A", "MME", 0, 2, 44100.0),
        dev.Device(2, "Headphones (Realtek(R) Audio)", "Windows WASAPI", 0, 2, 48000.0),
        dev.Device(3, "VG27A (NVIDIA High Definition Audio)", "Windows WASAPI",
                   0, 2, 48000.0),
    ]
    orig_for, orig_default = dev.devices_for, dev.default_device
    dev.devices_for = lambda kind: fake_all
    dev.default_device = lambda kind: fake_all[0]      # the MME entry
    try:
        picked = dev.default_selectable("output")
    finally:
        dev.devices_for, dev.default_device = orig_for, orig_default

    assert picked is not None
    assert picked.index == 3, (
        f"expected the WASAPI view of the same speakers, got "
        f"[{picked.index}] {picked.name!r}"
    )


def test_default_selectable_is_always_a_selectable_device():
    for kind in ("input", "output"):
        candidates = dev.selectable_devices(kind)
        picked = dev.default_selectable(kind)
        if not candidates:
            assert picked is None
            continue
        assert picked is not None
        assert picked.index in {d.index for d in candidates}


# ---------------------------------------------------------------------- main
def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = skipped = 0
    failures: list[tuple[str, str]] = []

    for name, fn in tests:
        try:
            fn()
        except Skip as exc:
            skipped += 1
            print(f"  SKIP  {name}  ({exc})")
        except Exception:
            failures.append((name, traceback.format_exc()))
            print(f"  FAIL  {name}")
        else:
            passed += 1
            print(f"  ok    {name}")

    print(f"\n{passed} passed, {len(failures)} failed, {skipped} skipped")
    for name, tb in failures:
        print(f"\n--- {name} ---\n{tb}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
