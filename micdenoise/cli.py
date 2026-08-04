"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

import numpy as np

from . import devices as dev
from . import offline
from .engines import DESCRIPTIONS, create_engine, engine_names, probe_engines
from .engines.base import EngineUnavailable
from .pipeline import DenoisePipeline, PipelineError

PROG = "denoise-mic"


def build_parser() -> argparse.ArgumentParser:
    engines_help = "\n".join(f"    {n:<14} {DESCRIPTIONS[n]}" for n in engine_names())
    p = argparse.ArgumentParser(
        prog=PROG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Denoise a live microphone and send the result to a virtual audio "
            "device, so call apps can use it as a normal mic."
        ),
        epilog=(
            f"engines:\n{engines_help}\n\n"
            "typical use:\n"
            f"    {PROG} --list-devices\n"
            f"    {PROG}                          # default mic -> CABLE Input, RNNoise\n"
            f"    {PROG} -i 23 -o \"CABLE Input\" --stats 2\n"
            f"    {PROG} --engine deepfilternet   # better on complex noise\n"
            f"    {PROG} --record take.wav --duration 10   # record the denoised mic to a file\n"
            f"    {PROG} --self-test              # verify the engine without any hardware\n\n"
            "then set your call app's microphone to \"CABLE Output\"."
        ),
    )

    g = p.add_argument_group("discovery")
    g.add_argument("--list-devices", "-l", action="store_true", help="list audio devices and exit")
    g.add_argument("--list-engines", action="store_true", help="list engines, showing which work here, and exit")

    g = p.add_argument_group("devices")
    g.add_argument("-i", "--input", metavar="DEV", default=None,
                   help="input device: index or name substring (default: system default mic)")
    g.add_argument("-o", "--output", metavar="DEV", default=None,
                   help="output device: index or name substring (default: auto-detect VB-Cable)")
    g.add_argument("--hostapi", metavar="NAME", default=None,
                   help="restrict devices to a host API, e.g. WASAPI, MME, DirectSound")
    g.add_argument("--samplerate", type=int, default=None, help="sample rate in Hz (default: engine's native rate)")
    g.add_argument("--latency", default="low",
                   help="PortAudio latency hint: low, high, or seconds (default: low)")

    g = p.add_argument_group("processing")
    g.add_argument("-e", "--engine", default="rnnoise", choices=engine_names(),
                   help="noise suppression engine (default: rnnoise)")
    g.add_argument("--mix", type=float, default=1.0, metavar="0..1",
                   help="wet/dry blend; 1.0 = fully denoised, 0.7 keeps some room tone (default: 1.0)")
    g.add_argument("--output-gain", type=float, default=1.0, metavar="X",
                   help="linear gain applied after denoising (default: 1.0)")
    g.add_argument("--atten-limit-db", type=float, default=None, metavar="DB",
                   help="cap noise attenuation at DB decibels (DeepFilterNet only)")
    g.add_argument("--gain-floor-db", type=float, default=-18.0, metavar="DB",
                   help="minimum per-band gain for the spectral engine (default: -18)")

    g = p.add_argument_group("deepfilternet")
    g.add_argument("--dfn-block-ms", type=float, default=40.0,
                   help="samples processed per model call; raises latency (default: 40)")
    g.add_argument("--dfn-context-ms", type=float, default=200.0,
                   help="audio reprocessed ahead of each block for correct feature "
                        "normalisation; raises CPU, not latency (default: 200)")
    g.add_argument("--dfn-device", default="cpu",
                   help="torch device, e.g. cpu or cuda (default: cpu; a GPU is usually "
                        "slower at these block sizes)")
    g.add_argument("--threads", type=int, default=None, help="cap torch CPU threads")

    g = p.add_argument_group("buffering and robustness")
    g.add_argument("--buffer-frames", type=int, default=12,
                   help="ring buffer capacity in frames (default: 12)")
    g.add_argument("--target-frames", type=int, default=4,
                   help="steady-state buffer depth; higher = more latency, fewer dropouts (default: 4)")
    g.add_argument("--no-reconnect", action="store_true",
                   help="exit instead of retrying when a device disappears")
    g.add_argument("--stats", type=float, default=0.0, metavar="SEC",
                   help="print a health line every SEC seconds (0 = off)")
    g.add_argument("--duration", type=float, default=0.0, metavar="SEC",
                   help="stop automatically after SEC seconds (0 = run until Ctrl+C)")

    g = p.add_argument_group("recording")
    g.add_argument("--record", metavar="FILE.wav", default=None,
                   help="capture the live mic and write denoised audio to FILE.wav "
                        "instead of playing it to an output device")

    g = p.add_argument_group("offline / testing")
    g.add_argument("--self-test", action="store_true",
                   help="run the engine on synthetic noisy audio and report SNR gain; no hardware needed")
    g.add_argument("--process-file", nargs=2, metavar=("IN.wav", "OUT.wav"),
                   help="denoise a 16-bit WAV file instead of running live")

    p.add_argument("--config", metavar="FILE", help="JSON config file; command-line flags win")
    return p


def apply_config(args: argparse.Namespace, parser: argparse.ArgumentParser, argv: list[str]) -> None:
    """Merge a JSON config, letting explicitly-passed flags take precedence."""
    if not args.config:
        return
    path = Path(args.config)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        parser.error(f"config file not found: {path}")
    except json.JSONDecodeError as exc:
        parser.error(f"config file {path} is not valid JSON: {exc}")

    if not isinstance(data, dict):
        parser.error(f"config file {path} must contain a JSON object")

    # Work out which options the user actually typed, so the file cannot
    # override an explicit flag.
    typed: set[str] = set()
    for token in argv:
        if token.startswith("--"):
            typed.add(token[2:].split("=", 1)[0].replace("-", "_"))
        elif token.startswith("-") and len(token) > 1:
            for action in parser._actions:
                if token.split("=", 1)[0] in action.option_strings:
                    typed.add(action.dest)

    for key, value in data.items():
        dest = key.replace("-", "_")
        if not hasattr(args, dest):
            parser.error(f"unknown key {key!r} in {path}")
        if dest not in typed:
            setattr(args, dest, value)


def engine_kwargs(args: argparse.Namespace) -> dict:
    return {
        "sample_rate": args.samplerate or 48000,
        "dfn_block_ms": args.dfn_block_ms,
        "dfn_context_ms": args.dfn_context_ms,
        "dfn_device": args.dfn_device,
        "atten_lim_db": args.atten_limit_db,
        "threads": args.threads,
        "gain_floor_db": args.gain_floor_db,
    }


# --------------------------------------------------------------------- offline
def _synth_speechlike(seconds: float = 6.0, sr: int = 48000):
    """A formant-shaped, syllable-paced test signal with silent gaps.

    Returns ``(clean, voiced_mask)``. This is synthetic, not recorded speech:
    RNNoise in particular runs a learned speech/noise classifier, and synthetic
    excitation does not fully convince it, so "how much of the voice survives"
    measured here is pessimistic for that engine. The gaps are the honest part
    of the test -- background-noise attenuation is measured where nothing but
    noise is present, which is exactly what the tool exists to do.

    Harmonic amplitudes are shaped by three time-varying formant resonances
    rather than by IIR filtering, which keeps it vectorised and dependency-free.
    """
    n = int(sr * seconds)
    t = np.arange(n) / sr

    # Syllable pacing: ~3.5 Hz, with whole-word gaps every ~1.5 s.
    syllable = (0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t - np.pi / 2)) ** 1.5
    word_gate = (np.sin(2 * np.pi * 0.66 * t) > -0.25).astype(np.float32)
    # Soften gate edges so we do not create clicks.
    k = int(sr * 0.02)
    word_gate = np.convolve(word_gate, np.hanning(k) / np.hanning(k).sum(), mode="same")
    envelope = syllable * word_gate

    f0 = 115 + 25 * np.sin(2 * np.pi * 0.5 * t) + 8 * np.sin(2 * np.pi * 3.1 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr

    # Drift between three vowel targets.
    vowel = 0.5 + 0.5 * np.sin(2 * np.pi * 0.4 * t)
    f1 = 350 + 400 * vowel
    f2 = 900 + 1200 * vowel
    f3 = np.full_like(t, 2600.0)
    bws = (80.0, 110.0, 160.0)

    clean = np.zeros(n, dtype=np.float64)
    for h in range(1, 32):
        freq = h * f0
        # Source spectrum rolls off ~12 dB/octave; formants add resonant gain.
        amp = 1.0 / (h ** 1.2)
        gain = np.zeros(n)
        for fc, bw in zip((f1, f2, f3), bws):
            gain += 1.0 / (1.0 + ((freq - fc) / bw) ** 2)
        clean += amp * gain * np.sin(h * phase)

    clean *= envelope
    peak = np.max(np.abs(clean)) or 1.0
    clean = (clean / peak * 0.3).astype(np.float32)
    voiced = envelope > 0.08
    return clean, voiced


def _rms_db(a: np.ndarray) -> float:
    if a.size == 0:
        return -120.0
    return float(20 * np.log10(np.sqrt(np.mean(a.astype(np.float64) ** 2)) + 1e-12))


def run_self_test(args: argparse.Namespace) -> int:
    import time

    print(f"engine: {args.engine}")
    try:
        engine = create_engine(args.engine, **engine_kwargs(args))
    except EngineUnavailable as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2

    print(f"  {engine.describe()}\n")
    sr = engine.sample_rate
    clean, voiced = _synth_speechlike(sr=sr)
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal(len(clean)) * 0.06).astype(np.float32)
    noisy = (clean + noise).astype(np.float32)

    n = engine.frame_size
    out, times = [], []
    for i in range(0, len(noisy) - n + 1, n):
        t0 = time.perf_counter()
        out.append(np.asarray(engine.process(noisy[i : i + n]), dtype=np.float32).copy())
        times.append(time.perf_counter() - t0)
    engine.close()

    processed = np.concatenate(out)
    times = np.array(times[2:]) * 1000.0  # drop warm-up
    budget = engine.frame_ms

    # Compensate the engine's own latency before comparing sample-by-sample.
    delay = int(round(engine.latency_ms / 1000.0 * sr))
    aligned = processed[delay:] if delay < len(processed) else processed
    m = min(len(aligned), len(noisy))
    aligned, ref_noisy, ref_clean, mask = aligned[:m], noisy[:m], clean[:m], voiced[:m]

    gaps, speech = ~mask, mask
    noise_before, noise_after = _rms_db(ref_noisy[gaps]), _rms_db(aligned[gaps])
    sp_before, sp_after = _rms_db(ref_noisy[speech]), _rms_db(aligned[speech])
    if speech.sum() > 10 and np.std(aligned[speech]) > 1e-9:
        corr = float(np.corrcoef(aligned[speech], ref_clean[speech])[0, 1])
    else:
        corr = float("nan")

    print(f"  background noise : {noise_before:7.2f} -> {noise_after:7.2f} dBFS  "
          f"({noise_after - noise_before:+6.2f} dB)   <- suppression")
    print(f"  voice-active     : {sp_before:7.2f} -> {sp_after:7.2f} dBFS  "
          f"({sp_after - sp_before:+6.2f} dB)")
    print(f"  voice correlation: {corr:.3f}")
    burst_budget = engine.block_ms
    p95 = float(np.percentile(times, 95))
    print(f"  per frame        : mean {times.mean():.2f} ms, p95 {p95:.2f} ms, "
          f"max {times.max():.2f} ms  (budget {budget:.0f} ms/frame)")
    if burst_budget > budget:
        # Block engines idle for several frames then burst; the burst only has
        # to fit inside the block period, and the ring buffer absorbs it.
        print(f"  burst            : work arrives once per {burst_budget:.0f} ms block; "
              f"peak {times.max():.2f} ms of {burst_budget:.0f} ms available")
    rtf = times.mean() / budget
    verdict = "OK" if rtf < 0.5 else "TIGHT" if rtf < 1 else "TOO SLOW"
    print(f"  real-time factor : {rtf:.3f}  ({verdict})")

    print(
        "\n  Note: this is synthetic speech. Suppression (the first line) is the "
        "meaningful\n  number; voice retention reads low for classifier-based engines "
        "like RNNoise\n  because synthetic excitation does not look like real speech to them.\n"
        "  Verify voice quality with a real microphone."
    )

    if noise_after - noise_before > -6.0:
        print("\n  WARNING: little or no noise suppression measured.", file=sys.stderr)
        return 1
    if times.max() > burst_budget or rtf >= 1.0:
        print("\n  WARNING: this engine cannot keep up on this machine; expect dropouts.",
              file=sys.stderr)
        return 1
    return 0


def run_process_file(args: argparse.Namespace) -> int:
    src, dst = args.process_file
    try:
        engine = create_engine(args.engine, **engine_kwargs(args))
    except EngineUnavailable as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2

    try:
        info = offline.denoise_file(
            src, dst, engine, on_log=lambda msg: print(f"  {msg}")
        )
    except offline.AudioFileError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    finally:
        engine.close()

    print(f"  wrote {dst}: {info['seconds']:.2f}s @ {info['samplerate']} Hz")
    return 0


# ------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    apply_config(args, parser, argv)

    if args.list_devices:
        print(dev.format_device_table())
        return 0

    if args.list_engines:
        print("engines:\n")
        for name, ok, note in probe_engines(**engine_kwargs(args)):
            mark = "ok    " if ok else "MISSING"
            print(f"  {mark} {name}")
            print(f"          {DESCRIPTIONS[name]}")
            print(f"          {note}\n")
        return 0

    # Validate flag combinations before dispatching to any mode, so a bad
    # combination is reported rather than silently taking the first branch.
    if not 0.0 <= args.mix <= 1.0:
        parser.error("--mix must be between 0 and 1")

    if args.record:
        if args.process_file:
            parser.error("--record captures the live mic; --process-file reads a file. Pick one.")
        if args.self_test:
            parser.error("--self-test uses synthetic audio and never opens a device; "
                         "--record has no effect there.")
        if args.output:
            parser.error("--record writes to a file, so --output has no effect. Drop one.")

    if args.self_test:
        return run_self_test(args)

    if args.process_file:
        return run_process_file(args)

    try:
        engine = create_engine(args.engine, **engine_kwargs(args))
    except EngineUnavailable as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2

    # A block-based engine consumes several frames, then emits them all at once.
    # If the ring buffer is shallower than a block, the output starves between
    # bursts. Grow the defaults to fit; an explicit flag still wins.
    frames_per_block = max(1, round(engine.block_ms / engine.frame_ms))
    if frames_per_block > 1:
        if args.target_frames == parser.get_default("target_frames"):
            args.target_frames = max(args.target_frames, frames_per_block + 2)
        if args.buffer_frames == parser.get_default("buffer_frames"):
            args.buffer_frames = max(args.buffer_frames, args.target_frames + frames_per_block + 2)

    latency: str | float = args.latency
    if isinstance(latency, str) and latency not in ("low", "high"):
        try:
            latency = float(latency)
        except ValueError:
            parser.error("--latency must be 'low', 'high', or a number of seconds")

    pipeline = DenoisePipeline(
        engine,
        args.input,
        args.output,
        hostapi=args.hostapi,
        samplerate=args.samplerate,
        buffer_frames=args.buffer_frames,
        target_frames=args.target_frames,
        output_gain=args.output_gain,
        mix=args.mix,
        latency=latency,
        reconnect=not args.no_reconnect,
        stats_interval=args.stats,
        duration=args.duration,
        record_path=args.record,
    )

    # Ctrl+C in a PortAudio callback thread is awkward; make sure the default
    # handler is in place so KeyboardInterrupt lands in the main thread.
    signal.signal(signal.SIGINT, signal.default_int_handler)

    print(f"{PROG}: starting")
    try:
        stats = pipeline.run()
    except KeyboardInterrupt:
        print("\n  stopping…")
        pipeline.stop()
        stats = pipeline._stats
    except (PipelineError, dev.DeviceError) as exc:
        print(f"\n[error] {exc}\n", file=sys.stderr)
        return 1
    finally:
        engine.close()

    print(
        f"  processed {stats.frames_in} frames in / {stats.frames_out} out; "
        f"xruns {stats.input_overflows} in / {stats.output_underflows} out, "
        f"drops {stats.buffer_drops}, starves {stats.buffer_starves}, "
        f"reconnects {stats.reconnects}"
    )
    if stats.input_clips:
        print(f"  note: input clipped on {stats.input_clips} frames; lower your mic level.")
    return 0
