"""Record yourself once, then hear the same take processed several ways.

    python tools/ab_compare.py [seconds]

Captures one take of raw microphone audio, then writes that identical take
processed by each engine and at several wet/dry blends. Because every file comes
from the same recording, differences you hear are the processing and nothing
else -- not room noise, not mic placement, not how loudly you happened to speak.

Use it to pin down what "worse" means: if the 85%% or 70%% blends sound better
than 100%%, the denoiser is gating too hard and the fix is a strength control.
If they all sound equally wrong, the problem is upstream of the engine.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from micdenoise import devices as dev
from micdenoise import offline
from micdenoise.engines import create_engine
from micdenoise.engines.base import EngineUnavailable

SR = 48000


def dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    return 20 * np.log10(rms + 1e-12)


def main() -> int:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
    outdir = Path.home() / "denoise-ab"
    outdir.mkdir(exist_ok=True)

    mic = dev.resolve(None, "input")
    print(f"microphone: {mic.label()}")
    print(f"output dir: {outdir}\n")

    for i in (3, 2, 1):
        print(f"  recording in {i}...", end="\r", flush=True)
        time.sleep(1.0)
    print(f"  SPEAK NORMALLY for {seconds:.0f} seconds"
          " -- say a few full sentences   ")

    import sounddevice as sd

    frames = int(SR * seconds)
    raw = sd.rec(frames, samplerate=SR, channels=1, device=mic.index,
                 dtype="float32", blocking=True)[:, 0]
    raw = np.ascontiguousarray(raw, dtype=np.float32)
    print(f"  done. captured {len(raw)/SR:.1f}s at {dbfs(raw):.1f} dBFS RMS\n")

    offline.write_wav(str(outdir / "00-raw.wav"), raw, SR)
    print(f"  00-raw.wav                 {dbfs(raw):7.2f} dBFS   (no processing)")

    # Same take, every variant. mix is wet/dry: 1.0 is what the GUI does today.
    variants = [
        ("01-rnnoise-100.wav", "rnnoise", 1.00, "what the app does now"),
        ("02-rnnoise-85.wav", "rnnoise", 0.85, "slightly gentler"),
        ("03-rnnoise-70.wav", "rnnoise", 0.70, "gentler still"),
        ("04-spectral-100.wav", "spectral", 1.00, "different engine"),
    ]
    for name, engine_name, mix, note in variants:
        try:
            engine = create_engine(engine_name)
        except EngineUnavailable as exc:
            print(f"  {name:<26} skipped: {exc}")
            continue
        try:
            wet = offline.process_array(engine, raw)
        finally:
            engine.close()
        n = min(len(wet), len(raw))
        out = wet[:n] * mix + raw[:n] * (1.0 - mix)
        offline.write_wav(str(outdir / name), out, SR)
        print(f"  {name:<26} {dbfs(out):7.2f} dBFS   ({note})")

    print(f"\nListen to them in order. Tell me which sounds closest to how it")
    print(f"used to be, and which sounds wrong.\n  {outdir}")
    os.startfile(outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
