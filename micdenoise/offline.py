"""Offline (non-real-time) processing, shared by the CLI and the GUI.

``--process-file`` and the GUI's file tab both do the same three things: read an
audio file down to mono float32, push it through an engine frame by frame, and
write the result back out. Keeping that here means the two front ends cannot
drift apart.

One thing offline processing can do that the live path cannot: block engines
(DeepFilterNet) emit silence while they prime, so their output lags the input by
``engine.output_delay_samples``. With the whole file in hand we can undo that
exactly -- flush the tail with silence, then drop the leading delay. Live, that
lag *is* latency and there is nothing to undo, which is why this correction
lives here rather than in the engines.
"""

from __future__ import annotations

import wave
from typing import Callable

import numpy as np

from .engines.base import NoiseEngine

try:  # optional: lets us read mp3/flac/ogg as well as wav
    import soundfile as _sf
except Exception:  # pragma: no cover - exercised only where soundfile is absent
    _sf = None


class AudioFileError(RuntimeError):
    """Raised when a file cannot be read as audio."""


#: Extensions we offer in the GUI's open dialog. libsndfile reads far more than
#: this, but these are the ones worth advertising.
SOUNDFILE_SUFFIXES = (".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif", ".au", ".w64")
WAVE_SUFFIXES = (".wav",)


def readable_suffixes() -> tuple[str, ...]:
    return SOUNDFILE_SUFFIXES if _sf is not None else WAVE_SUFFIXES


def have_soundfile() -> bool:
    return _sf is not None


# --------------------------------------------------------------------- reading
def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Read `path` to mono float32 in [-1, 1]. Returns (audio, samplerate)."""
    if _sf is not None:
        try:
            data, sr = _sf.read(path, dtype="float32", always_2d=True)
        except FileNotFoundError:
            raise AudioFileError(f"no such file: {path}") from None
        except Exception as exc:
            raise AudioFileError(f"{path}: {exc}") from exc
        audio = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
        return np.ascontiguousarray(audio, dtype=np.float32), int(sr)
    return _load_wav(path)


def _load_wav(path: str) -> tuple[np.ndarray, int]:
    """Fallback reader: 16-bit PCM WAV only, no external dependency."""
    try:
        with wave.open(path, "rb") as w:
            if w.getsampwidth() != 2:
                raise AudioFileError(
                    f"{path}: only 16-bit PCM WAV is supported without soundfile "
                    "installed (pip install soundfile)"
                )
            channels, sr, nframes = w.getnchannels(), w.getframerate(), w.getnframes()
            raw = w.readframes(nframes)
    except FileNotFoundError:
        raise AudioFileError(f"no such file: {path}") from None
    except wave.Error as exc:
        raise AudioFileError(f"{path}: {exc}") from exc

    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32), int(sr)


def resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Linear resample. Good enough for rate matching; not a quality resampler."""
    if src_sr == dst_sr or len(audio) == 0:
        return audio
    n_out = max(1, int(round(len(audio) * dst_sr / src_sr)))
    idx = np.linspace(0, len(audio) - 1, n_out)
    return np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)


# ------------------------------------------------------------------ processing
def process_array(
    engine: NoiseEngine,
    audio: np.ndarray,
    *,
    progress: Callable[[float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Run `audio` (mono, at the engine's rate) through `engine`.

    Returns the same number of samples as the input, time-aligned with it.
    `progress` is called with 0.0..1.0. `should_cancel` is polled between
    frames; when it returns True processing stops and whatever was produced so
    far is returned.
    """
    n = engine.frame_size
    delay = int(getattr(engine, "output_delay_samples", 0))
    total = len(audio)
    if total == 0:
        return np.zeros(0, dtype=np.float32)

    # Trailing silence flushes the last partial block out of a block engine, so
    # the end of the file is denoised rather than dropped.
    padded_len = total + delay
    if padded_len % n:
        padded_len += n - (padded_len % n)
    padded = np.zeros(padded_len, dtype=np.float32)
    padded[:total] = audio

    chunks: list[np.ndarray] = []
    n_frames = padded_len // n
    for i in range(n_frames):
        if should_cancel is not None and should_cancel():
            break
        frame = padded[i * n : (i + 1) * n]
        out = engine.process(frame)
        chunks.append(np.asarray(out, dtype=np.float32).copy())
        if progress is not None and (i % 64 == 0 or i == n_frames - 1):
            progress((i + 1) / n_frames)

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    out = np.concatenate(chunks)
    # Undo the engine's priming lag, then cut back to the original length.
    out = out[delay : delay + total]
    return np.ascontiguousarray(out, dtype=np.float32)


# --------------------------------------------------------------------- writing
def write_wav(path: str, audio: np.ndarray, samplerate: int) -> None:
    """Write mono 16-bit PCM WAV, clamping rather than wrapping on overflow."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(samplerate))
        w.writeframes(pcm.tobytes())


def denoise_file(
    src: str,
    dst: str,
    engine: NoiseEngine,
    *,
    progress: Callable[[float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> dict:
    """Read `src`, denoise with `engine`, write `dst`. Returns a summary dict."""
    log = on_log or (lambda _msg: None)
    audio, sr = load_audio(src)
    if len(audio) == 0:
        raise AudioFileError(f"{src}: file contains no audio")

    if sr != engine.sample_rate:
        log(f"resampling {sr} -> {engine.sample_rate} Hz (linear)")
        audio = resample_linear(audio, sr, engine.sample_rate)

    out = process_array(
        engine, audio, progress=progress, should_cancel=should_cancel
    )
    write_wav(dst, out, engine.sample_rate)
    return {
        "source_samplerate": sr,
        "samplerate": engine.sample_rate,
        "samples": len(out),
        "seconds": len(out) / float(engine.sample_rate),
        "peak": float(np.max(np.abs(out))) if len(out) else 0.0,
    }
