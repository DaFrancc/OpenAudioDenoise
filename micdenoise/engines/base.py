"""Engine interface shared by every noise-suppression backend.

The pipeline speaks exactly one audio format to engines:

    mono float32, shape ``(frame_size,)``, nominal range [-1.0, 1.0]

Engines convert to whatever their native representation is internally.  Keeping
the boundary in float32 means ``sounddevice`` hands us buffers we can pass
through with no conversion in the common case.
"""

from __future__ import annotations

import abc

import numpy as np


class EngineUnavailable(RuntimeError):
    """Raised when an engine's native dependency is missing or unloadable.

    The CLI catches this and prints install instructions rather than a
    traceback, so a missing optional backend never looks like a crash.
    """


class NoiseEngine(abc.ABC):
    """A real-time denoiser operating on fixed-size mono frames."""

    #: Short identifier used by ``--engine``.
    name: str = "unnamed"

    #: Sample rate the engine requires, in Hz. The pipeline opens its audio
    #: streams at this rate and lets the OS resample if the device differs.
    sample_rate: int = 48000

    #: Samples per :meth:`process` call. Also the audio callback block size.
    frame_size: int = 480

    #: Approximate algorithmic latency this engine adds, for reporting only.
    latency_ms: float = 0.0

    #: Probability that the most recent frame contained speech, if the engine
    #: reports one; ``None`` otherwise. Used for the VAD gate and stats.
    last_speech_prob: float | None = None

    @property
    def frame_ms(self) -> float:
        return 1000.0 * self.frame_size / self.sample_rate

    @property
    def block_ms(self) -> float:
        """Period over which this engine's CPU cost should be judged.

        Most engines do equal work every frame, so this is just ``frame_ms``.
        Block-based engines (DeepFilterNet) do nothing for several frames and
        then a burst of work; their cost is only meaningful when averaged over
        the whole block, and the pipeline's ring buffer is what absorbs the
        burst. Override to return the block period.
        """
        return self.frame_ms

    @property
    def output_delay_samples(self) -> int:
        """How far the emitted audio lags the audio that was fed in.

        Frame-at-a-time engines answer with the same frame they were given, so
        this is 0. Block engines buffer several frames before they can emit
        anything and pad the gap with silence, which puts a fixed offset
        between input and output. Live that offset is simply latency, but
        offline (see :mod:`micdenoise.offline`) it can be removed exactly, so
        engines report it here rather than hiding it.
        """
        return 0

    @abc.abstractmethod
    def process(self, frame: np.ndarray) -> np.ndarray:
        """Denoise one frame.

        Args:
            frame: mono float32, shape ``(frame_size,)``, range [-1, 1]. The
                buffer is owned by the caller and is reused, so an engine that
                keeps a reference must copy.

        Returns:
            Denoised audio, same shape and dtype. May be the same object as
            ``frame`` if the engine works in place.
        """

    def reset(self) -> None:
        """Drop internal state (called on stream restart)."""

    def close(self) -> None:
        """Release native resources. Must be safe to call twice."""

    def describe(self) -> str:
        return (
            f"{self.name} @ {self.sample_rate} Hz, "
            f"{self.frame_size} samples ({self.frame_ms:.0f} ms/frame), "
            f"~{self.latency_ms:.0f} ms algorithmic latency"
        )

    def __enter__(self) -> "NoiseEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
