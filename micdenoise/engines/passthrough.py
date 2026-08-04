"""No-op engine.

Useful for two things: measuring the pipeline's own latency and CPU cost with
the denoiser removed, and confirming the routing (mic -> CABLE Input -> call
app) works before blaming the noise model for anything.
"""

from __future__ import annotations

import numpy as np

from .base import NoiseEngine


class PassthroughEngine(NoiseEngine):
    name = "passthrough"
    latency_ms = 0.0

    def __init__(self, sample_rate: int = 48000, frame_size: int = 480) -> None:
        self.sample_rate = sample_rate
        self.frame_size = frame_size

    def process(self, frame: np.ndarray) -> np.ndarray:
        return frame
