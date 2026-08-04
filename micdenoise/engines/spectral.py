"""Pure-NumPy spectral engine — dependency-free fallback.

A classic decision-directed Wiener filter with noise-floor tracking. This is not
as good as RNNoise on non-stationary noise (keyboard clatter, dogs, speech
babble), but it is genuinely useful for steady noise — fans, hum, hiss — and it
runs anywhere NumPy runs, with no native library and no model download.

It exists so the tool always has a working engine even if the RNNoise binary
cannot be loaded, and so the engine abstraction is exercised by something with
real internal state (overlap-add buffers) rather than only by trivial wrappers.

Method: sqrt-Hann analysis/synthesis with 50% overlap (COLA-satisfying, so
reconstruction is exact when the gain is 1.0), per-bin noise PSD tracked with
asymmetric smoothing, a-priori SNR via the Ephraim-Malah decision-directed
update, and a gain floor so suppressed noise stays natural rather than musical.
"""

from __future__ import annotations

import numpy as np

from .base import NoiseEngine


class SpectralGateEngine(NoiseEngine):
    name = "spectral"

    def __init__(
        self,
        sample_rate: int = 48000,
        frame_size: int = 480,
        gain_floor_db: float = -18.0,
        noise_adapt_up: float = 0.995,
        noise_adapt_down: float = 0.85,
        dd_alpha: float = 0.98,
        overshoot: float = 1.5,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        # 50% overlap: window is two frames long, hop is one frame.
        self._win_len = frame_size * 2
        # The extra window beyond the hop is the latency this engine adds.
        self.latency_ms = 1000.0 * frame_size / sample_rate

        self._gain_floor = 10.0 ** (gain_floor_db / 20.0)
        self._up = noise_adapt_up
        self._down = noise_adapt_down
        self._dd_alpha = dd_alpha
        self._overshoot = overshoot

        # sqrt-Hann satisfies COLA at 50% overlap when used for both analysis
        # and synthesis, giving perfect reconstruction at unity gain.
        hann = np.hanning(self._win_len + 1)[:-1].astype(np.float32)
        self._window = np.sqrt(hann).astype(np.float32)

        n_bins = self._win_len // 2 + 1
        self._noise_psd = np.zeros(n_bins, dtype=np.float32)
        self._prev_gain = np.ones(n_bins, dtype=np.float32)
        self._prev_psd = np.zeros(n_bins, dtype=np.float32)
        self._in_buf = np.zeros(self._win_len, dtype=np.float32)
        self._ola_tail = np.zeros(frame_size, dtype=np.float32)
        self._primed = False
        self._frames_seen = 0

    def process(self, frame: np.ndarray) -> np.ndarray:
        n = len(frame)
        if n != self.frame_size:
            out = np.zeros(n, dtype=np.float32)
            out[: min(n, self.frame_size)] = frame[: min(n, self.frame_size)]
            return out

        # Slide the analysis window: drop the oldest hop, append the new one.
        self._in_buf[: self.frame_size] = self._in_buf[self.frame_size :]
        self._in_buf[self.frame_size :] = frame

        spec = np.fft.rfft(self._in_buf * self._window)
        psd = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)

        self._frames_seen += 1
        if self._frames_seen <= 6:
            # Seed the noise floor from the opening frames.
            self._noise_psd = np.maximum(self._noise_psd, psd) if self._frames_seen > 1 else psd.copy()

        # Asymmetric tracking: fall fast toward quiet, rise slowly, so speech
        # onsets are not absorbed into the noise estimate.
        rising = psd > self._noise_psd
        alpha = np.where(rising, self._up, self._down).astype(np.float32)
        self._noise_psd = alpha * self._noise_psd + (1.0 - alpha) * psd
        np.maximum(self._noise_psd, 1e-12, out=self._noise_psd)

        # Posterior SNR, then decision-directed prior SNR.
        gamma = psd / self._noise_psd
        snr_post = np.maximum(gamma - 1.0, 0.0)
        snr_prior = (
            self._dd_alpha * (self._prev_gain ** 2) * (self._prev_psd / self._noise_psd)
            + (1.0 - self._dd_alpha) * snr_post
        )
        np.maximum(snr_prior, 1e-6, out=snr_prior)

        gain = snr_prior / (snr_prior + self._overshoot)
        np.clip(gain, self._gain_floor, 1.0, out=gain)

        self._prev_gain = gain
        self._prev_psd = psd

        out_win = np.fft.irfft(spec * gain, n=self._win_len).astype(np.float32) * self._window

        # Overlap-add: first half completes the previous frame's tail.
        out = self._ola_tail + out_win[: self.frame_size]
        self._ola_tail = out_win[self.frame_size :].copy()

        if not self._primed:
            # The first hop has no valid tail to add; emit silence rather than
            # half-reconstructed audio.
            self._primed = True
            return np.zeros(self.frame_size, dtype=np.float32)
        return out

    def reset(self) -> None:
        self._noise_psd.fill(0.0)
        self._prev_gain.fill(1.0)
        self._prev_psd.fill(0.0)
        self._in_buf.fill(0.0)
        self._ola_tail.fill(0.0)
        self._primed = False
        self._frames_seen = 0
