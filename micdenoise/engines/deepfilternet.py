"""DeepFilterNet3 engine — higher quality, higher cost, opt-in.

DFN3 handles non-stationary noise (typing, babble, clatter) noticeably better
than RNNoise, at roughly 30x the CPU cost and several times the latency.

Streaming strategy
------------------
DFN3's feature normalizers are exponential moving averages over time. libdf
exposes them as ``erb_norm``/``unit_norm``; their optional third argument is
*not* an in-out state buffer (verified: it is not mutated), so there is no
supported way to hand the normalizer state from one call to the next. Feeding
the model isolated short blocks therefore restarts normalization each block and
sounds bad -- measured correlation against offline processing was 0.93 at 40 ms
blocks, with audible pumping.

Instead we reprocess a rolling *context* of recent audio ahead of each new
block and emit only the new block's samples. The normalizers warm up over the
context, so output closely matches offline processing. Measured on an 8-thread
CPU, 200 ms context with 40 ms blocks:

    correlation vs offline : 0.9955
    SNR on a synthetic test: +9.4 dB (vs +12.4 dB offline ideal)
    cost                   : 11.8 ms mean, 13.5 ms p95 per 40 ms block (RTF 0.30)

The cost is quadratic-ish in context length, so raising ``--dfn-context`` buys
quality until it blows the real-time budget. Defaults leave ~3x headroom.

We deliberately do not call ``df.enhance.enhance``: it resolves its device via
``get_device()``, which selects CUDA whenever CUDA exists, regardless of where
we put the model. We replicate its (short) pipeline with an explicit device
instead. This path was verified to reproduce ``enhance()`` bit-for-bit
(correlation 1.00000) when given the same audio in one block.
"""

from __future__ import annotations

import warnings

import numpy as np

from .base import EngineUnavailable, NoiseEngine

_INSTALL_HELP = (
    "DeepFilterNet is not installed.\n"
    "It needs a Rust toolchain (https://rustup.rs) because DeepFilterLib ships\n"
    "no Windows wheels, and it pins numpy<2 -- so install it in a virtualenv to\n"
    "avoid downgrading numpy system-wide:\n"
    "    python -m venv .venv-dfn\n"
    "    .venv-dfn\\Scripts\\pip install deepfilternet sounddevice\n"
    "The default 'rnnoise' engine needs none of this."
)


class DeepFilterNetEngine(NoiseEngine):
    name = "deepfilternet"

    def __init__(
        self,
        sample_rate: int = 48000,
        frame_size: int = 480,
        block_ms: float = 40.0,
        context_ms: float = 200.0,
        device: str = "cpu",
        atten_lim_db: float | None = None,
        threads: int | None = None,
    ) -> None:
        try:
            import torch
            from df.enhance import init_df
            from df.model import ModelParams
            from df.utils import as_complex, as_real, get_norm_alpha
            from libdf import erb, erb_norm, unit_norm
        except ImportError as exc:
            raise EngineUnavailable(f"{_INSTALL_HELP}\n(import error: {exc})") from exc

        self._torch = torch
        self._as_complex, self._as_real = as_complex, as_real
        self._erb, self._erb_norm, self._unit_norm = erb, erb_norm, unit_norm

        if threads:
            torch.set_num_threads(threads)

        # Never silently land on CUDA: the caller chooses, and the default is CPU
        # because a 40 ms block round-tripped to a GPU is slower, not faster.
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise EngineUnavailable(
                f"--dfn-device {device} requested but this PyTorch build reports no CUDA. "
                "Use --dfn-device cpu."
            )
        self._device = torch.device(device)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model, df_state, _ = init_df(config_allow_defaults=True)
        model = model.to(self._device).eval()
        self._model = model
        self._df = df_state

        self.sample_rate = df_state.sr()
        if sample_rate != self.sample_rate:
            raise EngineUnavailable(
                f"DeepFilterNet3 runs at {self.sample_rate} Hz, not {sample_rate} Hz."
            )
        self.frame_size = frame_size
        self._hop = df_state.hop_size()
        self._nb_df = getattr(model, "nb_df", getattr(model, "df_bins", ModelParams().nb_df))
        self._alpha = get_norm_alpha(False)
        self._erb_fb = df_state.erb_widths()
        self._atten_lim_db = atten_lim_db

        # Round block/context to whole hops so the STFT lines up.
        self._block_n = max(2, round(block_ms * self.sample_rate / 1000 / self._hop)) * self._hop
        self._context_n = max(0, round(context_ms * self.sample_rate / 1000 / self._hop)) * self._hop
        self.latency_ms = 1000.0 * self._block_n / self.sample_rate + 1000.0 * self._hop / self.sample_rate

        self._pending: list[np.ndarray] = []   # input frames not yet processed
        self._pending_n = 0
        self._context = np.zeros(0, dtype=np.float32)
        self._out_fifo: list[np.ndarray] = []  # denoised frames ready to emit

    @property
    def block_ms(self) -> float:
        # Work arrives in bursts once per block, not evenly per frame.
        return 1000.0 * self._block_n / self.sample_rate

    @property
    def frames_per_block(self) -> int:
        return max(1, self._block_n // self.frame_size)

    @property
    def output_delay_samples(self) -> int:
        # process() returns silence until a whole block has accumulated: the
        # first frames_per_block-1 calls emit nothing real, and the call that
        # completes the block emits that block's *first* frame. So the output
        # trails the input by exactly that many frames.
        return (self.frames_per_block - 1) * self.frame_size

    # -- feature extraction, mirroring df.enhance.df_features with an explicit device --
    def _features(self, audio: "np.ndarray"):
        torch = self._torch
        spec = self._df.analysis(audio)  # [C, T, F] complex
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            erb_feat = torch.as_tensor(
                self._erb_norm(self._erb(spec, self._erb_fb), self._alpha)
            ).unsqueeze(1)
        spec_feat = self._as_real(
            torch.as_tensor(self._unit_norm(spec[..., : self._nb_df], self._alpha)).unsqueeze(1)
        )
        spec_t = self._as_real(torch.as_tensor(spec).unsqueeze(1))
        dev = self._device
        return spec_t.to(dev), erb_feat.to(dev), spec_feat.to(dev)

    def _enhance(self, audio: np.ndarray) -> np.ndarray:
        """Denoise a 1-D block, returning the same number of samples."""
        torch = self._torch
        n_fft, hop = self._df.fft_size(), self._df.hop_size()
        orig_len = len(audio)

        self._df.reset()
        if hasattr(self._model, "reset_h0"):
            self._model.reset_h0(batch_size=1, device=self._device)

        # Pad to flush the STFT's algorithmic delay, exactly as enhance() does.
        padded = np.concatenate([audio, np.zeros(n_fft, dtype=np.float32)])[None, :]
        with torch.no_grad():
            spec, erb_feat, spec_feat = self._features(padded)
            enh = self._model(spec.clone(), erb_feat, spec_feat)[0]
            enh = self._as_complex(enh.squeeze(1).cpu())
            if self._atten_lim_db:
                # Keep some noise rather than fully removing it.
                lim = 10 ** (-abs(self._atten_lim_db) / 20)
                enh = self._as_complex(spec.squeeze(1).cpu()) * lim + enh * (1 - lim)
            out = self._df.synthesis(enh.numpy())[0]

        d = n_fft - hop
        return np.asarray(out[d : orig_len + d], dtype=np.float32)

    def process(self, frame: np.ndarray) -> np.ndarray:
        self._pending.append(np.asarray(frame, dtype=np.float32).copy())
        self._pending_n += len(frame)

        if self._pending_n >= self._block_n:
            block = np.concatenate(self._pending)[: self._block_n]
            leftover = np.concatenate(self._pending)[self._block_n :]
            self._pending = [leftover] if len(leftover) else []
            self._pending_n = len(leftover)

            x = np.concatenate([self._context, block]) if len(self._context) else block
            denoised = self._enhance(x)[-len(block) :]

            keep = self._context_n
            self._context = np.concatenate([self._context, block])[-keep:] if keep else np.zeros(0, np.float32)

            for i in range(0, len(denoised), self.frame_size):
                self._out_fifo.append(denoised[i : i + self.frame_size])

        if self._out_fifo:
            return self._out_fifo.pop(0)
        # Still priming: emit silence rather than un-denoised audio.
        return np.zeros(len(frame), dtype=np.float32)

    def reset(self) -> None:
        self._pending.clear()
        self._pending_n = 0
        self._context = np.zeros(0, dtype=np.float32)
        self._out_fifo.clear()
        self._df.reset()

    def close(self) -> None:
        self._model = None
