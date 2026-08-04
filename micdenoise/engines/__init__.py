"""Engine registry.

Engines are constructed lazily by name so that a missing optional dependency
(DeepFilterNet's Rust extension, say) never stops the tool from starting or from
listing what is available.
"""

from __future__ import annotations

from typing import Callable

from .base import EngineUnavailable, NoiseEngine


def _make_rnnoise(**kw) -> NoiseEngine:
    from .rnnoise_engine import RNNoiseEngine

    return RNNoiseEngine(sample_rate=kw.get("sample_rate", 48000))


def _make_deepfilternet(**kw) -> NoiseEngine:
    from .deepfilternet import DeepFilterNetEngine

    return DeepFilterNetEngine(
        sample_rate=kw.get("sample_rate", 48000),
        frame_size=kw.get("frame_size", 480),
        block_ms=kw.get("dfn_block_ms", 40.0),
        context_ms=kw.get("dfn_context_ms", 200.0),
        device=kw.get("dfn_device", "cpu"),
        atten_lim_db=kw.get("atten_lim_db"),
        threads=kw.get("threads"),
    )


def _make_spectral(**kw) -> NoiseEngine:
    from .spectral import SpectralGateEngine

    return SpectralGateEngine(
        sample_rate=kw.get("sample_rate", 48000),
        frame_size=kw.get("frame_size", 480),
        gain_floor_db=kw.get("gain_floor_db", -18.0),
    )


def _make_passthrough(**kw) -> NoiseEngine:
    from .passthrough import PassthroughEngine

    return PassthroughEngine(
        sample_rate=kw.get("sample_rate", 48000),
        frame_size=kw.get("frame_size", 480),
    )


#: name -> factory. Order is the order shown in --help and --list-engines.
REGISTRY: dict[str, Callable[..., NoiseEngine]] = {
    "rnnoise": _make_rnnoise,
    "deepfilternet": _make_deepfilternet,
    "spectral": _make_spectral,
    "passthrough": _make_passthrough,
}

DESCRIPTIONS: dict[str, str] = {
    "rnnoise": "GRU denoiser, 10 ms frames, ~0.6 ms/frame. Default; good all-rounder.",
    "deepfilternet": "DeepFilterNet3. Best on complex noise. ~50 ms latency, ~30x the CPU. Needs Rust + numpy<2.",
    "spectral": "Wiener filter, pure NumPy. Steady noise only (fans, hum). No native deps.",
    "passthrough": "No processing. For testing routing and measuring baseline latency.",
}


def engine_names() -> list[str]:
    return list(REGISTRY)


def create_engine(name: str, **kw) -> NoiseEngine:
    try:
        factory = REGISTRY[name]
    except KeyError:
        raise EngineUnavailable(
            f"Unknown engine {name!r}. Available: {', '.join(REGISTRY)}"
        ) from None
    return factory(**kw)


def probe_engines(**kw) -> list[tuple[str, bool, str]]:
    """Try to construct each engine; report which ones actually work here.

    Returns (name, available, note) triples. Never raises.
    """
    results: list[tuple[str, bool, str]] = []
    for name in REGISTRY:
        try:
            engine = create_engine(name, **kw)
        except EngineUnavailable as exc:
            results.append((name, False, str(exc).splitlines()[0]))
        except Exception as exc:  # a broken install should not crash the listing
            results.append((name, False, f"{type(exc).__name__}: {exc}"))
        else:
            try:
                results.append((name, True, engine.describe()))
            finally:
                engine.close()
    return results


__all__ = [
    "EngineUnavailable",
    "NoiseEngine",
    "REGISTRY",
    "DESCRIPTIONS",
    "create_engine",
    "engine_names",
    "probe_engines",
]
