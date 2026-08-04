"""What the quality<->speed slider actually changes.

The slider is one control over two knobs: which engine runs, and how much audio
the ring buffer holds. Both trade the same direction, so collapsing them onto
one axis is a fair summary rather than a lie.

The numbers below (RTF, latency) are measured on the developer's machine and
are kept here to order the presets sensibly and to document the trade. They are
deliberately **not** shown in the UI: someone choosing a microphone setting
before a call wants to know "will this work and do I need to install anything",
not the real-time factor of a GRU. The only thing the interface volunteers is a
missing dependency, because that is the one fact that changes what they must do.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Latency that no preset can remove: WASAPI in (22 ms) + out (22 ms) + one
#: frame of pipelining (10 ms). Measured, not estimated.
FIXED_LATENCY_MS = 54.0


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    engine: str
    target_frames: int
    buffer_frames: int
    #: Extra kwargs handed to create_engine for this preset.
    engine_kwargs: dict = field(default_factory=dict)
    #: Human name of an optional package this preset needs, if any. This is the
    #: only preset detail the UI ever puts in front of the user.
    requires: str | None = None
    #: Fraction of one core, measured. Internal: orders the presets and keeps
    #: the slider honest about which end is heavier. Never displayed.
    approx_rtf: float = 0.0
    #: Algorithmic latency of the engine itself, on top of FIXED_LATENCY_MS.
    engine_latency_ms: float = 10.0

    @property
    def buffer_latency_ms(self) -> float:
        return self.target_frames * 10.0

    @property
    def total_latency_ms(self) -> float:
        return FIXED_LATENCY_MS + self.engine_latency_ms + self.buffer_latency_ms


#: Left (index 0) = best quality, right = fastest. Buffer sizes for the block
#: engine follow the same rule the CLI uses: target + frames_per_block + 2, so a
#: burst of block work cannot overrun the ring.
PRESETS: tuple[Preset, ...] = (
    Preset(
        key="best",
        label="Best quality",
        engine="deepfilternet",
        target_frames=8,
        buffer_frames=14,
        engine_kwargs={"dfn_block_ms": 40.0, "dfn_context_ms": 300.0},
        requires="DeepFilterNet",
        approx_rtf=0.28,
        engine_latency_ms=50.0,
    ),
    Preset(
        key="high",
        label="High quality",
        engine="deepfilternet",
        target_frames=6,
        buffer_frames=12,
        engine_kwargs={"dfn_block_ms": 40.0, "dfn_context_ms": 200.0},
        requires="DeepFilterNet",
        approx_rtf=0.28,
        engine_latency_ms=50.0,
    ),
    Preset(
        key="balanced",
        label="Balanced",
        engine="rnnoise",
        target_frames=4,
        buffer_frames=12,
        approx_rtf=0.047,
        engine_latency_ms=10.0,
    ),
    Preset(
        key="responsive",
        label="Responsive",
        engine="rnnoise",
        target_frames=2,
        buffer_frames=8,
        approx_rtf=0.047,
        engine_latency_ms=10.0,
    ),
    Preset(
        key="fastest",
        label="Fastest",
        engine="spectral",
        target_frames=2,
        buffer_frames=8,
        approx_rtf=0.005,
        engine_latency_ms=10.0,
    ),
)

#: Index used when nothing is stored, and when a heavy preset has to fall back.
DEFAULT_INDEX = 2
#: Where to land if DeepFilterNet is not installed.
_FALLBACK_INDEX = DEFAULT_INDEX


def clamp_index(index: int) -> int:
    return max(0, min(int(index), len(PRESETS) - 1))


def preset_at(index: int) -> Preset:
    return PRESETS[clamp_index(index)]


def resolve(index: int, dfn_available: bool) -> tuple[Preset, str | None]:
    """Pick the preset for a slider position, degrading if DFN is missing.

    Returns (preset, note). `note` is a user-facing explanation when the
    requested preset could not be honoured, else None. We degrade rather than
    disable the slider positions so the UI never silently does nothing.
    """
    wanted = preset_at(index)
    if wanted.engine == "deepfilternet" and not dfn_available:
        fallback = PRESETS[_FALLBACK_INDEX]
        return fallback, (
            f"{wanted.label} needs {wanted.requires}, which isn't installed. "
            f"Using {fallback.label} instead."
        )
    return wanted, None
