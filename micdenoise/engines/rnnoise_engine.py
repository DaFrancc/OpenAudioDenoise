"""RNNoise engine — the default.

RNNoise is a small recurrent net (GRU) trained for real-time speech denoising.
It runs on 10 ms frames at 48 kHz and costs almost nothing: measured here at
~0.6 ms per 10 ms frame, i.e. ~6% of one core.

We bind the native library with ctypes directly rather than going through
``pyrnnoise``'s high-level wrapper. That wrapper imports ``audiolab``/PyAV to do
file I/O and resampling, which (a) we do not need for a live stream and (b) is
currently broken against PyAV >= 18 (``av.option`` was removed). We only want
the DLL, and the C API is four functions wide.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from pathlib import Path

import numpy as np

from .base import EngineUnavailable, NoiseEngine

#: RNNoise is hard-wired to 48 kHz / 480-sample frames by its trained model.
RNNOISE_SAMPLE_RATE = 48000
RNNOISE_FRAME_SIZE = 480

#: RNNoise works on floats that carry int16 *magnitudes* (roughly -32768..32767),
#: not the [-1, 1] the rest of this program uses.
_INT16_SCALE = 32768.0

_LIB_NAMES = {
    "win32": "rnnoise.dll",
    "darwin": "librnnoise.dylib",
}


def _library_filename() -> str:
    return _LIB_NAMES.get(sys.platform, "librnnoise.so")


def _candidate_paths() -> list[Path]:
    """Places to look for the native library, in priority order."""
    candidates: list[Path] = []

    override = os.environ.get("MICDENOISE_RNNOISE_LIB")
    if override:
        candidates.append(Path(override))

    # A frozen build (PyInstaller) unpacks bundled files into a temp directory
    # that is not a normal site-packages layout, so neither importing pyrnnoise
    # nor scanning sys.path reliably finds the DLL there. Look explicitly, and
    # look early: a bundled binary is definitively the one we shipped with.
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        candidates.append(Path(bundle) / _library_filename())
        candidates.append(Path(bundle) / "pyrnnoise" / _library_filename())

    # pyrnnoise ships a prebuilt binary in its package directory. We use it as a
    # convenient way to get the DLL without asking the user to build C code.
    try:
        import pyrnnoise  # noqa: F401  (only imported to locate its directory)

        pkg_dir = Path(pyrnnoise.__file__).parent
    except Exception:
        # Importing the package executes its __init__, which may raise if its
        # own optional dependencies are broken. Fall back to locating the
        # installed directory without importing it.
        pkg_dir = None
        for entry in sys.path:
            probe = Path(entry) / "pyrnnoise"
            if probe.is_dir():
                pkg_dir = probe
                break
    if pkg_dir is not None:
        candidates.append(pkg_dir / _library_filename())

    found = ctypes.util.find_library("rnnoise")
    if found:
        candidates.append(Path(found))

    return candidates


def _load_library() -> ctypes.CDLL:
    tried: list[str] = []
    for path in _candidate_paths():
        tried.append(str(path))
        if not path.exists() and path.parent != Path("."):
            continue
        try:
            return ctypes.CDLL(str(path))
        except OSError:
            continue
    raise EngineUnavailable(
        "Could not load the RNNoise native library.\n"
        "Install the prebuilt binary with:\n"
        "    pip install pyrnnoise\n"
        "or point MICDENOISE_RNNOISE_LIB at a librnnoise you built yourself.\n"
        f"Looked in: {tried or '(no candidates)'}"
    )


class RNNoiseEngine(NoiseEngine):
    name = "rnnoise"
    sample_rate = RNNOISE_SAMPLE_RATE
    frame_size = RNNOISE_FRAME_SIZE
    # RNNoise is causal and adds no lookahead beyond its own frame.
    latency_ms = 10.0

    def __init__(self, sample_rate: int = RNNOISE_SAMPLE_RATE) -> None:
        if sample_rate != RNNOISE_SAMPLE_RATE:
            raise EngineUnavailable(
                f"RNNoise only runs at {RNNOISE_SAMPLE_RATE} Hz (asked for {sample_rate} Hz). "
                "Leave --samplerate at its default, or pick a different engine."
            )
        self._lib = _load_library()
        self._bind()
        reported = self._lib.rnnoise_get_frame_size()
        if reported != RNNOISE_FRAME_SIZE:
            # Guard against a differently-configured build of the library.
            self.frame_size = reported
        self._state = self._lib.rnnoise_create(None)
        if not self._state:
            raise EngineUnavailable("rnnoise_create() returned NULL")
        # Preallocated scratch buffer: the audio callback path must not allocate.
        self._scratch = np.zeros(self.frame_size, dtype=np.float32)
        self._ptr = self._scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def _bind(self) -> None:
        lib = self._lib
        lib.rnnoise_create.argtypes = [ctypes.c_void_p]
        lib.rnnoise_create.restype = ctypes.c_void_p
        lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
        lib.rnnoise_destroy.restype = None
        lib.rnnoise_get_frame_size.argtypes = []
        lib.rnnoise_get_frame_size.restype = ctypes.c_int
        lib.rnnoise_process_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.rnnoise_process_frame.restype = ctypes.c_float

    def process(self, frame: np.ndarray) -> np.ndarray:
        if self._state is None:
            raise RuntimeError("RNNoiseEngine used after close()")
        n = len(frame)
        if n == self.frame_size:
            np.multiply(frame, _INT16_SCALE, out=self._scratch)
        else:
            # Short final frame: zero-pad into the scratch buffer.
            self._scratch[:n] = frame * _INT16_SCALE
            self._scratch[n:] = 0.0

        # in-place: same pointer for input and output
        self.last_speech_prob = float(
            self._lib.rnnoise_process_frame(self._state, self._ptr, self._ptr)
        )

        out = np.empty(n, dtype=np.float32)
        np.multiply(self._scratch[:n], 1.0 / _INT16_SCALE, out=out)
        return out

    def reset(self) -> None:
        if self._state:
            self._lib.rnnoise_destroy(self._state)
        self._state = self._lib.rnnoise_create(None)
        self._scratch.fill(0.0)
        self.last_speech_prob = None

    def close(self) -> None:
        if getattr(self, "_state", None):
            self._lib.rnnoise_destroy(self._state)
            self._state = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
