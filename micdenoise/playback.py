"""Playing a finished buffer through a real output device.

This exists because ``sounddevice.play()`` is not equivalent to what
:class:`~micdenoise.pipeline.DenoisePipeline` does on its output side, and the
difference is audible. Handing ``sd.play()`` a 1-D mono array makes it open the
stream with **one** channel; most Windows endpoints are two-channel, and under
WASAPI shared mode the mismatch is resolved by whatever conversion PortAudio
happens to apply rather than by us. It also skips the sample-rate check the
pipeline runs before opening anything.

So this module mirrors the pipeline's output stage instead:

* open with ``min(2, max_output_channels)`` channels and duplicate mono across
  them, exactly as the live path does;
* validate the rate against the device first, so a mismatch is a clear error
  rather than a distorted noise;
* feed from a callback, so playback is not at the mercy of how promptly a
  Python loop comes back around.
"""

from __future__ import annotations

import threading
from typing import Callable

import numpy as np
import sounddevice as sd

from . import devices as dev


def play_array(
    audio: np.ndarray,
    samplerate: int,
    device_spec: str | int | None = None,
    *,
    should_cancel: Callable[[], bool] | None = None,
    blocksize: int = 480,
    on_position: Callable[[float], None] | None = None,
) -> bool:
    """Play a mono float32 buffer. Blocks until it finishes or is cancelled.

    Returns True if playback ran to the end, False if it was cancelled.
    Raises :class:`~micdenoise.devices.DeviceError` if the chosen device cannot
    take this audio, rather than playing something wrong.
    """
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if not len(audio):
        return True

    out_dev = dev.resolve(device_spec, "output")
    channels = min(2, out_dev.max_output_channels) or 1
    # Non-None when the device only takes this rate with Windows resampling;
    # the stream has to be opened exactly as it was checked.
    extra = dev.check_samplerate(out_dev, "output", samplerate, channels)

    finished = threading.Event()
    pos = 0
    total = len(audio)

    def callback(outdata, frames, time_info, status) -> None:
        nonlocal pos
        chunk = audio[pos:pos + frames]
        n = len(chunk)
        if n:
            # Broadcast mono into every channel. This is the step sd.play()
            # does not do for us when it opens a single-channel stream.
            outdata[:n, :] = chunk[:, None]
        if n < frames:
            outdata[n:, :] = 0.0
            pos = total
            raise sd.CallbackStop
        pos += frames

    with sd.OutputStream(
        device=out_dev.index,
        channels=channels,
        samplerate=samplerate,
        blocksize=blocksize,
        dtype="float32",
        latency="low",
        extra_settings=extra,
        callback=callback,
        finished_callback=finished.set,
    ):
        while not finished.wait(0.05):
            if should_cancel is not None and should_cancel():
                return False
            if on_position is not None:
                on_position(min(1.0, pos / total))
    if on_position is not None:
        on_position(1.0)
    return True
