"""Notice when audio hardware is plugged in or unplugged.

Windows broadcasts ``WM_DEVICECHANGE`` to every top-level window when the device
tree changes. No registration is needed for ``DBT_DEVNODES_CHANGED``, which is
the message that covers USB microphones and headsets appearing and vanishing --
``RegisterDeviceNotification`` is only required for the narrower
interface-class notifications we do not need.

Three details this module exists to get right:

* **Dispatch.** The event filter is a plain ``QAbstractNativeEventFilter``
  subclass held by composition, *not* a class inheriting from both it and
  ``QObject``. Shiboken does not reliably dispatch the virtual through that
  multiple-inheritance MRO, and the failure is silent: the filter simply never
  runs. Signals therefore live on the wrapper and the filter forwards to it.
* **Bursts.** One physical plug event produces several messages as the device
  enumerates. They are debounced into a single signal.
* **Cost.** Acting on the signal means re-enumerating PortAudio, which tears the
  library down and back up and destroys any open stream. This module only
  reports that something changed; deciding *when* it is safe to act is the
  window's job.
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, QTimer, Signal

WM_DEVICECHANGE = 0x0219
DBT_DEVNODES_CHANGED = 0x0007
DBT_DEVICEARRIVAL = 0x8000
DBT_DEVICEREMOVECOMPLETE = 0x8004

_INTERESTING = (DBT_DEVNODES_CHANGED, DBT_DEVICEARRIVAL, DBT_DEVICEREMOVECOMPLETE)
_WINDOWS_MSG = b"windows_generic_MSG"


class _NativeFilter(QAbstractNativeEventFilter):
    """Single-inheritance filter, so the virtual actually gets dispatched."""

    def __init__(self, on_device_change) -> None:
        super().__init__()
        self._on_device_change = on_device_change
        #: Set after the first parse failure, so a broken assumption is
        #: reported once instead of being swallowed on every message.
        self.error: str | None = None

    def nativeEventFilter(self, event_type, message):
        try:
            if bytes(event_type) == _WINDOWS_MSG:
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == WM_DEVICECHANGE and msg.wParam in _INTERESTING:
                    self._on_device_change()
        except Exception as exc:
            # Never break event delivery for the whole application over this.
            if self.error is None:
                self.error = f"{type(exc).__name__}: {exc}"
        return False, 0


class DeviceWatcher(QObject):
    """Emits :attr:`changed` once per settled burst of device-change messages."""

    changed = Signal()

    def __init__(self, debounce_ms: int = 900, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(debounce_ms)
        self._timer.timeout.connect(self.changed)
        self._filter = _NativeFilter(self._timer.start)

    @property
    def error(self) -> str | None:
        return self._filter.error

    def install(self, app) -> None:
        # Qt stores the filter by pointer and does not take ownership, so the
        # reference held in self._filter is what keeps it alive.
        app.installNativeEventFilter(self._filter)

    def remove(self, app) -> None:
        app.removeNativeEventFilter(self._filter)


def install(app, parent: QObject | None = None) -> DeviceWatcher | None:
    """Attach a watcher to `app`. Returns None where this is not supported."""
    if sys.platform != "win32":
        return None
    watcher = DeviceWatcher(parent=parent)
    watcher.install(app)
    return watcher
