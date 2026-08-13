"""Audio device discovery and selection.

Devices are resolved by *name* rather than index wherever possible. PortAudio
indices are not stable across a device list refresh -- which is exactly what we
do when recovering from a mic being unplugged -- so remembering index 23 is a
good way to reopen the wrong device after a reconnect.
"""

from __future__ import annotations

from dataclasses import dataclass

import sounddevice as sd

#: Substrings identifying VB-Audio Virtual Cable's playback endpoint. Writing
#: here is what makes the denoised audio show up as "CABLE Output" to call apps.
CABLE_OUTPUT_HINTS = ("cable input", "vb-audio virtual cable", "vb-audio point")

#: Host APIs preferred when a name matches on several. WASAPI first: lowest
#: latency on modern Windows. MME is the high-latency fallback that always works.
HOSTAPI_PREFERENCE = ("Windows WASAPI", "Windows DirectSound", "MME", "Windows WDM-KS")


class DeviceError(RuntimeError):
    """Raised for an unresolvable or unusable device selection."""


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float

    def channels_for(self, kind: str) -> int:
        return self.max_input_channels if kind == "input" else self.max_output_channels

    def label(self) -> str:
        return f"[{self.index}] {self.name} ({self.hostapi})"


def refresh() -> None:
    """Re-enumerate devices.

    PortAudio caches the device list at initialisation, so a device plugged in
    (or removed) after start is invisible until we bounce the library.
    """
    try:
        sd._terminate()
    except Exception:
        pass
    sd._initialize()


def all_devices() -> list[Device]:
    hostapis = sd.query_hostapis()
    out: list[Device] = []
    for i, d in enumerate(sd.query_devices()):
        api = hostapis[d["hostapi"]]["name"] if d["hostapi"] < len(hostapis) else "?"
        out.append(
            Device(
                index=i,
                name=d["name"].strip(),
                hostapi=api,
                max_input_channels=d["max_input_channels"],
                max_output_channels=d["max_output_channels"],
                default_samplerate=d["default_samplerate"],
            )
        )
    return out


def devices_for(kind: str) -> list[Device]:
    return [d for d in all_devices() if d.channels_for(kind) > 0]


#: The host API whose device list reflects what is actually connected now.
#: WASAPI enumerates Core Audio endpoints that are present and enabled at this
#: moment; MME, DirectSound and WDM-KS keep serving entries for hardware that
#: has been unplugged.
ACTIVE_HOSTAPI = "Windows WASAPI"

#: Pseudo-devices that mean "whatever Windows picks" rather than real hardware.
#: Useful to PortAudio, confusing in a picker next to actual device names.
_ROUTER_HINTS = ("sound mapper", "primary sound driver", "primary sound capture")


def _is_router(name: str) -> bool:
    low = name.lower()
    return any(hint in low for hint in _ROUTER_HINTS)


def selectable_devices(kind: str) -> list[Device]:
    """Devices worth offering to a user in a picker.

    Windows enumerates the same hardware once per host API, so a machine with
    four microphones shows fourteen entries, several of them truncated to MME's
    31-character limit and several belonging to hardware that is no longer
    plugged in. Restricting to :data:`ACTIVE_HOSTAPI` solves all three at once:
    one entry per endpoint, full names, and only what is connected.

    Falls back to the host-API-ranked list with routers removed if WASAPI
    reports nothing, so this still returns something usable on a machine where
    WASAPI is unavailable. The CLI's ``--list-devices`` deliberately keeps
    showing everything -- it is a diagnostic, and hiding devices there would
    make a routing problem harder to see, not easier.
    """
    everything = devices_for(kind)
    active = [d for d in everything if d.hostapi == ACTIVE_HOSTAPI]
    if active:
        return active

    ranked = sorted(
        (d for d in everything if not _is_router(d.name)),
        key=lambda d: (_hostapi_rank(d.hostapi), d.name),
    )
    seen: set[str] = set()
    unique: list[Device] = []
    for d in ranked:
        if d.name.lower() in seen:
            continue
        seen.add(d.name.lower())
        unique.append(d)
    return unique


def names_match(a: str, b: str) -> bool:
    """True if two names refer to the same endpoint seen through different APIs.

    MME truncates device names to 31 characters, so one pair of speakers is
    ``"VG27A (NVIDIA High Definition A"`` under MME and
    ``"VG27A (NVIDIA High Definition Audio)"`` under WASAPI. Comparing those for
    equality silently fails, so compare with truncation tolerance instead. The
    20-character floor keeps a short name like "Headphones" from matching every
    device that happens to start the same way.
    """
    a, b = a.strip().lower(), b.strip().lower()
    if a == b:
        return True
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    return len(shorter) >= 20 and longer.startswith(shorter)


def default_selectable(kind: str) -> Device | None:
    """The system default device, expressed as an entry of selectable_devices().

    :func:`default_device` reports whichever host API PortAudio defaults to,
    which on Windows is MME -- and that index does not appear in the WASAPI
    list at all. Looking it up by index therefore misses, and a caller that
    treats the miss as "no preference" ends up pointing at whichever device
    sorted first rather than the one Windows is actually set to use.
    """
    candidates = selectable_devices(kind)
    if not candidates:
        return None
    default = default_device(kind)
    if default is None:
        return candidates[0]
    for d in candidates:
        if d.index == default.index:
            return d
    for d in candidates:
        if names_match(d.name, default.name):
            return d
    return candidates[0]


def _hostapi_rank(name: str) -> int:
    for i, api in enumerate(HOSTAPI_PREFERENCE):
        if api.lower() == name.lower():
            return i
    return len(HOSTAPI_PREFERENCE)


def default_device(kind: str) -> Device | None:
    try:
        idx = sd.default.device[0 if kind == "input" else 1]
    except Exception:
        return None
    if idx is None or idx < 0:
        return None
    for d in all_devices():
        if d.index == idx:
            return d
    return None


def find_cable_output() -> Device | None:
    """Locate VB-Cable's playback side ("CABLE Input"), preferring low-latency APIs."""
    matches = [
        d
        for d in devices_for("output")
        if any(h in d.name.lower() for h in CABLE_OUTPUT_HINTS)
    ]
    if not matches:
        return None
    matches.sort(key=lambda d: _hostapi_rank(d.hostapi))
    return matches[0]


def resolve(spec: str | int | None, kind: str, hostapi: str | None = None) -> Device:
    """Resolve a user-supplied device spec to a concrete device.

    Accepts an integer index, a numeric string, or a case-insensitive substring
    of the device name. ``None`` selects the system default (for output, VB-Cable
    if we can find it -- that is the whole point of the tool).
    """
    candidates = devices_for(kind)
    if not candidates:
        raise DeviceError(f"No {kind} devices found at all.")

    if hostapi:
        filtered = [d for d in candidates if hostapi.lower() in d.hostapi.lower()]
        if not filtered:
            apis = sorted({d.hostapi for d in candidates})
            raise DeviceError(f"No {kind} device on host API {hostapi!r}. Present: {', '.join(apis)}")
        candidates = filtered

    if spec is None or spec == "":
        if kind == "output":
            cable = find_cable_output()
            if cable is not None and (not hostapi or hostapi.lower() in cable.hostapi.lower()):
                return cable
        dflt = default_device(kind)
        if dflt is not None and dflt in candidates:
            return dflt
        if dflt is not None:
            return dflt
        raise DeviceError(f"No default {kind} device; pass one explicitly.")

    if isinstance(spec, int) or (isinstance(spec, str) and spec.strip().lstrip("-").isdigit()):
        idx = int(spec)
        for d in all_devices():
            if d.index == idx:
                if d.channels_for(kind) <= 0:
                    raise DeviceError(
                        f"Device {idx} ({d.name!r}) has no {kind} channels. "
                        f"Run --list-devices to see valid {kind}s."
                    )
                return d
        raise DeviceError(f"No device with index {idx}. Run --list-devices.")

    needle = str(spec).strip().lower()
    exact = [d for d in candidates if d.name.lower() == needle]
    partial = [d for d in candidates if needle in d.name.lower()]
    pool = exact or partial
    if not pool:
        raise DeviceError(
            f"No {kind} device matching {spec!r}. Run --list-devices to see the list."
        )
    pool = sorted(pool, key=lambda d: (_hostapi_rank(d.hostapi), d.index))
    best_rank = _hostapi_rank(pool[0].hostapi)
    tied = [d for d in pool if _hostapi_rank(d.hostapi) == best_rank]
    if len(tied) > 1:
        listing = "\n".join(f"    {d.label()}" for d in tied)
        raise DeviceError(
            f"{spec!r} matches several {kind} devices on the same host API:\n{listing}\n"
            "Use the numeric index instead."
        )
    return pool[0]


def wasapi_autoconvert(device: Device):
    """Stream settings that let WASAPI convert rates for us, or None.

    WASAPI shared mode normally refuses every rate but the one the device is
    set to in Windows, because the shared mixer runs at exactly that rate --
    which is why a 44.1 kHz microphone reports "Invalid sample rate" against
    our 48 kHz engines. ``AUTOCONVERTPCM`` asks the Windows audio engine to
    insert its own sample-rate converter, so the mismatch costs a resample
    instead of failing outright.

    Returns None for anything this cannot apply to: non-WASAPI host APIs (MME
    and DirectSound already resample unconditionally) and non-Windows builds of
    sounddevice, which have no WasapiSettings at all.
    """
    if device.hostapi != ACTIVE_HOSTAPI:
        return None
    settings = getattr(sd, "WasapiSettings", None)
    if settings is None:
        return None
    try:
        return settings(auto_convert=True)
    except TypeError:
        # auto_convert arrived in sounddevice 0.5; older builds only offer
        # exclusive mode, which is the opposite of what we want here.
        return None


def check_samplerate(device: Device, kind: str, samplerate: int, channels: int):
    """Fail early, with an actionable message, if the device rejects the format.

    Returns the ``extra_settings`` the stream must be opened with: None when the
    device takes the format as-is, and a WASAPI auto-convert object when it only
    accepts it with Windows resampling in the way. Callers must pass the result
    to their stream, since a format that only checks out *with* conversion will
    fail to open without it.
    """
    check = sd.check_input_settings if kind == "input" else sd.check_output_settings
    try:
        check(device=device.index, channels=channels, samplerate=samplerate)
        return None
    except Exception as exc:
        direct_error = exc

    # Only now, having established the device will not take the rate directly.
    # Conversion is a fallback rather than the default: when the rates already
    # match, going through the Windows resampler would add latency and lose
    # quality for nothing.
    extra = wasapi_autoconvert(device)
    if extra is not None:
        try:
            check(
                device=device.index, channels=channels,
                samplerate=samplerate, extra_settings=extra,
            )
        except Exception:
            pass
        else:
            return extra

    hint = ""
    native = int(device.default_samplerate) if device.default_samplerate else 0
    if "cable" in device.name.lower():
        hint = (
            "\nHint: open Windows Sound settings -> the CABLE device -> Advanced, "
            f"and set its default format to {samplerate} Hz."
        )
    elif native and native != samplerate:
        hint = (
            f"\nHint: this device runs at {native} Hz and would not convert to "
            f"{samplerate} Hz. Set it to {samplerate} Hz in Windows Sound settings "
            "(Properties -> Advanced), or try --hostapi MME, which always resamples."
        )
    raise DeviceError(
        f"{device.label()} will not accept {channels} ch @ {samplerate} Hz as {kind}: "
        f"{direct_error}{hint}"
    ) from direct_error


def format_device_table() -> str:
    """Human-readable device listing for --list-devices."""
    devices = all_devices()
    if not devices:
        return "No audio devices found."

    din = default_device("input")
    dout = default_device("output")
    cable = find_cable_output()

    width = max((len(d.name) for d in devices), default=20)
    width = min(max(width, 20), 52)

    lines = [
        f"{'':>2} {'idx':>4}  {'name'.ljust(width)}  {'host api':<20} {'in':>3} {'out':>4} {'rate':>7}",
        f"{'':>2} {'-'*4}  {'-'*width}  {'-'*20} {'-'*3} {'-'*4} {'-'*7}",
    ]
    for d in devices:
        marks = ""
        if din and d.index == din.index:
            marks += ">"
        if dout and d.index == dout.index:
            marks += "<"
        if cable and d.index == cable.index:
            marks += "*"
        name = d.name if len(d.name) <= width else d.name[: width - 1] + "…"
        lines.append(
            f"{marks:>2} {d.index:>4}  {name.ljust(width)}  {d.hostapi:<20} "
            f"{d.max_input_channels:>3} {d.max_output_channels:>4} {int(d.default_samplerate):>7}"
        )

    lines.append("")
    lines.append("  > default input    < default output    * VB-Cable (denoised audio goes here)")
    if cable is None:
        lines.append("")
        lines.append(
            "  VB-Audio Virtual Cable was not found. Install it from\n"
            "  https://vb-audio.com/Cable/ and reboot, or pass --output explicitly."
        )
    else:
        lines.append("")
        lines.append(
            f"  Found VB-Cable: {cable.label()}\n"
            "  Point your call app's microphone at \"CABLE Output\"."
        )
    return "\n".join(lines)
