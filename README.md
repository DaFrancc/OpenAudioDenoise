# OpenAudioDenoise

Real-time microphone noise suppression for Windows. It captures your real
microphone, strips the background noise with an open-source model, and hands the
clean audio to a virtual audio device — so Zoom, Discord, Teams, OBS or anything
else can pick it up as an ordinary microphone.

```
  your mic  ──▶  OpenAudioDenoise  ──▶  "CABLE Input"  ═══  "CABLE Output"  ──▶  Zoom / Discord / Teams
                    (RNNoise)            (we write here)     (they listen here)
```

It also works offline: record yourself straight to a clean WAV, or clean up an
audio file you already have.

---

## Requirements

| | |
|---|---|
| **OS** | Windows 10 or 11 |
| **For live calls** | [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) — a free driver (see below) |
| **To run the .exe** | nothing else |
| **To run from source** | Python 3.10+ |

Windows cannot create a virtual microphone from Python — that needs a kernel
driver. VB-Cable provides one. You only need it for **live calls**; recording
and file cleanup work without it.

---

## Quick start

1. Install VB-Audio Virtual Cable (next section) and reboot.
2. Run `OpenAudioDenoise.exe`.
3. Pick your microphone at the top.
4. Make sure **Send denoised audio to** says `CABLE Input`.
5. Press the power button.
6. In Zoom / Discord / Teams, choose **CABLE Output** as your microphone.

Not sure it's working? Press **Test** on the Live tab. It records you for a few
seconds, denoises it, and plays it back through your speakers so you hear
exactly what the other end will hear.

---

## 1. Install VB-Audio Virtual Cable

1. Download it from <https://vb-audio.com/Cable/> (donationware).
2. Unzip, right-click `VBCABLE_Setup_x64.exe` → **Run as administrator**.
3. **Reboot.** The device does not appear reliably until you do.

The two halves are confusingly named, so to be explicit:

- **CABLE Input** is a *playback* device — this app writes to it.
- **CABLE Output** is a *recording* device — your call app listens to it.

For best results set both to 48 kHz, so nothing in the chain has to resample:
**Sound settings → More sound settings → Playback → CABLE Input → Properties →
Advanced → 48000 Hz**, then the same for CABLE Output under the Recording tab.
This is a quality tweak, not a requirement — a device at any other rate still
works, with Windows converting for it.

---

## 2. Running from source

```bash
git clone git@github.com:DaFrancc/OpenAudioDenoise.git
cd OpenAudioDenoise
pip install -r requirements.txt
pip install --no-deps pyrnnoise
python denoise_gui.py
```

That second `pip` line is deliberate. `pyrnnoise` ships the prebuilt RNNoise
binary we load directly with `ctypes`, but its own dependency chain
(`audiolab` → PyAV) pulls in matplotlib and is currently broken against
PyAV ≥ 18. We use none of its Python code, so `--no-deps` gets us the binary and
nothing else.

Check everything works without touching any hardware:

```bash
python denoise_mic.py --self-test    # runs the denoiser on synthetic audio
python tests.py                      # 47 tests, no microphone required
```

---

## 3. Using the app

### Live tab

The power button starts and stops denoising. Green means audio is flowing; it
only turns green once the stream is actually running, so a failed start can't
look like a success.

The **quality ↔ speed** slider trades noise removal against CPU. Left removes
more background noise, right uses less of your computer. **Balanced** is the
default and is right for most calls.

The **In** and **Out** meters show levels in dBFS with a peak-hold marker; the
marker turns red and the readout says `CLIP` if you're overloading.

**Test** records you, denoises it, and plays it back. It runs the same pipeline
the live path does, so what you hear in the test is what your call sounds like.

### Record tab

Records the denoised microphone straight to disk for as long as you like. You
choose the filename and folder **when you stop**, not before — and if you cancel
the save dialog the audio is still held, so you can save or discard it after.

### File tab

Pick an audio file you already have, denoise it, save the result. Reads WAV,
FLAC, OGG, MP3, AIFF and more; always writes 16-bit WAV.

### Devices

The pickers list only devices that are **connected right now**. Windows
enumerates the same hardware once per audio subsystem, which is why other apps
often show fourteen entries for three microphones, several with truncated names
and some belonging to hardware you unplugged hours ago. This app shows one entry
per device, with its full name.

The list updates by itself when you plug something in or pull it out. One
exception, which the UI tells you about: refreshing the list requires restarting
the audio engine, so while audio is running the change is noted (*"devices
changed"* appears next to **Refresh**) and applied the moment you stop. If a
device disappears mid-call, the app reconnects on its own.

---

## 4. Command line

### The GUI

```bash
python denoise_gui.py --start        # open with the denoiser already running
```

`--start` switches the power button on the moment the window appears, using the
microphone, output device and quality setting remembered from last time — the
same as launching the app and clicking the button. That makes it the flag to put
on a Windows startup shortcut: right-click `OpenAudioDenoise.exe` → *Create
shortcut*, then Properties → *Target* → append ` --start`, and drop the shortcut
into `shell:startup`.

If the stream can't open, the window still appears and shows the error on the
Live tab rather than exiting, so a failed autostart is visible instead of silent.
Anything the app doesn't recognise is passed to Qt, so `-style`, `-platform` and
friends keep working.

### The CLI

The GUI and the CLI share the same engine and pipeline code.

```bash
python denoise_mic.py --list-devices              # show every device with indices
python denoise_mic.py -i CMTECK                   # mic by name, auto-detect VB-Cable
python denoise_mic.py -i 1 -o "CABLE Input"       # explicit devices
python denoise_mic.py --record out.wav            # record instead of live output
python denoise_mic.py --process-file in.wav out.wav
python denoise_mic.py --self-test
```

Useful flags:

| Flag | What it does |
|---|---|
| `-e, --engine` | `rnnoise` (default), `deepfilternet`, `spectral`, `passthrough` |
| `--mix 0.85` | Blend 85% denoised with 15% original, if gating sounds too aggressive |
| `--target-frames 2` | Lower latency, smaller safety buffer |
| `--stats 2` | Print level, CPU and dropout counters every 2 seconds |
| `--duration 30` | Stop automatically after 30 seconds |
| `--config file.json` | Load settings from a file; command-line flags still win |

`--list-devices` deliberately shows **every** device, unlike the GUI — it's a
diagnostic, and hiding devices there would make routing problems harder to find.

---

## 5. Optional: DeepFilterNet

The two left-hand slider positions use [DeepFilterNet3][dfn], which handles
complex, changing noise (keyboards, traffic, other people talking) better than
the default. It is **not** installed by default and **not** bundled in the .exe,
because it needs PyTorch — over a gigabyte — plus a Rust toolchain, and it pins
`numpy < 2`.

Install it into its own virtual environment so it can't downgrade numpy for
everything else on your machine:

```bash
python -m venv .venv-dfn
.venv-dfn\Scripts\pip install deepfilternet sounddevice PySide6-Essentials
.venv-dfn\Scripts\python denoise_gui.py
```

If it isn't installed, those two slider positions say so and fall back to
Balanced rather than silently doing nothing.

[dfn]: https://github.com/Rikorose/DeepFilterNet

---

## 6. Building the .exe

```bash
pip install pyinstaller
python -m PyInstaller --noconfirm --clean OpenAudioDenoise.spec
dist\OpenAudioDenoise.exe --check
```

Produces a single ~66 MB file that runs on a Windows machine with no Python
installed, bundling RNNoise, PortAudio and libsndfile.

**Always run `--check` after building.** A windowed .exe has no console, so a
bundle that lost a native library fails silently the first time someone presses
the power button rather than at build time. `--check` loads every engine, pushes
a frame through each, enumerates devices, and writes a report next to the .exe.

The icon is generated from the same power glyph the app draws, via
`python tools/make_icon.py` — only needed if you change the mark.

If Windows SmartScreen warns on first launch, that's expected for an unsigned
executable: **More info → Run anyway**, or sign it with your own certificate.

---

## 7. Troubleshooting

**My call app doesn't hear anything.**
Check the Live tab says `CABLE Input` under *Send denoised audio to*, the power
button is green, and your call app's microphone is set to **CABLE Output** (not
CABLE Input). Press **Test** to confirm the denoiser itself is working.

**It sounds gated — the starts of my words get cut off.**
RNNoise gates non-speech to digital silence, which is correct but aggressive. Run
`python tools/ab_compare.py 8`, which records one take of you talking and writes
that same take at several strengths so you can compare fairly. If a gentler blend
sounds better, use `--mix 0.85` on the CLI.

**Crackling, stuttering, or robotic audio.**
Your machine is missing deadlines. Move the slider one step to the right, or
raise `--target-frames`. Watch the `xrun` and `drop` counters on the Live tab —
if they climb while you talk, that's the cause.

**The device I want isn't listed.**
The list only shows connected devices. If it's plugged in and still missing,
press **Refresh**. Disabled devices don't appear — check Windows Sound settings.

**"Device unavailable" or a sample-rate error.**
Devices that don't run at 48 kHz are handled automatically: the app asks Windows
to resample, and the Details pane says so (`44100 Hz -> 48000 Hz, converted by
Windows`). Setting the device to 48000 Hz in Windows Sound settings (Properties →
Advanced) is still better where you can — it takes the conversion out of the path
— but it is no longer required. If a device refuses even the converted format,
the error names the rate it does want.

**Audio comes out of the wrong speakers.**
The output pickers remember your last choice. Change it once and it sticks.

---

## How it works

Two independent audio streams rather than one duplex stream, because a
microphone and a virtual cable run on different clocks and would drift apart.
Audio flows: input callback → ring buffer → DSP thread → ring buffer → output
callback. Denoising happens on its own thread so a slow frame costs buffer depth
instead of glitching the stream, and clock drift is corrected by watching how
deep the output buffer sits.

RNNoise is a small recurrent network that runs in about 0.5 ms per 10 ms of
audio — roughly 5% of one CPU core. End-to-end delay is around 100 ms, most of
which is Windows driver latency rather than anything this app controls.

Engines are swappable: subclass `NoiseEngine` in `micdenoise/engines/base.py`,
register it in `micdenoise/engines/__init__.py`, and the pipeline needs nothing
more than `process(frame) -> frame` plus a sample rate and frame size.

## Project layout

```
denoise_gui.py            GUI entry point  (also: --start, --check)
denoise_mic.py            CLI entry point
micdenoise/
  pipeline.py             real-time capture -> denoise -> output
  offline.py              file/buffer processing shared by CLI and GUI
  playback.py             playing a finished buffer through a device
  devices.py              device discovery, filtering and resolution
  cli.py                  command-line interface
  engines/                rnnoise, deepfilternet, spectral, passthrough
  gui/                    PySide6 front end
tools/
  make_icon.py            regenerate assets/icon.ico
  ab_compare.py           record once, hear it processed several ways
tests.py                  47 tests, no hardware required
```

## Status

Verified on Windows 10 with a USB microphone: 27.6 dB of measured noise
reduction on a real capture, zero dropouts over sustained runs, and 42 passing
automated tests that need no audio hardware.

Not yet verified: long-run clock drift over a multi-hour call, and behaviour on
Windows 11. VB-Cable routing is written to spec and tested against an equivalent
virtual device.

## License

MIT — see [LICENSE](LICENSE).

Binary builds bundle:

| Component | License | Source |
|---|---|---|
| [Qt / PySide6](https://doc.qt.io/qtforpython/) | LGPL v3 | [qt.io](https://download.qt.io/official_releases/qt/) |
| [RNNoise](https://gitlab.xiph.org/xiph/rnnoise) | BSD 3-clause | [gitlab.xiph.org](https://gitlab.xiph.org/xiph/rnnoise) |
| [PortAudio](http://www.portaudio.com/) | MIT | [portaudio.com](http://www.portaudio.com/) |
| [libsndfile](https://github.com/libsndfile/libsndfile) | LGPL v2.1 | [github](https://github.com/libsndfile/libsndfile) |

[VB-Audio Virtual Cable](https://vb-audio.com/Cable/) is a separate install by
Vincent Burel — donationware, please donate if you use it.
