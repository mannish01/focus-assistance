<p align="center">
  <img src="docs/logo.svg" width="132" alt="Focus Assistance logo">
</p>

<h1 align="center">Focus Assistance</h1>

<p align="center">
  A desktop focus coach that watches a webcam and nudges you back to work when your attention slips.
</p>

<p align="center">
  <a href="https://github.com/mannish01/focus-assistance/actions/workflows/ci.yml"><img src="https://github.com/mannish01/focus-assistance/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/platform-linux%20%C2%B7%20macOS%20%C2%B7%20Windows-lightgrey" alt="Linux, macOS, Windows">
</p>

<p align="center">
  <img src="docs/screenshot.png" alt="Focus Assistance HUD showing a phone distraction" width="960">
</p>

<p align="center"><sub>The HUD while a phone is detected — green box around the phone.</sub></p>

<p align="center">
  <img src="docs/screenshot-eyes.png" alt="Focus Assistance HUD with eyes closed" width="960">
</p>

<p align="center"><sub>Eyes closed — green eye box and face outline.</sub></p>

> **Try it without a camera**
> ```bash
> python -m focus_assistance --simulate
> ```
> You get a 34-second loop — focus → look away → phone → drowsy → focus — with the full
> HUD, spoken alerts, and CSV log. `--headless` runs it with no window.

---

## What it does

Focus Assistance is a real-time desk monitor. It watches the camera, decides whether you
look focused, and responds with a visual banner and a spoken nudge when you don't.

- **Eyes closed** — detects sustained eye closure (drowsiness or a long blink) using EAR plus an eye-crop contrast fallback, and says *"Sleeping detected for 10 seconds. Wake him up."* with a distinct two-tone beep.
- **Looking away** — detects a sustained sideways head/gaze shift and says *"Looking away for 5 seconds. Return to your task."*
- **Phone detected** — finds a phone with a lightweight object detector and says *"Phone detected for 5 seconds. Put it away."*
- **No face** — notices when you step out of frame and says *"Step back into the camera."*

Alerts are **debounced**: a blink, a passing hand, or a momentary detection has to persist
for a set time before it counts. A cooldown and a per-minute cap keep one long distraction
from turning into a machine-gun of nagging.

Everything runs on your machine. Frames are not uploaded, and the log contains numeric
signals — not video or face images.

---

## Quick start

Requires Python 3.10+ (3.10–3.12 is the safest for the MediaPipe wheels), `pip`, and a camera
for live use.

```bash
git clone https://github.com/mannish01/focus-assistance.git
cd focus-assistance

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e .
```

Then, with no camera:

```bash
python -m focus_assistance --simulate
```

Or with your camera (check indices first):

```bash
python -m focus_assistance --list-cameras
python -m focus_assistance
```

The first run downloads the YOLO weights (`yolov8n.pt`, ~6 MB) once; after that it works offline.

On Debian/Ubuntu, spoken alerts need `espeak-ng`:

```bash
sudo apt install espeak-ng
```

If audio is unavailable, the app falls back to visual alerts and keeps running.

---

## Features

| | |
| --- | --- |
| Real-time loop | Camera frames processed through a fast preview path, with a 30 FPS default target |
| Four distraction signals | Eyes closed, looking away, phone present, no face |
| Visual + audio alerts | HUD banner/bars plus pyttsx3 speech and a short local beep on a background thread |
| Green detection boxes | Green box around the phone while it is detected; eye box + face outline when eyes are closed |
| Debounce + hysteresis | Per-signal timers, 0.6 s evidence windows, dual eye thresholds, gaze deadband |
| Anti-nagging | Per-reason cooldown and a maximum alerts-per-minute budget |
| Session log | CSV written every frame with signals, state, and alerts |
| Camera-free mode | Scripted scene for demos, screenshots, and tests |
| Headless mode | `--headless` for servers/CI; `--screenshot` bakes the HUD into an image |
| Testable core | The focus rules are pure Python with no third-party dependencies |

---

## How it works

```mermaid
flowchart LR
    A[Webcam frame] --> B[Perception]
    B --> C[MediaPipe FaceMesh]
    B --> D[YOLOv8 phone detector]
    C --> E[Observation]
    D --> E
    E --> F[FocusEngine]
    F --> G[Focus state]
    F --> H[Alert]
    H --> I[HUD + spoken nudge]
    F --> J[CSV session log]
```

### 1. Perception

**Face and eyes.** MediaPipe FaceMesh returns 468 landmarks. The app takes the six-point
eye contours for each eye and computes the eye aspect ratio:

```
EAR = (||p1-p2|| + ||p5-p4||) / (2 * ||p0-p3||)
```

EAR is around 0.25–0.35 when awake and drops below ~0.20 when the eyes close. The smaller
of the two eyes is used, so one closed eye still counts. The gaze signal is a heuristic:
the nose tip's horizontal offset, divided by face width, using the face corners at
landmarks 234 and 454. It is deliberately cheap and runs every frame.

**Phone.** YOLOv8n runs on a downscaled frame and keeps only the COCO "cell phone" class
(67). A detection must clear a confidence threshold and cover at least a minimum fraction
of the frame, which rejects tiny false positives. YOLO runs every frame by default
and holds its answer in between only if you raise `--phone-interval`, so a phone gets a
green box immediately and the 5 s alert follows quickly.

### 2. Decision layer

The engine is a small state machine, not a model. For each distraction it tracks how long
a signal has been continuously active:

| Signal | Rule | Delay |
| --- | --- | --- |
| Eyes closed | EAR below a personal threshold (default 0.22, based on your open-eye baseline) for at least half of the last 0.6 s, or the eye crop losing at least 15% of its contrast | 10.0 s |
| Looking away | \|nose offset\| above 0.22 for at least half of the last 0.6 s | 5.0 s |
| Phone | confidence ≥ 0.45 and box area ≥ 0.6% | 5.0 s |
| No face | no face track for 3.0 s | 3.0 s |

The 0.6 s windows reject blinks and single-frame landmark noise: a blink or one jumpy gaze
sample cannot start a timer, while a sustained closure/turn still does. The eye threshold is
recalibrated from your recent open-eye EAR, so people with naturally smaller eyes are not
penalised. Some feeds have eyelid landmarks that barely move; for those, a second independent
signal watches the eye crop itself — the standard deviation of the eye pixels against the
recent open-eye contrast — so a closed lid still alarms after the same 10 s.

If several signals are active, the most actionable one gets the first word: phone, then
eyes, then gaze, then no face. The HUD warns at half the delay so the display reacts early
while the spoken alert waits for sustained evidence.

### 3. Response

- The HUD shows a status chip, the active reason, three signal bars, and an alert banner.
- A phone is outlined in green as soon as YOLO sees it; closed eyes get a green eye box and a
  thin face outline (the debug view shows the EAR limit and the eye-crop contrast).
- Every alert plays a short local beep (generated on the fly, no audio files); sleeping alerts use a
  distinct two-tone wake pattern. If TTS is available, a spoken nudge plays on a worker thread.
- Every frame is appended to `session.csv` with timestamps, state, reasons, raw signals,
  alert text, and the measured FPS.

---

## Configuration

Copy the example and edit it, or pass `--config`:

```bash
cp config.example.json config.json
python -m focus_assistance --config config.json
```

```json
{
  "eye_closed_seconds": 1.2,
  "gaze_seconds": 2.0,
  "phone_seconds": 1.0,
  "no_face_seconds": 3.0,
  "alert_cooldown": 10.0,
  "max_alerts_per_minute": 6,
  "phone_confidence": 0.45,
  "phone_min_area": 0.006
}
```

A local `config.json` in the working directory is loaded automatically when `--config`
is not passed. Unknown keys are rejected, so a typo fails loudly instead of being ignored.

Tuning tips: harsh office lighting can make EAR noisy — raise `eye_closed_seconds` rather
lowering the threshold. False phone hits from similar objects — raise `phone_confidence`
or `phone_min_area`. If you want fewer nudges overall, raise the delays or the cooldown.

---

## Command line

| Option | Default | Purpose |
| --- | --- | --- |
| `--camera INDEX` | `0` | Camera to use |
| `--simulate` | off | Scripted synthetic scene instead of a camera |
| `--headless` | off | No preview window |
| `--max-frames N` | `0` | Stop after N frames (0 = until quit) |
| `--fps N` | `30` | Capture/demo frame-rate target |
| `--width W` / `--height H` | `1280` / `720` | Capture resolution |
| `--model NAME` | `yolov8n.pt` | YOLO model name or path |
| `--phone-interval N` | `1` | Run YOLO every N frames (1 = every frame) |
| `--config PATH` | — | JSON config file |
| `--log PATH` | `session.csv` | CSV log; use `-` to disable |
| `--no-audio` | off | Speech only; the beep still plays |
| `--no-beep` | off | Disable the alert beep |
| `--screenshot PATH` | — | Save a HUD frame (works with `--headless`) |
| `--screenshot-at SECONDS` | `11` | When to take the screenshot |
| `--list-cameras` | — | Show cameras that open and read a frame |
| `--version` | — | Print version |

Keys in the preview window: **Q** quit, **M** mute/unmute, **P** pause/resume.

Examples:

```bash
# Demo with a window, 200 frames
python -m focus_assistance --simulate --max-frames 200

# Headless demo for a CI-ish smoke test
python -m focus_assistance --simulate --headless --max-frames 300 --log -

# Capture a HUD image (phone phase)
python -m focus_assistance --simulate --headless --screenshot docs/screenshot-phone.png --screenshot-at 17.5 --max-frames 700

# Capture the drowsy / eye-close screen
python -m focus_assistance --simulate --headless --screenshot docs/screenshot-eyes.png --screenshot-at 29.5 --max-frames 1000

# Use camera 1 and a longer patience before the no-face nudge
python -m focus_assistance --camera 1 --config config.json
```

---

## Project layout

```text
focus-assistance/
├── focus_assistance/
│   ├── beep.py               # generated alert beep + player fallback
│   ├── engine.py           # pure focus rules: thresholds, timers, priority, limits
│   ├── perception.py       # MediaPipe landmarks + YOLOv8 phone detection
│   ├── capture.py          # webcam source and camera discovery
│   ├── simulated.py        # scripted scene, preview renderer, null source
│   ├── overlay.py          # HUD drawing
│   ├── speech.py           # background TTS worker
│   ├── session_logger.py   # CSV logger
│   ├── app.py              # frame loop (injectable for tests)
│   ├── config.py           # JSON loading/validation
│   └── cli.py              # argument parsing and wiring
├── tests/
├── docs/
│   ├── logo.svg
│   ├── screenshot.png
│   ├── screenshot-phone.png
│   └── screenshot-eyes.png
├── config.example.json
└── pyproject.toml
```

The engine has no OpenCV, NumPy, or model imports, which is why the rule tests run in a
plain CI job with just `pytest`.

---

## Tests and CI

```bash
python -m pytest -q
```

The suite covers the engine's debounce/hysteresis behavior, blink/spike rejection,
priority when several signals are active, cooldown and rate limiting, reset, config
validation, the scripted scenario, a headless 1000-frame session that must log real
alerts, landmark math, the beep player/rate limit, and the CLI end to end. The HUD smoke
test skips automatically when OpenCV isn't installed. There are 34 tests.

GitHub Actions runs the tests on Python 3.10 and 3.12 on every push and pull request.

---

## Privacy

- Video frames are processed locally and never sent to a server.
- No telemetry, no accounts, no cloud calls after the YOLO weights are downloaded.
- `session.csv` contains numeric signals and text alerts, not images.
- The only network request is the initial model download (unless you supply a local model).

---

## Troubleshooting

**"could not open camera"**  
Run `--list-cameras` to see which indices work. On Linux, make sure you are in the `video`
group (`sudo usermod -aG video $USER`, then log out/in) and that no other app holds the
camera exclusively. Try `--camera 1`.

**Black or frozen preview**  
Try a smaller `--width/--height`, or another camera index. If the camera only works under
a different display/session, run from a desktop session rather than a remote shell.

**No sound**  
Install `espeak-ng` for spoken alerts. The beep uses the first available of `paplay`,
`aplay`, or `ffplay`; if none exist, install `pulseaudio-utils`, `alsa-utils`, or `ffmpeg`.
Use `--no-beep` to silence the beep while keeping speech, or `--no-audio` to keep the beep
but silence speech.

**Slow FPS**  
The default runs YOLO every frame for the fastest phone response. If FPS is too low, raise
`--phone-interval` to `2` or `3`, or lower `--width/--height`. The HUD shows measured FPS.
A laptop on battery may throttle the camera; plug in power if FPS collapses.

**Too many false phone alerts**  
Check `phone_confidence` and `phone_min_area` in the config. A phone seen at an angle or
from far away may be genuinely small — raise `phone_min_area` rather than ignoring phones
altogether.

**Model download fails**  
The first run needs network access to fetch `yolov8n.pt`. Put a model file at the given
`--model` path or run once online.

---

## Roadmap

- Fine calibration for gaze and lighting (the EAR baseline is automatic).
- Better gaze estimation from 3D head pose instead of a nose-offset heuristic.
- Distinguish a phone in hand from a phone on the desk.
- Focus reports over time: sessions, distraction minutes, dominant reasons.
- System-tray app and global hotkeys for desktop polish.
- More voices/languages for the spoken nudges.

---

## Contributing

Issues and pull requests are welcome. For rule changes, add a test in
`tests/test_engine.py` first; the engine is intentionally dependency-free so the behavior
stays easy to reason about. Keep the commit focused and run `python -m pytest -q`.

## License

MIT — see [LICENSE](LICENSE).