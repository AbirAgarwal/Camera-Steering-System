# Camera Steering System (CSS)

A Windows desktop app that uses your webcam and hand tracking to steer a built-in
2D racing simulator, or to send keyboard input to an external PC game. All
processing is local. No webcam footage or hand-tracking data is saved, recorded
or uploaded, and no paid APIs or services are used.

## Verification status

| Item | Status |
|---|---|
| Automated tests (304) | Pass in the verified environment below, from a fresh install of `requirements.txt` |
| Hand model loads (MediaPipe Tasks `HandLandmarker`) | **Verified** |
| Webcam opens and delivers frames | **Verified** |
| One hand detected | Verified on a live camera (`tools/camera_hand_check.py`) |
| Two hands detected, two-hand virtual steering | **Verified physically** (reported by the user on a live camera) |
| Accelerate (right hand) and brake (left hand) | **Fix implemented, not yet verified physically.** Acceleration was being read as braking; see *Hand identity and pedal safety*. Check with *Pedal calibration* and the *Guided Gesture Test* |
| Pause, resume, recalibrate | **Not yet verified.** Use the *Guided Gesture Test* screen to check each one; results are shown on screen and are not saved |
| Tracking-loss behaviour and key release on disarm | Covered by automated tests; not yet checked with a camera |
| External-game key output | Covered by automated tests (recording key sender); not yet checked against a real game |

Only the rows marked **Verified** have been tested on real hardware.

## Requirements and verified environment

Verified on Windows 11 x64 with **Python 3.12.10**:

| Component | Version |
|---|---|
| Python | 3.12.10 (64-bit) |
| numpy | 1.26.4 |
| opencv-contrib-python | 4.11.0.86 |
| mediapipe | 0.10.21 (Tasks API `HandLandmarker`) |
| pygame | 2.6.1 |
| pyautogui | 0.9.54 |
| pytest | 9.2.0 |

- Python 3.13 does **not** work for hand tracking: MediaPipe 0.10.21 has no 3.13
  wheel, and mediapipe 0.10.30 (the only 3.13 build) cannot load the hand model
  (see *Known issues*).
- A webcam is needed only for live tracking. Simulated mode needs none.
- Windows limits paths to 260 characters. Create the virtual environment outside
  the project folder, as below, or pip fails with `WinError 206`.

## Installation

Install Python 3.12 for your user (this leaves any system-wide Python untouched):

```powershell
winget install --id Python.Python.3.12 --exact --scope user
```

The project lives at `D:\Steering` and its virtual environment at
`D:\Steering.venv`, created from the verified Python 3.12 interpreter:

```powershell
& "C:\Users\$env:USERNAME\venvs\css312\Scripts\python.exe" -m venv D:\Steering.venv
D:\Steering.venv\Scripts\python.exe -m pip install -r D:\Steering\requirements.txt
D:\Steering.venv\Scripts\python.exe D:\Steering\tools\setup_model.py
```

The repository already includes `assets/models/hand_landmarker.task`. If it is
missing, `tools/setup_model.py` downloads it from Google's official MediaPipe model
storage into `assets/models/` and checks its SHA-256 hash. It is the only download
the app needs.

Your calibration, settings, pedal calibration, logs and diagnostics are written to
`user_data/` on this machine. That folder is git-ignored and is never committed.
Delete it to reset the app to defaults; it is recreated on the next launch.

## Launching

From `D:\Steering`, the launcher uses `D:\Steering.venv`:

```powershell
.\run_css.ps1                # live camera and hand tracking
.\run_css.ps1 --simulated    # no camera: scripted hand scenarios
.\run_css.ps1 --check        # dependencies and model load
```

Or run the interpreter directly:

```powershell
D:\Steering.venv\Scripts\python.exe D:\Steering\main.py
```

`D:\Steering` is the only project location. All settings, calibration, pedal
calibration and diagnostic exports are stored in `D:\Steering\user_data`.

## Screens

- **Home:** branding, *Start Driving*, *Guided Gesture Test*, live status (camera,
  tracking, hands, calibration, control mode, frame rate), the current
  configuration, a camera preview, and navigation to every other screen.
- **Driving simulator:** a perspective chase camera with a road that scrolls with
  distance, lane markings, kerbs, roadside posts, traffic with shadows and tail
  lights, fog, a vignette and speed streaks. The cockpit shows a speedometer
  (0–200 km/h), a tachometer (0–8000 rpm with a redline), a gear selector,
  throttle and brake bars, a tracking-status pill and the
  driving-mode pill. The virtual steering wheel and gauges move on smoothed values
  so they don't jitter. Display smoothing never changes steering or physics.
- **Guided Gesture Test:** the live camera with hand landmarks, one gesture at a
  time, with instructions, the gestures recognised in this frame, the control
  action produced, activation progress, hand-detection confidence, and a
  pass/fail result. Each gesture gets 15 seconds. You can retry, skip or restart.
  While the test is open nothing is sent to the built-in game or to the keyboard.
- **Calibration, Gestures, Camera setup, External game:** as before, restyled.
- **Settings:** five sections. *Steering* (sensitivity, smoothing, dead zone).
  *Gestures* (gesture sensitivity, links to gesture configuration and the test).
  *Camera* (preview, links to camera setup). *Display* (virtual wheel, wheel
  lock, reset). *External game* (control mode, link to the key bindings).

Screens cross-fade on navigation (0.28 s). Every setting is saved immediately to
the local `user_data` folder (override with `CSS_DATA_DIR`).

## Gestures

| Gesture | How to perform it |
|---|---|
| Accelerate | Right hand open, raised above the wheel line. Higher = more throttle |
| Brake | Left hand open, raised above the wheel line. Higher = more brake |
| Pause | Both open palms raised together |
| Resume | Thumbs up with either hand |
| Recalibrate | Both hands closed into fists, held for about 2 seconds |

Each gesture has an activation delay, an enable switch and a sensitivity setting
on the Gestures screen. Discrete events fire once and have a 1-second cooldown.

### Hand identity and pedal safety

- **Which hand is which.** The picture is mirrored, so the user's right hand is on
  the right of the picture. Identity is carried from frame to frame
  (`core/hand_identity.py`). A hand that has just left the picture and returns is
  not trusted until both hands are visible together. A single hand with no
  trusted identity gets no side and produces no pedal. Position alone is never
  used to call a lone hand "left".
- **Overlapping hands.** Hands closer than about 0.10 of the frame height have no
  identity. Both stay neutral until they separate. If your arms cross at the
  moment they separate, the picture order decides, so cross-check the overlay.
- **Accelerate and brake are exclusive.** Only one pedal can run. If both hands
  are raised by similar amounts, both pedals stay neutral. A pedal that is running
  keeps control while the other hand moves.
- **Hysteresis.** A pedal starts at its engage height and stops only below half of
  it, so a hand hovering near the threshold does not flicker.
- **Pedal calibration** (*Gestures → Pedal calibration*). Raise the right hand for
  accelerate, then the left hand for brake, hold each for a second, check the
  reading and confirm. A recording is rejected if the wrong hand is raised, both
  hands are raised, the hand is not identified, or the raise is too small. Nothing
  is saved until you confirm. Saved to `user_data/pedal_calibration.json` only.
- **Diagnostic overlay.** The guided gesture test and pedal calibration show, for
  each hand: its side, how that side was decided, its pose, screen and wrist
  coordinates, its raise, what it recognised, and why a pedal is not running.
  Hand-detection confidence is labelled as such, never as gesture confidence.
- **Guided test conflicts.** During the accelerate step, a brake engagement fails
  the step, and the reverse holds for brake. The reason is shown.
Pause, resume and recalibration suppress the pedals. A right fist is neutral: it neither
accelerates nor brakes.
Lowering a hand releases the pedal immediately.

### Steering while a pedal is used

Three things keep a raised hand from turning the wheel. They apply only when the
calibration has per-hand heights, because without them a turned wheel looks like a
raised hand.

- **Raise removed from the angle.** The steering angle is measured from the palms.
  Raising a palm moves its palm line, so the part of a raise beyond a 0.02 dead band
  is taken out of the angle, measured at the wheel angle where the raise began. The
  raise is not re-measured at the live angle, so the raised palm cannot feed back into
  the angle. Only the hand that began the raise is corrected.
- **Approach hold.** A hand 0.02 or more above its expected height holds the steering
  output at its last value while it rises, for at most 3 seconds.
- **Pedal candidate hold.** While a pedal is only a candidate (not yet running), the
  reference heights stop moving. A running pedal does not hold the steering or the
  reference, so a turn made while accelerating is not read as a raised hand.

A candidate that does not activate, or an approach, that lasts more than 3 seconds
re-synchronises the reference, so a resting hand cannot freeze the steering.
Known limits, to check on the webcam: while a pedal hand is raised the steering holds
its last value, so a turn made while accelerating does not steer until the hand is
lowered; the first 0.02 of a raise can move the palm line by about 3 degrees before
the hold starts; a wheel flicked to 30 degrees in 0.1 second with a hand raised can
leave the brake on for up to 3 seconds.

Pause and resume are whole-scene poses. They also count when the two palms are too
close together for the identity tracker to tell them apart. Pedals still use only
identified hands.

## Using the app

1. **Camera setup:** pick the camera and apply.
2. **Calibration:** hold both hands on an imaginary wheel and follow the steps.
   Recalibrate any time from the Calibration screen or with the two-fist gesture.
3. **Guided Gesture Test:** run each gesture and confirm it is recognised.
4. **Driving:** play the built-in simulator (keys P pause, R restart, Esc menu), or
5. **External game:** bind keys to match the game, focus the game window, then arm
   (3-second countdown). Disarm on the External screen to stop sending keys.
   Disarming and shutdown release every held key.

## Tools

- `tools/camera_hand_check.py [seconds] [camera_index]` opens a live preview
  window with hand landmarks, the hand count, FPS, latency, the two-hand angle and
  a wheel indicator. Press Q or ESC, or close the window, to stop. It saves,
  records and transmits nothing.
- `tools/check_environment.py` (`main.py --check`) reports dependency versions and
  whether the hand model actually loads.
- `tools/setup_model.py` downloads and verifies the hand model.

## Tests

```powershell
D:\Steering.venv\Scripts\python.exe -m pytest -p no:cacheprovider -o addopts="" -q
```

The suite (304 tests) covers:

- **Steering isolation:** `tests/test_steering_isolation.py` runs the real tracking
  pipeline with synthetic hands. Raising the right hand (accelerate) or the left hand
  (brake) must not move the steering, normal two-hand
  steering must still follow the wheel, and steering must resume without a jump.
- **Live diagnostics:** `tests/test_live_diagnostics.py` checks the calculation
  path (raise against the calibrated heights, saved thresholds reaching the live
  engine, identity source, timers, rejection reasons) and the local export.

- **Automated, no hardware:** steering maths and smoothing, dead zones, gesture
  classification and timing, calibration, key release on disarm and shutdown,
  settings persistence, the simulated pipeline, the simulator and drivetrain, the
  guided gesture-test state machine, animation helpers, screen transitions,
  settings sections and persistence, the gesture-test routing (no keys sent), the
  letterboxed preview, and the drawing helpers of the camera tool.
- **Model loading:** `tests/test_hand_model.py` loads the real MediaPipe model and
  runs it on blank frames (skipped if the model file is missing).
- **Performance budgets:** `tests/test_performance.py` checks that the driving,
  road and gesture-test frames stay within generous ceilings. These are not
  benchmarks.
- **Real webcam and real gestures:** not part of the automated suite. Use the
  Guided Gesture Test and `tools/camera_hand_check.py`.

`CSS_SCREENSHOT_DIR=<folder>` makes the UI smoke test save a PNG of every screen.

## Known issues and limitations

- **Python 3.13 hand tracking is broken.** `mediapipe 0.10.30` (the only 3.13
  build) ships `libmediapipe.dll` without the `free` export its Python bindings
  need, so the hand model cannot load. A shim that routed `free` to the C runtime
  crashed with an access violation and is not used. Use the Python 3.12
  environment above.
- The window is a fixed 1280 × 800 design. Layouts do not resize with the window.
- The simulator has traffic but no obstacles other than cars.
- Keyboard output only. Games that need a gamepad or DirectInput/XInput are not
  supported. Games with anti-cheat may block synthetic keys.
- Keys go to whichever window has focus. Keep the game focused while armed.
- Single camera, single user. Lighting and camera angle strongly affect tracking.

## Troubleshooting

- `--check` reports the hand model as failed: you are probably running Python
  3.13. Use the 3.12 environment. `--simulated` works without the model.
- No camera found: close other apps that use the camera, then rescan on Camera setup.
- Gestures not recognised: improve lighting, hold the hand 40–70 cm away with the
  palm facing the camera, and run the Guided Gesture Test to see what is detected.
- Keys do nothing in an external game: focus the game window and check that the
  External screen shows *armed*.

## Project layout

```
run_css.ps1                launcher (uses D:\Steering.venv)
main.py                    entry point (--simulated, --check)
config/settings.py         settings model, defaults, validation, SettingsStore
core/                      camera, hand tracking, steering, calibration, gestures,
                           pipeline, gesture-test state machine
controllers/               keyboard controller and input manager (arming, release)
simulator/                 vehicle and drivetrain, environment, game logic, renderer
ui/                        app shell, theme, animation, widgets, components, screens
tools/                     camera_hand_check.py, check_environment.py, setup_model.py,
                           diagnostics/ (offline analysis scripts)
tests/                     pytest suite
requirements.txt           pinned, verified dependencies
assets/models/             hand_landmarker.task (committed; setup_model.py restores it)
user_data/                 local settings, calibration and logs (never uploaded)
```
