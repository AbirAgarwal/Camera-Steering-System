"""Simulated camera and hand detector.

Lets the whole application run without a webcam or MediaPipe model. It exposes
the same ``latest()`` / ``detect()`` interface as the real capture thread and
detector, so the tracking pipeline cannot tell the difference.

Scenarios
---------
neutral   both hands on the wheel, straight ahead
sweep     both hands on the wheel, slowly turning left and right
demo      sweep, plus scripted pedal, pause and resume gestures
dropout   demo, but hands disappear for one second every five seconds
none      no hands at all
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from core.calibration import CalibrationData
from core.camera import CONNECTED
from core.landmarks import Hand
from core.synthetic import (FIST, OPEN_PALM, WHEEL_GRIP, raised_hand, synth_hand,
                            wheel_hands, wheel_reference_y)

SCENARIOS = ("demo", "sweep", "neutral", "dropout", "none")
DEMO_PERIOD_S = 16.0


def scenario_hands(scenario: str, t: float) -> list[Hand]:
    """Hands visible at time ``t`` (seconds) for the named scenario."""
    if scenario == "none":
        return []
    if scenario == "neutral":
        left, right = wheel_hands(0.0)
        return [left, right]
    if scenario == "dropout" and (t % 5.0) >= 4.0:
        return []
    if scenario == "sweep" or scenario == "dropout":
        angle = 60.0 * math.sin(2 * math.pi * t / 8.0)
        left, right = wheel_hands(angle)
        return [left, right]

    # demo: a repeating script of driving actions
    phase = t % DEMO_PERIOD_S
    if phase < 8.0:
        angle = 60.0 * math.sin(2 * math.pi * phase / 8.0)
        left, right = wheel_hands(angle)
        return [left, right]
    if phase < 10.0:   # right hand up: accelerate
        left = synth_hand((0.40, 0.55), WHEEL_GRIP, label="Left")
        right = raised_hand((0.78, 0.30), OPEN_PALM, label="Right")
        return [left, right]
    if phase < 12.0:   # left hand up: brake
        left = raised_hand((0.22, 0.30), OPEN_PALM, label="Left")
        right = synth_hand((0.60, 0.55), WHEEL_GRIP, label="Right")
        return [left, right]
    if phase < 14.0:   # both palms up: pause
        left = raised_hand((0.25, 0.28), OPEN_PALM, label="Left")
        right = raised_hand((0.75, 0.28), OPEN_PALM, label="Right")
        return [left, right]
    # thumbs up with the right hand: resume
    left = synth_hand((0.40, 0.55), WHEEL_GRIP, label="Left")
    right = raised_hand((0.70, 0.45), FIST, thumb_up=True, label="Right")
    return [left, right]


class SimulatedCapture:
    """Produces blank frames at a fixed rate, mimicking CameraCapture."""

    def __init__(self, width: int = 640, height: int = 480, fps: float = 30.0) -> None:
        self.width = width
        self.height = height
        self._period = 1.0 / fps
        self._lock = threading.Lock()
        self._frame = np.zeros((height, width, 3), dtype=np.uint8)
        self._frame_id = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def status(self) -> str:
        return CONNECTED

    @property
    def message(self) -> str:
        return "Simulated camera (no hardware)"

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="simulated-camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def latest(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            return self._frame, self._frame_id

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                self._frame_id += 1
            self._stop.wait(self._period)


class SimulatedHandDetector:
    """Returns scripted landmarks for the current scenario."""

    def __init__(self, scenario: str = "demo", clock_offset: float = 0.0) -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario {scenario!r}; choose from {SCENARIOS}")
        self.scenario = scenario
        self._t0 = time.monotonic() - clock_offset

    def detect(self, frame_bgr: np.ndarray | None, timestamp_s: float) -> list[Hand]:
        return scenario_hands(self.scenario, timestamp_s - self._t0)

    def close(self) -> None:
        return None


def neutral_calibration() -> CalibrationData:
    """Calibration matching the simulated geometry (used by tests and demos)."""
    left_y, right_y = wheel_reference_y(-60.0), wheel_reference_y(60.0)
    return CalibrationData(
        neutral_angle_deg=0.0, left_angle_deg=-60.0, right_angle_deg=60.0,
        neutral_wrist_y=0.5, created_at="simulated",
        left_hand_y=(left_y[0], 0.5, right_y[0]),
        right_hand_y=(left_y[1], 0.5, right_y[1]))
