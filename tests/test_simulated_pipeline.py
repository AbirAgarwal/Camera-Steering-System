"""The tracking pipeline driven by simulated landmarks: no webcam, no MediaPipe.

Most tests call ``step`` with a fake clock for determinism. One test runs the
real background thread with the simulated camera and detector.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

from config.settings import Settings
from core.calibration import CalibrationData, make_calibration
from core.controls import ControlFrame
from core.gesture_engine import PAUSE
from core.simulated_source import (SCENARIOS, SimulatedCapture, SimulatedHandDetector,
                                   neutral_calibration, scenario_hands)
from core.synthetic import FIST, OPEN_PALM, raised_hand, synth_hand, wheel_hands
from core.tracking_pipeline import HAND_LOSS_TIMEOUT_S, TrackingPipeline

FRAME = np.zeros((400, 640, 3), dtype=np.uint8)   # aspect 1.6, matches wheel_hands default


class StubCapture:
    def start(self): pass
    def stop(self): pass
    def latest(self): return None, 0
    status = "connected"
    message = ""


class StubDetector:
    def detect(self, frame, ts): return []
    def close(self): pass


def make_pipeline(calibration=None, settings=None, on_calibrated=None):
    return TrackingPipeline(StubCapture(), StubDetector(), settings or Settings(),
                            calibration=calibration, on_calibrated=on_calibrated)


def drive(pipe, hands_fn, seconds, start=0.0, fps=30.0):
    snap = None
    t = start
    for i in range(int(seconds * fps)):
        t = start + i / fps
        snap = pipe.step(FRAME, hands_fn(t), t)
    return snap, t


def test_without_calibration_steering_is_refused():
    pipe = make_pipeline(calibration=None)
    snap, _ = drive(pipe, lambda t: list(wheel_hands(30.0)), 0.5)
    assert snap.status == "needs_calibration"
    assert snap.steering == 0.0


def test_steering_follows_wheel_angle_with_calibration():
    settings = Settings(steering_smoothing=0.0, dead_zone=0.0, steering_sensitivity=1.0)
    pipe = make_pipeline(calibration=neutral_calibration(), settings=settings)
    snap, _ = drive(pipe, lambda t: list(wheel_hands(30.0)), 0.3)
    assert snap.status == "tracking"
    assert snap.steering == pytest.approx(0.5, abs=0.02)   # 30 of 60 degrees right


def test_turning_left_gives_negative_steering():
    settings = Settings(steering_smoothing=0.0, dead_zone=0.0)
    pipe = make_pipeline(calibration=neutral_calibration(), settings=settings)
    snap, _ = drive(pipe, lambda t: list(wheel_hands(-45.0)), 0.3)
    assert snap.steering == pytest.approx(-0.75, abs=0.02)


def test_hand_loss_releases_controls():
    settings = Settings(steering_smoothing=0.0, dead_zone=0.0)
    pipe = make_pipeline(calibration=neutral_calibration(), settings=settings)
    _, t = drive(pipe, lambda t: list(wheel_hands(30.0)), 0.5)
    snap, _ = drive(pipe, lambda t: [], HAND_LOSS_TIMEOUT_S + 0.3, start=t + 1 / 30)
    assert snap.status == "no_hands"
    assert snap.controls == ControlFrame()
    assert snap.controls.tracking_ok is False


def test_single_hand_briefly_holds_steering_then_centres():
    settings = Settings(steering_smoothing=0.0, dead_zone=0.0)
    pipe = make_pipeline(calibration=neutral_calibration(), settings=settings)
    _, t = drive(pipe, lambda t: list(wheel_hands(30.0)), 0.5)
    left, _ = wheel_hands(30.0)
    snap, t2 = drive(pipe, lambda t: [left], 0.15, start=t + 1 / 30)
    assert snap.steering == pytest.approx(0.5, abs=0.05)   # grace period: held
    snap, _ = drive(pipe, lambda t: [left], 0.8, start=t2 + 1 / 30)
    assert snap.steering == 0.0                              # grace expired: centred


def test_pedal_freezes_steering():
    settings = Settings(steering_smoothing=0.0, dead_zone=0.0)
    pipe = make_pipeline(calibration=neutral_calibration(), settings=settings)
    _, t = drive(pipe, lambda t: list(wheel_hands(30.0)), 0.5)
    left = synth_hand((0.40, 0.45), (True, True, False, False))
    right = raised_hand((0.85, 0.30), OPEN_PALM)
    # let the accelerate gesture engage (activation delay), then hold the wheel
    engaged, t = drive(pipe, lambda t: [left, right], 0.5, start=t + 1 / 30)
    assert engaged.throttle > 0
    held, _ = drive(pipe, lambda t: [left, right], 0.5, start=t + 1 / 30)
    assert held.steering == pytest.approx(engaged.steering, abs=1e-9)


def test_turning_the_wheel_does_not_accelerate():
    """Regression: a normal turn lifts one hand; it must not count as a pedal."""
    settings = Settings(steering_smoothing=0.0, dead_zone=0.0)
    pipe = make_pipeline(calibration=neutral_calibration(), settings=settings)
    snap, _ = drive(pipe, lambda t: list(wheel_hands(55.0 * math.sin(t))), 4.0)
    assert snap.throttle == 0.0 and snap.brake == 0.0


def test_gesture_events_are_queued_and_popped_once():
    pipe = make_pipeline(calibration=neutral_calibration())
    drive(pipe, lambda t: [raised_hand((0.25, 0.28), OPEN_PALM),
                           raised_hand((0.75, 0.28), OPEN_PALM)], 1.5)
    events = pipe.pop_events()
    assert events.count(PAUSE) == 1
    assert pipe.pop_events() == []


def test_calibration_takes_over_and_saves():
    saved = []
    pipe = make_pipeline(calibration=None, on_calibrated=saved.append)
    pipe.begin_calibration()
    t = 0.0
    steps = [(0.0, 1.5), (0.0, 2.2), (-40.0, 3.2)]
    for angle, secs in steps:
        snap, t = drive(pipe, lambda _t, a=angle: list(wheel_hands(a)), secs, start=t)
        assert snap.status == "calibrating"
        assert snap.controls.tracking_ok is False
    assert not saved
    drive(pipe, lambda _t: list(wheel_hands(40.0)), 3.4, start=t)   # right turn
    assert saved, "on_calibrated was not called"
    assert pipe.calibration is not None
    assert pipe.calibration.left_angle_deg == pytest.approx(-40.0, abs=1.0)
    assert pipe.calibration.left_hand_y is not None   # per-hand heights recorded
    assert not pipe.is_calibrating


def test_camera_missing_is_reported_and_neutral():
    pipe = make_pipeline(calibration=neutral_calibration())
    pipe._camera_ready = False
    snap = pipe.step(FRAME, list(wheel_hands(30.0)), 1.0)
    assert snap.status == "camera_missing"
    assert snap.controls.tracking_ok is False


def test_preview_is_only_published_when_enabled():
    pipe = make_pipeline(calibration=neutral_calibration(),
                         settings=Settings(camera_preview=False))
    snap = pipe.step(FRAME, list(wheel_hands(0.0)), 0.0)
    assert snap.preview is None
    pipe.apply_settings(Settings(camera_preview=True))
    snap = pipe.step(FRAME, list(wheel_hands(0.0)), 0.1)
    assert snap.preview is FRAME


def test_fps_is_reported():
    pipe = make_pipeline(calibration=neutral_calibration())
    snap, _ = drive(pipe, lambda t: list(wheel_hands(0.0)), 1.0)
    assert 25 <= snap.fps <= 35


def test_recognised_gestures_are_shown_before_they_activate():
    pipe = make_pipeline(calibration=neutral_calibration())
    snap = pipe.step(FRAME, [synth_hand((0.4, 0.5), FIST), synth_hand((0.6, 0.5), FIST)], 0.0)
    assert "recalibrate" in snap.recognised_gestures
    assert "recalibrate" not in snap.active_gestures
    assert snap.gesture_progress["recalibrate"] == 0.0


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_scenario_produces_valid_hands(scenario):
    for t in np.linspace(0, 20, 81):
        hands = scenario_hands(scenario, float(t))
        assert len(hands) in (0, 1, 2)
        for hand in hands:
            assert hand.points.shape == (21, 3)


def test_scenario_names_validated():
    with pytest.raises(ValueError):
        SimulatedHandDetector("wormhole")


def test_threaded_pipeline_runs_with_simulated_camera_and_detector():
    """End-to-end: background threads, simulated hardware, real timing."""
    settings = Settings(camera_preview=True)
    pipe = TrackingPipeline(SimulatedCapture(fps=60), SimulatedHandDetector("sweep"),
                            settings, calibration=neutral_calibration())
    pipe.start()
    try:
        deadline = time.monotonic() + 3.0
        snap = pipe.snapshot()
        while time.monotonic() < deadline and snap.status != "tracking":
            time.sleep(0.05)
            snap = pipe.snapshot()
        assert snap.status == "tracking"
        assert snap.both_hands
        time.sleep(0.6)   # let the fps window fill
        snap = pipe.snapshot()
        assert -1.0 <= snap.steering <= 1.0
        assert snap.fps > 5
    finally:
        pipe.stop()
    assert pipe.snapshot().status == "idle"


def test_threaded_pipeline_releases_controls_when_no_hands():
    pipe = TrackingPipeline(SimulatedCapture(fps=60), SimulatedHandDetector("none"),
                            Settings(), calibration=neutral_calibration())
    pipe.start()
    try:
        time.sleep(1.0)
        snap = pipe.snapshot()
        assert snap.status in ("no_hands", "idle")
        assert snap.controls.tracking_ok is False
    finally:
        pipe.stop()
