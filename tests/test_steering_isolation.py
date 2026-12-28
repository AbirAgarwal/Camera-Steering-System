"""Pedal gestures must not steer the car. Runs the real tracking pipeline
(TrackingPipeline.step) with synthetic hands on a wheel, so the palm-angle
calculation, the pedal decision and the steering output are all exercised
together. These check the software path only, not a physical webcam session."""
import pytest

from config.settings import Settings
from core.calibration import make_calibration
from core.synthetic import (OPEN_PALM, WHEEL_GRIP, raised_hand, synth_hand,
                            wheel_hands, wheel_reference_y)
from core.steering import apply_dead_zone
from core.tracking_pipeline import TrackingPipeline

ASPECT = 4 / 3
FPS = 30.0


def calibration():
    """Neutral at 0 deg, full lock at -60 / +60 deg. The per-hand heights follow the
    wheel geometry used by the synthetic hands, as a real calibration records them:
    turning the wheel lifts one wrist and lowers the other."""
    left_y = tuple(wheel_reference_y(a)[0] for a in (-60.0, 0.0, 60.0))
    right_y = tuple(wheel_reference_y(a)[1] for a in (-60.0, 0.0, 60.0))
    return make_calibration(0.0, -60.0, 60.0, neutral_wrist_y=0.5,
                            left_hand_y=left_y, right_hand_y=right_y)


def pipeline():
    return TrackingPipeline(None, None, Settings(), calibration())


def scene(angle_deg=0.0, right_raise=0.0, left_raise=0.0):
    """Both hands on the wheel at ``angle_deg``, with optional raises of either hand."""
    left, right = wheel_hands(angle_deg, aspect=ASPECT)
    lx, ly = left.wrist_xy
    rx, ry = right.wrist_xy
    left_hand = raised_hand((lx, ly - left_raise), WHEEL_GRIP if left_raise == 0 else OPEN_PALM)
    right_hand = (raised_hand((rx, ry - right_raise), OPEN_PALM)
                  if right_raise else synth_hand((rx, ry), WHEEL_GRIP))
    if left_raise == 0:
        left_hand = synth_hand((lx, ly), WHEEL_GRIP)
    return [left_hand, right_hand]


class Driver:
    """Feeds one frame at a time, with a clock at FPS."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.t = 0.0
        self.frame = 0
        self.snaps = []

    def run(self, seconds, hands_fn):
        for _ in range(int(round(seconds * FPS))):
            self.frame += 1
            self.t += 1 / FPS
            snap = self.pipe.step(None, hands_fn(self.frame), self.t, frame_id=self.frame)
            self.snaps.append(snap)
        return self.snaps[-1]


def ramp(start, end, seconds):
    """Linear change from start to end over ``seconds`` (at FPS frames)."""
    steps = max(1, int(round(seconds * FPS)))
    return [start + (end - start) * min(1.0, (i + 1) / steps) for i in range(steps)]


def drive_raise(driver, hand, raise_to, hold_s, angle=0.0, hold_frames_fn=None):
    """Raise one hand over 0.3 s, then hold it for ``hold_s``."""
    values = ramp(0.0, raise_to, 0.3)
    for v in values:
        driver.run(1 / FPS, lambda _f, v=v: scene(angle, **{hand: v}))
    return driver.run(hold_s, lambda _f: scene(angle, **{hand: raise_to}))


# ------------------------------------------------ the reported symptom
def test_raising_the_right_hand_to_accelerate_does_not_turn_the_wheel():
    d = Driver(pipeline())
    d.run(1.0, lambda _f: scene(0.0))
    rest = d.snaps[-1].steering
    worst = 0.0
    for v in ramp(0.0, 0.25, 0.3):
        s = d.run(1 / FPS, lambda _f, v=v: scene(0.0, right_raise=v)).steering
        worst = max(worst, abs(s - rest))
    s = d.run(2.0, lambda _f: scene(0.0, right_raise=0.25))
    worst = max([worst] + [abs(x.steering - rest) for x in d.snaps[-60:]])
    assert s.throttle > 0, "the accelerate gesture must still work"
    assert worst < 0.03, f"steering moved by {worst:.3f} while accelerating"


def test_raising_the_left_hand_to_brake_does_not_turn_the_wheel():
    d = Driver(pipeline())
    d.run(1.0, lambda _f: scene(0.0))
    rest = d.snaps[-1].steering
    worst = 0.0
    for v in ramp(0.0, 0.25, 0.3):
        d.run(1 / FPS, lambda _f, v=v: scene(0.0, left_raise=v))
        worst = max(worst, abs(d.snaps[-1].steering - rest))
    s = d.run(2.0, lambda _f: scene(0.0, left_raise=0.25))
    worst = max([worst] + [abs(x.steering - rest) for x in d.snaps[-60:]])
    assert s.brake > 0, "the brake gesture must still work"
    assert worst < 0.03, f"steering moved by {worst:.3f} while braking"


# -------------------------------------------------- normal steering kept
def test_normal_two_hand_steering_still_follows_the_wheel():
    d = Driver(pipeline())
    for angle in ramp(0.0, 30.0, 1.0):
        d.run(1 / FPS, lambda _f, a=angle: scene(a))
    s = d.run(2.0, lambda _f: scene(30.0))
    expected = apply_dead_zone(calibration().normalise(30.0), 0.08)   # 0.4565
    assert s.steering == pytest.approx(expected, abs=0.02)
    assert s.throttle == 0.0 and s.brake == 0.0


def test_steering_resumes_without_a_jump_after_the_pedal_is_lowered():
    d = Driver(pipeline())
    d.run(1.0, lambda _f: scene(0.0))
    rest = d.snaps[-1].steering
    drive_raise(d, "right_raise", 0.25, 2.0)
    before = [s.steering for s in d.snaps]
    # lower the hand back to the wheel and keep driving straight
    lowering = ramp(0.25, 0.0, 0.5)
    for v in lowering:
        d.run(1 / FPS, lambda _f, v=v: scene(0.0, right_raise=v))
    d.run(1.0, lambda _f: scene(0.0))
    series = [s.steering for s in d.snaps]
    per_frame = max(abs(b - a) for a, b in zip(series, series[1:]))
    assert per_frame < 0.05, f"steering jumped by {per_frame:.3f} in one frame"
    assert d.snaps[-1].steering == pytest.approx(rest, abs=0.03)
