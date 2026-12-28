"""Regression tests for two live problems:

* pause (both open palms) and resume (thumbs up) must work through the real
  tracking pipeline, including when the two palms are close together, and must
  reach the simulator as a paused game that stays paused until resumed;
* raising a hand to accelerate or brake must not turn the steering wheel, and
  normal steering must still work and resume smoothly after a pedal.

All of this runs on synthetic hands through TrackingPipeline.step, so it checks the
software path only. It does not verify the webcam."""
import copy

import numpy as np
import pytest

from config.settings import GESTURE_DEFAULTS, Settings
from core.calibration import make_calibration
from core.controls import ControlFrame, NEUTRAL
from core.gesture_engine import ACCELERATE, BRAKE, GESTURE_NAMES, GestureEngine
from core.synthetic import (FIST, OPEN_PALM, WHEEL_GRIP, raised_hand, synth_hand,
                            wheel_hands, wheel_reference_y)
from core.tracking_pipeline import TrackingPipeline
from simulator.game import RacingGame

ASPECT = 4 / 3
FPS = 30.0
FRAME = np.zeros((4, 4, 3), dtype=np.uint8)


def calibration():
    """Neutral at 0 deg, full lock at -60 / +60 deg, with per-hand heights."""
    left_y = tuple(wheel_reference_y(a)[0] for a in (-60.0, 0.0, 60.0))
    right_y = tuple(wheel_reference_y(a)[1] for a in (-60.0, 0.0, 60.0))
    return make_calibration(0.0, -60.0, 60.0, neutral_wrist_y=0.5,
                            left_hand_y=left_y, right_hand_y=right_y)


def pipeline():
    return TrackingPipeline(None, None, Settings(), calibration())


def wheel(angle=0.0):
    left, right = wheel_hands(angle, aspect=ASPECT)
    return left, right


class Clock:
    """Feeds one frame at a time and collects the events each frame produced."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.t = 0.0
        self.frame = 0
        self.events = []
        self.snaps = []

    def run(self, seconds, hands_fn):
        for _ in range(int(round(seconds * FPS))):
            self.frame += 1
            self.t += 1 / FPS
            snap = self.pipe.step(FRAME, hands_fn(self.frame), self.t, frame_id=self.frame)
            self.events += self.pipe.pop_events()
            self.snaps.append(snap)
        return self.snaps[-1]


def scene(angle=0.0, right_raise=0.0, left_raise=0.0):
    """Both hands on the wheel at ``angle``, with optional raises of either hand."""
    left, right = wheel(angle)
    lx, ly = left.wrist_xy
    rx, ry = right.wrist_xy
    if right_raise:
        right_hand = raised_hand((rx, ry - right_raise), OPEN_PALM)
    else:
        right_hand = synth_hand((rx, ry), WHEEL_GRIP)
    if left_raise:
        left_hand = raised_hand((lx, ly - left_raise), OPEN_PALM)
    else:
        left_hand = synth_hand((lx, ly), WHEEL_GRIP)
    return [left_hand, right_hand]


def ramp(start, end, seconds):
    steps = max(1, int(round(seconds * FPS)))
    return [start + (end - start) * min(1.0, (i + 1) / steps) for i in range(steps)]


# ------------------------------------------------------- 1-4. pause and resume
def test_both_open_palms_activate_pause_through_the_pipeline():
    clock = Clock(pipeline())
    clock.run(1.0, lambda _f: list(wheel()))
    clock.run(1.0, lambda _f: [raised_hand((0.30, 0.25), OPEN_PALM),
                               raised_hand((0.70, 0.25), OPEN_PALM)])
    assert clock.events.count("pause") == 1
    assert "pause" in clock.snaps[-1].active_gestures


def test_both_open_palms_close_together_still_pause():
    """The identity tracker cannot separate palms that are very close; pause must not
    depend on that. Pedals still do (see the safety tests)."""
    clock = Clock(pipeline())
    clock.run(1.0, lambda _f: list(wheel()))
    clock.run(1.0, lambda _f: [raised_hand((0.46, 0.25), OPEN_PALM),
                               raised_hand((0.52, 0.25), OPEN_PALM)])
    assert "pause" in clock.events


def test_pause_stays_paused_until_resume_in_the_game():
    game = RacingGame(seed=1)
    game.update(1 / 30, ControlFrame(pause=True, tracking_ok=True))
    assert game.paused
    speed = game.vehicle.speed
    for _ in range(90):
        game.update(1 / 30, ControlFrame(throttle=1.0, steering=1.0, tracking_ok=True))
    assert game.paused, "neutral and pedal frames must not unpause the game"
    assert game.vehicle.speed == speed, "the car must not move while paused"
    game.update(1 / 30, ControlFrame(resume=True, tracking_ok=True))
    assert not game.paused


def test_thumbs_up_resumes_through_the_pipeline_and_the_app_mapping():
    from ui.app import App
    clock = Clock(pipeline())
    clock.run(1.0, lambda _f: list(wheel()))
    clock.run(1.0, lambda _f: [raised_hand((0.30, 0.25), OPEN_PALM),
                               raised_hand((0.70, 0.25), OPEN_PALM)])
    assert "pause" in clock.events
    clock.run(1.0, lambda _f: [synth_hand((0.30, 0.5), WHEEL_GRIP),
                               raised_hand((0.70, 0.45), FIST, thumb_up=True)])
    assert clock.events.count("resume") == 1
    frame = App._control_frame(clock.snaps[-1], ["resume"])
    assert frame.resume and not frame.pause


def test_pause_and_resume_reach_the_game_through_the_pipeline():
    pipe = pipeline()
    clock = Clock(pipe)
    game = RacingGame(seed=2)
    clock.run(1.0, lambda _f: list(wheel()))
    clock.run(1.0, lambda _f: [raised_hand((0.46, 0.25), OPEN_PALM),
                               raised_hand((0.52, 0.25), OPEN_PALM)])
    game.update(1 / 30, ControlFrame(pause="pause" in clock.events, tracking_ok=True))
    assert game.paused
    clock.run(1.0, lambda _f: [synth_hand((0.30, 0.5), WHEEL_GRIP),
                               raised_hand((0.70, 0.45), FIST, thumb_up=True)])
    game.update(1 / 30, ControlFrame(resume="resume" in clock.events, tracking_ok=True))
    assert not game.paused


# ------------------------------------------------ 5-8. steering while pedalling
def drive(clock, seconds, angle=0.0, right=0.0, left=0.0):
    return clock.run(seconds, lambda _f: scene(angle, right_raise=right, left_raise=left))


def worst_move_during_raise(raise_seconds, pedal="right", angle=0.0):
    clock = Clock(pipeline())
    drive(clock, 2.0, angle)                   # let the smoothing settle first
    rest = clock.snaps[-1].steering
    worst = 0.0
    for value in ramp(0.0, 0.25, raise_seconds):
        kw = {"right_raise": value} if pedal == "right" else {"left_raise": value}
        snap = clock.run(1 / FPS, lambda _f, kw=kw: scene(angle, **kw))
        worst = max(worst, abs(snap.steering - rest))
    final = drive(clock, 2.0, angle, **({"right": 0.25} if pedal == "right" else {"left": 0.25}))
    assert final.throttle > 0 if pedal == "right" else final.brake > 0
    return max([worst] + [abs(s.steering - rest) for s in clock.snaps[-60:]])


# The bound allows for the onset: the first 0.02 of a raise is below the dead band and
# the approach height, so the palm line can move about 3 degrees before the steering is
# held. After that it stays put (checked over the whole hold window).
ONSET_BOUND = 0.05


@pytest.mark.parametrize("raise_seconds", [0.3, 1.0])
def test_raising_the_right_hand_to_accelerate_does_not_steer_left(raise_seconds):
    assert worst_move_during_raise(raise_seconds, "right") < ONSET_BOUND


@pytest.mark.parametrize("raise_seconds", [0.3, 1.0])
def test_raising_the_left_hand_to_brake_does_not_steer(raise_seconds):
    assert worst_move_during_raise(raise_seconds, "left") < ONSET_BOUND


@pytest.mark.parametrize("angle", [-30.0, 30.0])
def test_pedal_while_turned_does_not_steer(angle):
    assert worst_move_during_raise(1.0, "right", angle=angle) < ONSET_BOUND


def test_intentional_steering_still_follows_the_wheel():
    clock = Clock(pipeline())
    for angle in ramp(0.0, 40.0, 1.0):
        clock.run(1 / FPS, lambda _f, a=angle: scene(a))
    snap = drive(clock, 2.0, 40.0)
    assert snap.steering > 0.3, "turning the wheel right must steer right"


def test_intentional_left_turn_steers_left():
    clock = Clock(pipeline())
    drive(clock, 1.0, 0.0)
    for angle in ramp(0.0, -30.0, 1.0):
        clock.run(1 / FPS, lambda _f, a=angle: scene(a))
    snap = drive(clock, 2.0, -30.0)
    assert snap.steering < -0.3, "turning the wheel left must steer left"


def test_intentional_right_turn_steers_right():
    clock = Clock(pipeline())
    drive(clock, 1.0, 0.0)
    for angle in ramp(0.0, 30.0, 1.0):
        clock.run(1 / FPS, lambda _f, a=angle: scene(a))
    snap = drive(clock, 2.0, 30.0)
    assert snap.steering > 0.3, "turning the wheel right must steer right"


def test_turning_while_the_right_hand_accelerates_does_not_leave_the_brake_on():
    """While accelerating the turn may not steer (one hand is off the wheel), but the
    turn must not look like a raised left hand: the brake must stay off."""
    clock = Clock(pipeline())
    drive(clock, 2.0, 0.0, right=0.25)
    for angle in ramp(0.0, -30.0, 1.5):
        clock.run(1 / FPS, lambda _f, a=angle: scene(a, right_raise=0.25))
    snap = drive(clock, 1.0, -30.0, right=0.25)
    assert snap.brake == 0, "a turn while accelerating must not brake"


def test_intentional_steering_while_no_hand_is_raised_is_not_held():
    clock = Clock(pipeline())
    drive(clock, 1.0, 0.0)
    for angle in ramp(0.0, -40.0, 0.5):
        snap = clock.run(1 / FPS, lambda _f, a=angle: scene(a))
        assert not snap.live["steering_held"]
    assert snap.steering < -0.3


def test_steering_resumes_smoothly_after_the_pedal_is_lowered():
    clock = Clock(pipeline())
    drive(clock, 1.0, 0.0)
    drive(clock, 1.5, 0.0, right=0.25)
    prev = clock.snaps[-1].steering
    biggest_step = 0.0
    for value in ramp(0.25, 0.0, 0.5):
        snap = clock.run(1 / FPS, lambda _f, v=value: scene(0.0, right_raise=v))
        biggest_step = max(biggest_step, abs(snap.steering - prev))
        prev = snap.steering
    settled = drive(clock, 2.0, 0.0)
    assert biggest_step < 0.05, f"steering jumped by {biggest_step:.3f} after the pedal"
    assert abs(settled.steering) < 0.03


@pytest.mark.parametrize("turn_seconds", [0.2, 0.5])
def test_a_quick_turn_with_a_raised_hand_does_not_leave_the_brake_on(turn_seconds):
    """A turn that changes the expected heights faster than the reference follows could
    read as a raised left hand. The brake must not stick on because of it."""
    clock = Clock(pipeline())
    drive(clock, 1.0, 0.0)
    drive(clock, 1.0, 0.0, right=0.05)
    for angle in ramp(0.0, 30.0, turn_seconds):
        clock.run(1 / FPS, lambda _f, a=angle: scene(a, right_raise=0.05))
    snap = drive(clock, 3.0, 30.0, right=0.05)
    assert snap.brake == 0, "a turn must not leave the brake engaged"


def test_resting_hand_above_the_approach_height_cannot_freeze_steering_forever():
    clock = Clock(pipeline())
    drive(clock, 1.0, 0.0)
    # a hand held just above its expected height (the approach height) for a long time
    drive(clock, 5.0, 0.0, right=0.05)
    assert not clock.snaps[-1].live["steering_held"]
    for angle in ramp(0.0, 30.0, 1.0):          # a real turn is gradual, not a jump
        clock.run(1 / FPS, lambda _f, a=angle: scene(a, right_raise=0.05))
    snap = drive(clock, 3.0, 30.0, right=0.05)
    assert not snap.live["steering_held"]
    assert snap.steering > 0.1, "after the timeout the wheel must steer again"


# ------------------------------------------------------- 9. tracking loss
def test_tracking_loss_releases_every_simulated_control():
    clock = Clock(pipeline())
    drive(clock, 1.0, 0.0)
    drive(clock, 1.0, 0.0, right=0.25)
    assert clock.snaps[-1].throttle > 0
    lost = clock.run(1.0, lambda _f: [])
    assert lost.throttle == 0 and lost.brake == 0 and lost.tracking_ok is False
    assert lost.controls == NEUTRAL


def test_tracking_loss_releases_the_brake_in_the_game():
    game = RacingGame(seed=3)
    game.update(1 / 30, ControlFrame(brake=1.0, tracking_ok=True))
    game.update(1 / 30, NEUTRAL)
    assert game.last_control.brake == 0


# -------------------------------------------------------- 10. no handbrake
def test_no_handbrake_gesture_or_control_is_reintroduced():
    assert "handbrake" not in GESTURE_NAMES
    assert "handbrake" not in GESTURE_DEFAULTS
    assert "handbrake" not in ControlFrame.__dataclass_fields__
    assert not hasattr(GestureEngine, "_handbrake")
    from config.settings import KEY_DEFAULTS
    assert "handbrake" not in KEY_DEFAULTS
    assert set(GESTURE_NAMES) == {ACCELERATE, BRAKE, "pause", "resume", "recalibrate"}


def test_a_right_fist_is_neutral_even_when_raised():
    engine = GestureEngine(copy.deepcopy(GESTURE_DEFAULTS), 1.0, neutral_y=0.5)
    left, right = wheel()
    fist = raised_hand((0.70, 0.25), FIST)
    t = 0.0
    frames = []
    for _ in range(40):
        frames.append(engine.update(left, fist, t, ASPECT, reference_y=(0.5, 0.5)))
        t += 1 / 30
    assert all(f.throttle == 0 and f.brake == 0 for f in frames)
