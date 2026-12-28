"""Pedal safety: acceleration and braking cannot run together, a pedal cannot be
driven by the wrong hand, ambiguous input is neutral, and rapid movement does
not flicker the pedals. Also covers the chain from hand identity through the
engine and the pipeline snapshot (diagnostics and tracking loss)."""
import copy

import numpy as np
import pytest

from config.settings import GESTURE_DEFAULTS, Settings
from core.calibration import make_calibration
from core.gesture_engine import ACCELERATE, BRAKE, GestureEngine
from core.hand_identity import HandIdentityTracker
from core.synthetic import FIST, OPEN_PALM, WHEEL_GRIP, raised_hand, synth_hand, wheel_hands, wheel_reference_y
from core.tracking_pipeline import TrackingPipeline

ASPECT = 4 / 3
REF = wheel_reference_y(0.0)            # wrists at the neutral wheel height (0.5)
RAISED = 0.25                           # a deliberate raise, well above threshold


def engine():
    return GestureEngine(copy.deepcopy(GESTURE_DEFAULTS), 1.0, neutral_y=0.5)


def step(eng, left, right, t):
    return eng.update(left, right, t, ASPECT, reference_y=REF)


def run(eng, left_fn, right_fn, seconds, start=0.0, fps=30.0):
    frames, t = [], start
    for i in range(int(seconds * fps)):
        t = start + i / fps
        frames.append(step(eng, left_fn(), right_fn(), t))
    return frames, t


def wheel_left(y=0.5):
    return synth_hand((0.30, y), WHEEL_GRIP)


def wheel_right(y=0.5):
    return synth_hand((0.70, y), WHEEL_GRIP)


# ------------------------------------------------- accelerate and brake
def test_right_hand_acceleration_never_brakes_even_with_the_left_wrist_swaying():
    """Regression: a small sympathetic rise of the left wrist used to brake
    alongside the throttle."""
    for left_y in (0.46, 0.43, 0.40):
        eng = engine()
        frames, _ = run(eng, lambda: wheel_left(left_y),
                        lambda: raised_hand((0.70, 0.5 - RAISED), OPEN_PALM), 1.0)
        assert frames[-1].throttle > 0
        assert frames[-1].brake == 0.0
        assert BRAKE not in frames[-1].active


def test_left_hand_braking_never_accelerates():
    eng = engine()
    frames, _ = run(eng, lambda: raised_hand((0.30, 0.5 - RAISED), OPEN_PALM),
                    wheel_right, 1.0)
    assert frames[-1].brake > 0 and frames[-1].throttle == 0.0
    assert ACCELERATE not in frames[-1].active


def test_lone_right_hand_in_left_half_cannot_brake_when_identity_is_unknown():
    """The reported bug path, end to end: a lone right hand in the left half of
    the picture gets no side from position, so nothing runs."""
    tracker = HandIdentityTracker()
    lone = raised_hand((0.35, 0.5 - RAISED), OPEN_PALM)
    a = tracker.assign([lone], 0.0, ASPECT)
    eng = engine()
    frames = [step(eng, a.left, a.right, i / 30) for i in range(60)]
    assert all(f.brake == 0 and f.throttle == 0 for f in frames)


def test_right_hand_that_keeps_its_identity_into_the_left_half_still_accelerates():
    """A right hand that is tracked continuously keeps its identity while it is
    raised and moved across into the left half of the picture."""
    tracker = HandIdentityTracker()
    tracker.assign([wheel_left(), wheel_right()], 0.0, ASPECT)
    tracker.assign([wheel_right()], 0.05, ASPECT)           # left hand has left the picture
    eng = engine()
    t = 0.1
    frames = []
    # raise gradually (as a real hand does), then slide left in small steps
    path = [(0.70, 0.5 - k * 0.05) for k in range(1, 6)]
    path += [(0.70 - k * 0.04, 0.25) for k in range(1, 9)]
    for x, y in path:
        a = tracker.assign([synth_hand((x, y), OPEN_PALM)], t, ASPECT)
        assert a.right is not None and a.left is None, f"identity lost at x={x:.2f}"
        frames.append(step(eng, a.left, a.right, t))
        t += 1 / 30
    for _ in range(20):                                       # hold for the activation delay
        a = tracker.assign([synth_hand((0.38, 0.25), OPEN_PALM)], t, ASPECT)
        frames.append(step(eng, a.left, a.right, t))
        t += 1 / 30
    assert frames[-1].throttle > 0 and frames[-1].brake == 0


def test_both_pedals_raised_by_similar_amounts_is_ambiguous_and_neutral():
    """Both hands raised with a loose grip (not both open palms, which is pause)."""
    eng = engine()
    frames, _ = run(eng, lambda: raised_hand((0.30, 0.5 - RAISED), WHEEL_GRIP),
                    lambda: raised_hand((0.70, 0.5 - RAISED), WHEEL_GRIP), 1.0)
    assert all(f.throttle == 0 and f.brake == 0 for f in frames)
    assert frames[-1].ambiguous
    assert "ambiguous" in frames[-1].reasons[ACCELERATE]


def test_clearly_stronger_pedal_wins_over_a_weaker_one():
    eng = engine()
    frames, _ = run(eng, lambda: raised_hand((0.30, 0.5 - 0.10), OPEN_PALM),
                    lambda: raised_hand((0.70, 0.5 - RAISED), OPEN_PALM), 1.0)
    assert frames[-1].throttle > 0 and frames[-1].brake == 0


def test_a_running_pedal_keeps_control_when_the_other_hand_moves_up():
    eng = engine()
    run(eng, wheel_left, lambda: raised_hand((0.70, 0.5 - RAISED), OPEN_PALM), 1.0)
    frames, _ = run(eng, lambda: raised_hand((0.30, 0.5 - 0.09), OPEN_PALM),
                    lambda: raised_hand((0.70, 0.5 - RAISED), OPEN_PALM), 0.5, start=1.1)
    assert frames[-1].throttle > 0 and frames[-1].brake == 0


# ------------------------------------------------ fist is not a pedal
def test_right_fist_raised_is_neutral_never_accelerates_or_brakes():
    eng = engine()
    frames, _ = run(eng, wheel_left, lambda: raised_hand((0.70, 0.5 - RAISED), FIST), 1.0)
    assert all(f.throttle == 0 and f.brake == 0 for f in frames)
    assert ACCELERATE not in frames[-1].active and BRAKE not in frames[-1].active


def test_hand_hovering_near_the_threshold_does_not_flicker_once_active():
    """Between the engage height and the hysteresis floor, an active pedal stays on."""
    eng = engine()
    run(eng, wheel_left, lambda: raised_hand((0.70, 0.5 - RAISED), OPEN_PALM), 0.5)
    # the hand wobbles between 0.04 and 0.09 (engage 0.06, floor 0.03)
    wobble = [0.09, 0.04, 0.09, 0.04, 0.09, 0.04, 0.09, 0.04]
    states = []
    t = 0.6
    for y_raise in wobble * 6:
        frame = step(eng, wheel_left(), raised_hand((0.70, 0.5 - y_raise), OPEN_PALM), t)
        states.append(ACCELERATE in frame.active)
        t += 1 / 30
    assert all(states)                       # never released by the wobble


def test_pedal_releases_below_the_hysteresis_floor():
    eng = engine()
    run(eng, wheel_left, lambda: raised_hand((0.70, 0.5 - RAISED), OPEN_PALM), 0.5)
    frame = step(eng, wheel_left(), raised_hand((0.70, 0.5 - 0.01), OPEN_PALM), 1.0)
    assert ACCELERATE not in frame.active and frame.throttle == 0.0


def test_pedal_does_not_engage_on_a_brief_touch_of_the_threshold():
    eng = engine()
    frames, _ = run(eng, wheel_left, lambda: raised_hand((0.70, 0.5 - 0.07), OPEN_PALM), 0.1)
    frames += run(eng, wheel_left, wheel_right, 0.3, start=0.11)[0]
    assert all(ACCELERATE not in f.active for f in frames)


def test_rapid_switching_between_the_hands_stays_neutral():
    """Left and right alternate every frame at equal height: no pedal runs."""
    eng = engine()
    frames = []
    for i in range(60):
        if i % 2:
            frames.append(step(eng, raised_hand((0.30, 0.5 - RAISED), OPEN_PALM), wheel_right(), i / 30))
        else:
            frames.append(step(eng, wheel_left(), raised_hand((0.70, 0.5 - RAISED), OPEN_PALM), i / 30))
    assert all(f.throttle == 0 and f.brake == 0 for f in frames[-30:])


# -------------------------------------------------- reasons
def test_every_pedal_that_is_not_running_says_why():
    eng = engine()
    frames, _ = run(eng, wheel_left, wheel_right, 0.5)
    assert frames[-1].reasons[ACCELERATE]
    assert frames[-1].reasons[BRAKE]


def test_reason_is_empty_while_the_pedal_runs():
    eng = engine()
    frames, _ = run(eng, wheel_left, lambda: raised_hand((0.70, 0.5 - RAISED), OPEN_PALM), 1.0)
    assert frames[-1].reasons[ACCELERATE] == ""


def test_calibrated_engage_height_changes_when_a_pedal_starts():
    eng = engine()
    eng.set_pedal_engage({ACCELERATE: 0.20})            # 20% of the frame needed
    shallow = raised_hand((0.70, 0.5 - 0.10), OPEN_PALM)
    frames, _ = run(eng, wheel_left, lambda: shallow, 1.0)
    assert frames[-1].throttle == 0
    assert frames[-1].raise_fraction["right"] == pytest.approx(0.10, abs=0.01)
    assert frames[-1].reasons[ACCELERATE].startswith("right hand")


# ---------------------------------------- pipeline: loss and diagnostics
class _Capture:
    status = "connected"
    message = ""

    def start(self): pass
    def stop(self): pass
    def latest(self): return None, 0


class _Detector:
    def detect(self, frame, ts): return []
    def close(self): pass


def _pipeline(calibration=None):
    return TrackingPipeline(_Capture(), _Detector(), Settings(), calibration=calibration)


FRAME = np.zeros((300, 400, 3), dtype=np.uint8)     # aspect 4/3


def _drive(pipe, hands_fn, seconds, start=0.0, fps=30.0):
    snap, t = None, start
    for i in range(int(seconds * fps)):
        t = start + i / fps
        snap = pipe.step(FRAME, hands_fn(t), t)
    return snap, t


def test_tracking_loss_releases_every_pedal():
    cal = make_calibration(0.0, -40.0, 40.0)
    pipe = _pipeline(calibration=cal)
    snap, t = _drive(pipe, lambda _: list(wheel_hands(0.0)), 0.3)
    snap, t = _drive(pipe, lambda _: [wheel_left(), raised_hand((0.70, 0.25), OPEN_PALM)],
                     0.6, start=t + 1 / 30)
    assert snap.throttle > 0
    snap, _ = _drive(pipe, lambda _: [], 1.0, start=t + 1 / 30)
    assert snap.throttle == 0 and snap.brake == 0
    assert snap.tracking_ok is False


def test_tracking_loss_releases_the_brake():
    cal = make_calibration(0.0, -40.0, 40.0)
    pipe = _pipeline(calibration=cal)
    snap, t = _drive(pipe, lambda _: list(wheel_hands(0.0)), 0.3)
    snap, t = _drive(pipe, lambda _: [raised_hand((0.30, 0.25), OPEN_PALM), wheel_right()],
                     0.6, start=t + 1 / 30)
    assert snap.brake > 0
    snap, _ = _drive(pipe, lambda _: [], 1.0, start=t + 1 / 30)
    assert snap.brake == 0 and snap.throttle == 0
    assert snap.tracking_ok is False


def test_snapshot_reports_the_side_and_source_of_each_hand():
    cal = make_calibration(0.0, -40.0, 40.0)
    pipe = _pipeline(calibration=cal)
    first = pipe.step(FRAME, list(wheel_hands(0.0)), 0.0)
    assert {d.side: d.source for d in first.hand_diag} == {"left": "position", "right": "position"}
    later, _ = _drive(pipe, lambda _: list(wheel_hands(0.0)), 0.3, start=1 / 30)
    assert {d.side: d.source for d in later.hand_diag} == {"left": "tracked", "right": "tracked"}


def test_snapshot_marks_a_lone_untracked_hand_as_unidentified_with_a_reason():
    cal = make_calibration(0.0, -40.0, 40.0)
    pipe = _pipeline(calibration=cal)
    snap, _ = _drive(pipe, lambda _: [raised_hand((0.35, 0.25), OPEN_PALM)], 0.3)
    (diag,) = snap.hand_diag
    assert diag.side == "unidentified"
    assert "identity not established" in diag.reason
    assert snap.throttle == 0 and snap.brake == 0


def test_snapshot_diagnostics_keep_detector_confidence_separate_from_gesture():
    cal = make_calibration(0.0, -40.0, 40.0)
    pipe = _pipeline(calibration=cal)
    snap, _ = _drive(pipe, lambda _: list(wheel_hands(0.0)), 0.3)
    for diag in snap.hand_diag:
        assert 0.0 <= diag.detector_score <= 1.0
        assert not hasattr(diag, "gesture_confidence")
