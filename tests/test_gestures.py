"""Gesture recognition: pose classification, activation delays, conflicts,
one-shot events, cooldowns, sensitivity and disabling."""
from __future__ import annotations

import pytest

from core.gesture_engine import (ACCELERATE, BRAKE, PAUSE, RECALIBRATE, RESUME,
                                 GestureEngine, analyze_pose)
from core.synthetic import (FIST, OPEN_PALM, WHEEL_GRIP, raised_hand, synth_hand,
                            wheel_hands, wheel_reference_y)

DELAYS = {"accelerate": {"enabled": True, "delay": 0.25},
          "brake": {"enabled": True, "delay": 0.25},
          "pause": {"enabled": True, "delay": 0.60},
          "resume": {"enabled": True, "delay": 0.50},
          "recalibrate": {"enabled": True, "delay": 2.00}}

RAISED_Y = 0.30   # well above the neutral wrist height of 0.5


def engine(gestures=None, sensitivity=1.0):
    return GestureEngine(gestures or DELAYS, sensitivity=sensitivity, neutral_y=0.5)


def run_for(eng, left_fn, right_fn, start, seconds, step=1 / 30, reference=None):
    """Feed hands for a duration; returns the list of frames."""
    frames, t = [], start
    while t <= start + seconds + 1e-9:
        frames.append(eng.update(left_fn(), right_fn(), t, reference_y=reference))
        t += step
    return frames


# ------------------------------------------------------------- pose analysis
def test_open_palm_is_open_not_fist():
    pose = analyze_pose(synth_hand((0.5, 0.5), OPEN_PALM))
    assert pose.fingers_up == 4 and pose.is_open and not pose.is_fist


def test_fist_is_fist_not_open():
    pose = analyze_pose(synth_hand((0.5, 0.5), FIST))
    assert pose.fingers_up == 0 and pose.is_fist and not pose.is_open


def test_wheel_grip_is_neither_fist_nor_open():
    pose = analyze_pose(synth_hand((0.5, 0.5), WHEEL_GRIP))
    assert pose.fingers_up == 2 and not pose.is_fist and not pose.is_open


def test_thumbs_up_detected_and_not_a_fist():
    pose = analyze_pose(synth_hand((0.5, 0.5), FIST, thumb_up=True, thumb_extended=True))
    assert pose.thumb_up and not pose.is_fist


def test_resting_thumb_is_not_thumbs_up():
    pose = analyze_pose(synth_hand((0.5, 0.5), FIST))
    assert not pose.thumb_up


# ---------------------------------------------------------------- pedals
def test_no_hands_no_gestures():
    frame = engine().update(None, None, 0.0)
    assert frame.throttle == 0 and frame.brake == 0
    assert frame.events == [] and not frame.recognised


@pytest.mark.parametrize("angle", [-60.0, -20.0, 0.0, 20.0, 60.0])
def test_wheel_turns_do_not_trigger_pedals(angle):
    """Turning the wheel lifts one hand; with the wheel reference it must not
    be mistaken for a raised hand."""
    left, right = wheel_hands(angle)
    frames = run_for(engine(), lambda: left, lambda: right, 0.0, 3.0,
                     reference=wheel_reference_y(angle))
    assert all(f.events == [] and not f.pedal_active for f in frames)


def test_turn_without_reference_is_mistaken_for_a_raised_hand():
    """Documents why calibration records per-hand heights: with a flat
    reference a 60 degree turn looks like a pedal press."""
    left, right = wheel_hands(60.0)
    frames = run_for(engine(), lambda: left, lambda: right, 0.0, 1.0)
    assert any(f.pedal_active for f in frames)


def test_accelerate_waits_for_activation_delay():
    eng = engine()
    left = synth_hand((0.4, 0.5), WHEEL_GRIP)
    right = raised_hand((0.8, RAISED_Y), OPEN_PALM)
    early = eng.update(left, right, 0.0)
    assert early.throttle == 0.0
    assert ACCELERATE not in early.active
    assert ACCELERATE in early.recognised
    late = eng.update(left, right, 0.26)
    assert late.throttle > 0.0
    assert ACCELERATE in late.active


def test_throttle_scales_with_hand_height():
    eng = engine()
    left = synth_hand((0.4, 0.5), WHEEL_GRIP)
    low = raised_hand((0.8, 0.40), OPEN_PALM)
    high = raised_hand((0.8, 0.25), OPEN_PALM)
    frames_low = run_for(eng, lambda: left, lambda: low, 0.0, 0.5)
    eng2 = engine()
    frames_high = run_for(eng2, lambda: left, lambda: high, 0.0, 0.5)
    assert 0 < frames_low[-1].throttle < frames_high[-1].throttle <= 1.0


def test_lowering_hand_releases_pedal_immediately():
    eng = engine()
    left = synth_hand((0.4, 0.5), WHEEL_GRIP)
    raised = raised_hand((0.8, RAISED_Y), OPEN_PALM)
    run_for(eng, lambda: left, lambda: raised, 0.0, 0.5)
    released = eng.update(left, synth_hand((0.8, 0.5), WHEEL_GRIP), 0.55)
    assert released.throttle == 0.0 and ACCELERATE not in released.active


def test_left_raised_hand_brakes():
    eng = engine()
    left = raised_hand((0.2, RAISED_Y), OPEN_PALM)
    right = synth_hand((0.6, 0.5), WHEEL_GRIP)
    frames = run_for(eng, lambda: left, lambda: right, 0.0, 0.6)
    assert frames[-1].brake > 0 and frames[-1].throttle == 0


def test_pedal_gestures_are_suppressed_while_pausing():
    eng = engine()
    left = raised_hand((0.25, RAISED_Y), OPEN_PALM)
    right = raised_hand((0.75, RAISED_Y), OPEN_PALM)
    frames = run_for(eng, lambda: left, lambda: right, 0.0, 0.8)
    assert all(f.throttle == 0 and f.brake == 0 for f in frames)


# ------------------------------------------------------- one-shot events
def test_pause_fires_once_after_delay_and_not_while_held():
    eng = engine()
    left = raised_hand((0.25, RAISED_Y), OPEN_PALM)
    right = raised_hand((0.75, RAISED_Y), OPEN_PALM)
    frames = run_for(eng, lambda: left, lambda: right, 0.0, 3.0)
    fired = [i for i, f in enumerate(frames) if PAUSE in f.events]
    assert len(fired) == 1
    assert frames[fired[0]].progress[PAUSE] >= 1.0


def test_pause_can_fire_again_after_release_and_cooldown():
    eng = engine()
    raised_l = raised_hand((0.25, RAISED_Y), OPEN_PALM)
    raised_r = raised_hand((0.75, RAISED_Y), OPEN_PALM)
    rest_l, rest_r = wheel_hands(0.0)
    run_for(eng, lambda: raised_l, lambda: raised_r, 0.0, 1.0)
    run_for(eng, lambda: rest_l, lambda: rest_r, 1.1, 0.5)   # release
    again = run_for(eng, lambda: raised_l, lambda: raised_r, 2.0, 1.0)
    assert any(PAUSE in f.events for f in again)


def test_resume_on_thumbs_up():
    eng = engine()
    left = synth_hand((0.4, 0.5), WHEEL_GRIP)
    thumbs = raised_hand((0.7, 0.45), FIST, thumb_up=True)
    frames = run_for(eng, lambda: left, lambda: thumbs, 0.0, 1.0)
    assert sum(RESUME in f.events for f in frames) == 1


def test_recalibrate_needs_both_fists_held_for_two_seconds():
    eng = engine()
    left = synth_hand((0.4, 0.5), FIST)
    right = synth_hand((0.6, 0.5), FIST)
    frames = run_for(eng, lambda: left, lambda: right, 0.0, 1.8)
    assert all(RECALIBRATE not in f.events for f in frames)
    frames = run_for(eng, lambda: left, lambda: right, 1.9, 0.5)
    assert sum(RECALIBRATE in f.events for f in frames) == 1


def test_two_fists_recalibrate_and_never_drive_a_pedal():
    eng = engine()
    left = synth_hand((0.4, 0.5), FIST)
    right = synth_hand((0.6, 0.5), FIST)
    frames = run_for(eng, lambda: left, lambda: right, 0.0, 0.8)
    assert all(f.throttle == 0 and f.brake == 0 for f in frames)


# ----------------------------------------------------- settings & sensitivity
def test_disabled_gesture_never_activates():
    gestures = {**DELAYS, "accelerate": {"enabled": False, "delay": 0.0}}
    eng = engine(gestures)
    left = synth_hand((0.4, 0.5), WHEEL_GRIP)
    right = raised_hand((0.8, RAISED_Y), OPEN_PALM)
    frames = run_for(eng, lambda: left, lambda: right, 0.0, 1.0)
    assert all(f.throttle == 0 and ACCELERATE not in f.recognised for f in frames)


def test_disabled_pause_emits_no_event():
    gestures = {**DELAYS, "pause": {"enabled": False, "delay": 0.6}}
    eng = engine(gestures)
    left = raised_hand((0.25, RAISED_Y), OPEN_PALM)
    right = raised_hand((0.75, RAISED_Y), OPEN_PALM)
    frames = run_for(eng, lambda: left, lambda: right, 0.0, 2.0)
    assert all(PAUSE not in f.events for f in frames)


def test_zero_delay_activates_on_first_frame():
    gestures = {**DELAYS, "accelerate": {"enabled": True, "delay": 0.0}}
    eng = engine(gestures)
    left = synth_hand((0.4, 0.5), WHEEL_GRIP)
    right = raised_hand((0.8, RAISED_Y), OPEN_PALM)
    assert eng.update(left, right, 0.0).throttle > 0


@pytest.mark.parametrize("sensitivity, expect_pedal", [(1.0, False), (2.0, True)])
def test_gesture_sensitivity_changes_engage_height(sensitivity, expect_pedal):
    eng = engine(sensitivity=sensitivity)
    left = synth_hand((0.4, 0.5), WHEEL_GRIP)
    shallow = raised_hand((0.8, 0.46), OPEN_PALM)     # raised 0.04 of the frame
    frames = run_for(eng, lambda: left, lambda: shallow, 0.0, 0.6)
    assert (frames[-1].throttle > 0) == expect_pedal
