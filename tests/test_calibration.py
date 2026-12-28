"""Calibration: validation rules, the guided wizard and persistence."""
from __future__ import annotations

import json
import random

import pytest

from core.calibration import (CalibrationData, CalibrationStore, CalibrationWizard,
                              make_calibration)


def feed(wiz: CalibrationWizard, angle_fn, seconds: float, start: float,
         visible: bool = True, fps: float = 30.0) -> float:
    t = start
    steps = int(seconds * fps)
    for i in range(steps):
        now = start + i / fps
        if visible:
            wiz.update(angle_fn(i), (0.5, 0.5), now)
        else:
            wiz.update(None, None, now)
        t = now
    return t + 1 / fps


def run_full_calibration(wiz, left=-40.0, right=40.0, neutral=0.0):
    t = feed(wiz, lambda i: neutral, 1.2, 0.0)            # hands detected -> neutral
    t = feed(wiz, lambda i: neutral, 2.2, t)               # neutral recording
    t = feed(wiz, lambda i: left, 3.2, t)                  # turn left
    t = feed(wiz, lambda i: right, 3.2, t)                 # turn right
    return t


# ----------------------------------------------------------- data model
def test_normalise_maps_calibrated_range():
    cal = make_calibration(0.0, -40.0, 40.0)
    assert cal.normalise(40.0) == 1.0
    assert cal.normalise(-20.0) == pytest.approx(-0.5)
    assert cal.is_valid()


def test_problems_flag_small_turn():
    cal = make_calibration(0.0, -4.0, 40.0)
    assert any("Left turn is too small" in p for p in cal.problems())


def test_problems_flag_wrong_order():
    cal = make_calibration(0.0, 30.0, -30.0)
    assert not cal.is_valid()


def test_problems_flag_wrist_outside_frame():
    cal = make_calibration(0.0, -40.0, 40.0, neutral_wrist_y=1.5)
    assert any("outside the camera frame" in p for p in cal.problems())


# ----------------------------------------------------------- wizard
def test_full_wizard_success_produces_calibration():
    wiz = CalibrationWizard(neutral_duration=2.0, turn_duration=3.0)
    run_full_calibration(wiz, left=-40.0, right=40.0, neutral=0.0)
    assert wiz.done
    cal = wiz.result
    assert cal is not None
    assert cal.neutral_angle_deg == pytest.approx(0.0, abs=0.5)
    assert cal.left_angle_deg == pytest.approx(-40.0, abs=0.5)
    assert cal.right_angle_deg == pytest.approx(40.0, abs=0.5)


def test_wizard_progress_is_monotonic_during_neutral():
    wiz = CalibrationWizard(neutral_duration=2.0, turn_duration=3.0)
    feed(wiz, lambda i: 0.0, 1.2, 0.0)
    before = wiz.progress
    feed(wiz, lambda i: 0.0, 1.0, 1.2)
    assert wiz.progress >= before
    assert wiz.step == "neutral"


def test_unsteady_neutral_is_rejected_and_repeated():
    rng = random.Random(3)
    wiz = CalibrationWizard(neutral_duration=2.0, turn_duration=3.0)
    t = feed(wiz, lambda i: 0.0, 1.2, 0.0)
    t = feed(wiz, lambda i: rng.uniform(-25, 25), 2.5, t)
    assert wiz.step == "neutral"
    assert "too much" in wiz.message


def test_losing_hands_restarts_the_recording_step():
    wiz = CalibrationWizard(neutral_duration=2.0, turn_duration=3.0)
    t = feed(wiz, lambda i: 0.0, 1.2, 0.0)
    t = feed(wiz, lambda i: 0.0, 2.1, t)               # neutral complete -> left
    assert wiz.step == "left"
    t = feed(wiz, lambda i: -40.0, 1.0, t)
    t = feed(wiz, None, 0.5, t, visible=False)         # hands lost mid-turn
    assert wiz.step == "left" and wiz.progress == 0.0
    t = feed(wiz, lambda i: -40.0, 3.2, t)
    assert wiz.step == "right"


def test_tiny_turns_fail_validation():
    wiz = CalibrationWizard(neutral_duration=2.0, turn_duration=3.0)
    feed_steps = [
        (lambda i: 0.0, 1.2), (lambda i: 0.0, 2.2),
        (lambda i: -3.0, 3.2), (lambda i: 3.0, 3.2),
    ]
    t = 0.0
    for fn, secs in feed_steps:
        t = feed(wiz, fn, secs, t)
    assert wiz.failed
    assert wiz.result is None
    assert "too small" in wiz.message


def test_wizard_restart_clears_state():
    wiz = CalibrationWizard(neutral_duration=2.0, turn_duration=3.0)
    run_full_calibration(wiz)
    assert wiz.done
    wiz.restart()
    assert wiz.step == "hands" and wiz.result is None


# ----------------------------------------------------------- persistence
def test_store_round_trip(tmp_path):
    store = CalibrationStore(tmp_path / "calibration.json")
    cal = make_calibration(1.5, -38.0, 41.0, 0.48)
    store.save(cal)
    loaded = store.load()
    assert loaded is not None
    assert loaded.to_dict() == cal.to_dict()


def test_store_missing_file_returns_none(tmp_path):
    assert CalibrationStore(tmp_path / "missing.json").load() is None


def test_store_corrupt_file_returns_none(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text("{not json", encoding="utf-8")
    assert CalibrationStore(path).load() is None


def test_store_rejects_invalid_saved_calibration(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"neutral_angle_deg": 0, "left_angle_deg": 5,
                                "right_angle_deg": 40}), encoding="utf-8")
    assert CalibrationStore(path).load() is None


def test_store_delete(tmp_path):
    store = CalibrationStore(tmp_path / "calibration.json")
    store.save(make_calibration(0, -40, 40))
    store.delete()
    assert store.load() is None
