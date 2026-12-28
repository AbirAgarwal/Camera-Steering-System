"""Per-pedal calibration: the guided workflow, rejection of wrong or ambiguous
recordings, confirm/retry, saving and loading locally."""
import json

import pytest

from core.hand_identity import SOURCE_POSITION, SOURCE_TRACKED, SOURCE_UNIDENTIFIED
from core.pedal_calibration import (ACCELERATE, BRAKE, HOLD_S, MIN_RAISE, PREPARE_S,
                                    PERFORM_TIMEOUT_S, Observation, PedalCalibration,
                                    PedalCalibrationStore, PedalWizard, engage_from_peak)

RELAXED = {"left": 0.0, "right": 0.0}


def obs(t, left, right, src="tracked"):
    return Observation(now=t, raise_by_side={"left": left, "right": right},
                       source_by_side={"left": src, "right": src})


def run_phase(wiz, t, seconds, left, right, src="tracked", fps=30.0):
    n = int(seconds * fps)
    for i in range(n):
        wiz.update(obs(t + i / fps, left, right, src))
    return t + n / fps


def through_prepare(wiz, t=0.0):
    return run_phase(wiz, t, PREPARE_S + 0.1, 0.0, 0.0)


def perform_and_hold(wiz, t, own_side_raise, other=0.0, src="tracked", pedal="accelerate"):
    """Raise the intended hand and hold it for HOLD_S."""
    left, right = (own_side_raise, other) if pedal == BRAKE else (other, own_side_raise)
    return run_phase(wiz, t, HOLD_S + 0.2, left, right, src)


# --------------------------------------------------------- happy path
def test_full_guided_recording_produces_saved_values_after_confirm():
    wiz = PedalWizard()
    t = through_prepare(wiz)
    assert wiz.phase == "perform" and wiz.pedal == ACCELERATE
    t = perform_and_hold(wiz, t, 0.25, pedal=ACCELERATE)
    assert wiz.phase == "review"
    assert wiz.review["side"] == "right"
    assert wiz.review["peak"] == pytest.approx(0.25, abs=0.01)
    wiz.confirm()
    assert wiz.pedal == BRAKE and wiz.phase == "prepare"
    t = through_prepare(wiz, t)
    t = perform_and_hold(wiz, t, 0.20, pedal=BRAKE)
    wiz.confirm()
    assert wiz.done
    result = wiz.result()
    assert result.accelerate_engage == pytest.approx(engage_from_peak(0.25), abs=0.01)
    assert result.brake_engage == pytest.approx(engage_from_peak(0.20), abs=0.01)


def test_saved_engage_is_a_share_of_the_recorded_raise_and_clamped():
    assert engage_from_peak(0.25) == pytest.approx(0.125)
    assert engage_from_peak(0.01) == pytest.approx(0.03)     # never below the minimum
    assert engage_from_peak(0.90) == pytest.approx(0.15)     # never above the maximum


# -------------------------------------------------- wrong hand / ambiguity
def test_raising_the_wrong_hand_gives_a_hint_and_does_not_advance():
    wiz = PedalWizard()
    t = through_prepare(wiz)
    run_phase(wiz, t, 1.0, left=0.25, right=0.0)            # left raised for accelerate
    assert wiz.phase == "perform"
    assert "RIGHT" in wiz.hint and "left hand" in wiz.hint.lower()


def test_both_hands_raised_is_rejected_in_the_hold_and_nothing_is_learned():
    wiz = PedalWizard()
    t = through_prepare(wiz)
    t = run_phase(wiz, t, HOLD_S + 0.3, left=0.22, right=0.22)   # both pedals at once
    assert wiz.phase == "failed"
    assert "too" in wiz.message.lower() or "raised" in wiz.message.lower()
    assert wiz.result() is None and not wiz.done


def test_unidentified_hand_during_the_hold_is_rejected():
    wiz = PedalWizard()
    t = through_prepare(wiz)
    t = run_phase(wiz, t, HOLD_S + 0.3, left=0.0, right=0.25, src=SOURCE_UNIDENTIFIED)
    assert wiz.phase == "perform"                 # never starts a recording without identity
    assert wiz.result() is None
    assert "identified" in wiz.hint


def test_a_raise_below_the_minimum_never_starts_and_times_out():
    """A raise under MIN_RAISE never starts the hold, so it is not recorded and
    the step fails after the timeout instead."""
    wiz = PedalWizard()
    t = through_prepare(wiz)
    t = run_phase(wiz, t, PERFORM_TIMEOUT_S + 0.5, left=0.0, right=MIN_RAISE / 2)
    assert wiz.phase == "failed"
    assert "Not detected" in wiz.message
    assert wiz.result() is None


def test_perform_timeout_fails_and_retry_starts_over():
    wiz = PedalWizard()
    t = through_prepare(wiz)
    t = run_phase(wiz, t, PERFORM_TIMEOUT_S + 0.5, 0.0, 0.0)
    assert wiz.phase == "failed"
    wiz.retry()
    assert wiz.phase == "prepare" and wiz.pedal == ACCELERATE
    assert wiz.attempts[ACCELERATE] == 1


def test_dropping_the_hand_during_the_hold_returns_to_perform():
    wiz = PedalWizard()
    t = through_prepare(wiz)
    t = run_phase(wiz, t, 0.4, 0.0, 0.25)
    t = run_phase(wiz, t, 0.2, 0.0, 0.0)
    assert wiz.phase == "perform"
    assert "dropped" in wiz.message


# ----------------------------------------------------- confirm / retry
def test_retry_from_review_saves_nothing():
    wiz = PedalWizard()
    t = through_prepare(wiz)
    perform_and_hold(wiz, t, 0.25, pedal=ACCELERATE)
    assert wiz.phase == "review"
    wiz.retry()
    assert wiz.phase == "prepare" and wiz.pedal == ACCELERATE
    assert wiz.result() is None
    assert wiz.attempts[ACCELERATE] == 1


def test_confirm_is_ignored_unless_a_recording_is_under_review():
    wiz = PedalWizard()
    wiz.confirm()
    assert wiz.pedal == ACCELERATE and not wiz.done


def test_observations_are_ignored_while_reviewing():
    wiz = PedalWizard()
    t = through_prepare(wiz)
    perform_and_hold(wiz, t, 0.25, pedal=ACCELERATE)
    before = dict(wiz.review)
    run_phase(wiz, 100.0, 2.0, 0.0, 0.0)
    assert wiz.phase == "review" and wiz.review == before


# ------------------------------------------------------ persistence
def test_calibration_round_trips_through_the_local_file(tmp_path):
    store = PedalCalibrationStore(tmp_path / "pedal_calibration.json")
    original = PedalCalibration(accelerate_engage=0.12, brake_engage=0.10,
                                accelerate_peak=0.24, brake_peak=0.20, created_at="2026-12-28")
    store.save(original)
    loaded = store.load()
    assert loaded.accelerate_engage == pytest.approx(0.12)
    assert loaded.brake_engage == pytest.approx(0.10)
    assert loaded.engage_map() == {ACCELERATE: 0.12, BRAKE: 0.10}


def test_missing_or_broken_file_loads_as_none(tmp_path):
    path = tmp_path / "pedal_calibration.json"
    store = PedalCalibrationStore(path)
    assert store.load() is None
    path.write_text("{not json", encoding="utf-8")
    assert store.load() is None
    path.write_text(json.dumps({"accelerate": {"engage": 7.0}}), encoding="utf-8")
    assert store.load() is None           # out-of-range value is dropped, nothing usable


def test_out_of_range_values_are_dropped_but_valid_ones_kept(tmp_path):
    path = tmp_path / "pedal_calibration.json"
    path.write_text(json.dumps({"accelerate": {"engage": 0.12},
                                "brake": {"engage": -1}}), encoding="utf-8")
    loaded = PedalCalibrationStore(path).load()
    assert loaded.accelerate_engage == pytest.approx(0.12)
    assert loaded.brake_engage is None


def test_delete_removes_the_saved_calibration(tmp_path):
    store = PedalCalibrationStore(tmp_path / "pedal_calibration.json")
    store.save(PedalCalibration(accelerate_engage=0.1))
    store.delete()
    assert store.load() is None
    store.delete()                         # deleting twice is harmless


def test_saved_file_is_local_json_only(tmp_path):
    path = tmp_path / "pedal_calibration.json"
    PedalCalibrationStore(path).save(PedalCalibration(accelerate_engage=0.1, brake_engage=0.1))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) == {"version", "created_at", "accelerate", "brake"}
    assert set(data["accelerate"]) == {"engage", "peak"}


# ------------------------------------------------ engine and pipeline use it
def test_saved_calibration_changes_how_high_the_pedal_must_be_raised():
    from core.gesture_engine import GestureEngine
    from core.synthetic import OPEN_PALM, raised_hand, synth_hand, WHEEL_GRIP
    import copy
    from config.settings import GESTURE_DEFAULTS
    eng = GestureEngine(copy.deepcopy(GESTURE_DEFAULTS), 1.0, neutral_y=0.5,
                        pedal_engage=PedalCalibration(accelerate_engage=0.2).engage_map())
    left = synth_hand((0.30, 0.5), WHEEL_GRIP)
    frames = [eng.update(left, raised_hand((0.70, 0.40), OPEN_PALM), i / 30, 4 / 3,
                         reference_y=(0.5, 0.5)) for i in range(30)]
    assert all(f.throttle == 0 for f in frames)       # 0.10 raise is below the 0.20 saved height
