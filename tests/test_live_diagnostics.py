"""Pipeline-level checks of the live recognition path: the raise is measured
against the calibrated wheel heights, saved pedal thresholds reach the live
engine, identity and timers are reported, rejections give a reason, and the
local export records numbers only.

These run the real TrackingPipeline.step with synthetic landmarks. They verify the
software path only. They do not verify a physical webcam session."""
import json

import pytest

from config.settings import Settings
from core.calibration import make_calibration
from core.pedal_calibration import PedalCalibration
from core.synthetic import OPEN_PALM, WHEEL_GRIP, raised_hand, synth_hand
from core.tracking_pipeline import TrackingPipeline
from core.diagnostic_export import DiagnosticRecorder

# The saved calibration from the live machine (per-hand heights, left/neutral/right).
REAL_LEFT_Y = (0.5413948684930802, 0.5275148153305054, 0.27924715280532836)
REAL_RIGHT_Y = (0.22774742022156716, 0.5383590459823608, 0.9545224905014038)


def real_calibration():
    return make_calibration(2.48858852509501, -75.23170258812414, 80.93518174612771,
                            neutral_wrist_y=0.5329369306564331,
                            left_hand_y=REAL_LEFT_Y, right_hand_y=REAL_RIGHT_Y)


def flat_calibration():
    """Hands expected at wrist height 0.5 for every steering angle."""
    return make_calibration(0.0, -60.0, 60.0, neutral_wrist_y=0.5)


def pipeline(calibration=None, pedal=None):
    return TrackingPipeline(None, None, Settings(), calibration, pedal_calibration=pedal)


def frame(pipe, hands, now, frame_id):
    return pipe.step(None, hands, now, frame_id=frame_id)


def hands_with_right_at(y, left_y=0.5):
    return [synth_hand((0.30, left_y), WHEEL_GRIP), raised_hand((0.70, y), OPEN_PALM)]


# ------------------------------------------------------ calculation path
def test_raise_is_measured_against_the_calibrated_height_for_the_current_angle():
    pipe = pipeline(real_calibration())
    snap = frame(pipe, hands_with_right_at(0.40), 0.0, 1)
    right = next(d for d in snap.hand_diag if d.side == "right")
    expected_right = snap.live["expected_right_y"]
    assert right.expected_y == pytest.approx(expected_right)
    assert right.raise_fraction == pytest.approx(expected_right - 0.40, abs=1e-6)
    assert snap.live["raise_right"] == pytest.approx(right.raise_fraction, abs=1e-6)


def test_the_engine_and_the_diagnostics_use_the_same_reference_heights():
    pipe = pipeline(real_calibration())
    snap = frame(pipe, hands_with_right_at(0.40), 0.0, 1)
    assert snap.live["expected_left_y"] == pytest.approx(
        real_calibration().expected_hand_y(snap.live["reference_angle_deg"])[0])
    assert snap.live["expected_right_y"] == pytest.approx(
        real_calibration().expected_hand_y(snap.live["reference_angle_deg"])[1])


def test_reference_angle_is_reported_before_and_after_it_is_updated():
    pipe = pipeline(real_calibration())
    neutral = real_calibration().expected_hand_y(0.0)     # hands at their resting heights
    first = frame(pipe, [synth_hand((0.30, neutral[0]), WHEEL_GRIP),
                         synth_hand((0.70, neutral[1]), WHEEL_GRIP)], 0.0, 1)
    assert first.live["reference_updated"] is True
    assert first.live["reference_angle_deg"] == pytest.approx(first.raw_angle_deg, abs=1e-6)


def test_reference_is_held_while_a_raise_is_a_candidate():
    """Regression for the drift: while a raise is only a candidate (not yet a
    running pedal), the raised hand must not move the wheel reference."""
    pipe = pipeline(real_calibration())
    rest = frame(pipe, [synth_hand((0.30, 0.53), WHEEL_GRIP), synth_hand((0.70, 0.53), WHEEL_GRIP)],
                 0.0, 1)
    raised = frame(pipe, hands_with_right_at(0.43, left_y=0.53), 0.10, 2)       # raise 0.10
    assert raised.live["reference_updated"] is False
    assert raised.live["expected_right_y"] == pytest.approx(rest.live["expected_right_y"])


def test_reference_follows_the_wheel_while_a_pedal_runs():
    """A running pedal must not freeze the reference: otherwise a turn made while
    accelerating reads as a raised hand and the brake sticks on."""
    pipe = pipeline(real_calibration())
    frame(pipe, [synth_hand((0.30, 0.53), WHEEL_GRIP), synth_hand((0.70, 0.53), WHEEL_GRIP)],
          0.0, 1)
    raised = None
    for i in range(2, 12):
        raised = frame(pipe, hands_with_right_at(0.23, left_y=0.53), i * 0.05, i)  # raise 0.30
    assert raised.live["reference_updated"] is True


# -------------------------------------------------- calibration applied
def test_saved_pedal_thresholds_are_the_ones_the_live_engine_uses():
    pipe = pipeline(flat_calibration(),
                    PedalCalibration(accelerate_engage=0.2, brake_engage=0.1))
    snap = frame(pipe, hands_with_right_at(0.38), 0.0, 1)
    assert snap.live["threshold_source"] == "saved"
    assert snap.live["engage"]["accelerate"] == pytest.approx(0.2)
    assert snap.live["engage"]["brake"] == pytest.approx(0.1)


def test_a_raise_below_the_saved_threshold_is_rejected_with_the_numbers():
    pipe = pipeline(flat_calibration(), PedalCalibration(accelerate_engage=0.2))
    snap = frame(pipe, hands_with_right_at(0.38), 0.0, 1)       # raise 0.12 < 0.20
    reason = snap.live["reasons"]["accelerate"]
    assert "right hand 0.12 is below the 0.20 engage height" == reason
    assert snap.throttle == 0.0


def test_defaults_are_reported_when_no_pedal_calibration_is_saved():
    pipe = pipeline(flat_calibration(), None)
    snap = frame(pipe, hands_with_right_at(0.38), 0.0, 1)
    assert snap.live["threshold_source"] == "defaults"
    assert snap.live["engage"]["accelerate"] == pytest.approx(0.06)


def test_applying_settings_does_not_overwrite_the_saved_pedal_thresholds():
    pipe = pipeline(flat_calibration(), PedalCalibration(accelerate_engage=0.2))
    pipe.apply_settings(Settings())
    snap = frame(pipe, hands_with_right_at(0.38), 0.0, 1)
    assert snap.live["engage"]["accelerate"] == pytest.approx(0.2)
    assert snap.live["threshold_source"] == "saved"


def test_deleting_the_pedal_calibration_returns_the_live_engine_to_defaults():
    pipe = pipeline(flat_calibration(), PedalCalibration(accelerate_engage=0.2))
    pipe.set_pedal_calibration(None)
    snap = frame(pipe, hands_with_right_at(0.38), 0.0, 1)
    assert snap.live["threshold_source"] == "defaults"
    assert snap.live["engage"]["accelerate"] == pytest.approx(0.06)


# --------------------------------------------- identity, timers, reasons
def test_identity_source_is_reported_per_hand():
    pipe = pipeline(flat_calibration())
    first = frame(pipe, hands_with_right_at(0.5), 0.0, 1)
    assert {d.side: d.source for d in first.hand_diag} == {"left": "position", "right": "position"}
    second = frame(pipe, hands_with_right_at(0.5), 0.03, 2)
    assert {d.side: d.source for d in second.hand_diag} == {"left": "tracked", "right": "tracked"}


def test_a_lone_hand_with_no_track_is_reported_as_unidentified():
    pipe = pipeline(flat_calibration())
    snap = frame(pipe, [raised_hand((0.35, 0.40), OPEN_PALM)], 0.0, 1)
    assert snap.hand_diag[0].side == "unidentified"
    assert snap.hand_diag[0].source == "unidentified"
    assert snap.live["reasons"]["accelerate"] == "right hand not visible"
    assert snap.throttle == 0.0 and snap.brake == 0.0


def test_activation_timer_counts_up_to_the_delay_then_the_pedal_runs():
    pipe = pipeline(flat_calibration())
    delay = Settings().gestures["accelerate"]["delay"]
    elapsed_seen, snap = [], None
    for i in range(1, 40):
        snap = frame(pipe, hands_with_right_at(0.30), i * 0.02, i)
        elapsed_seen.append(snap.live["hold_elapsed"]["accelerate"])
        if snap.throttle > 0:
            break
    assert snap.throttle > 0, "the pedal must run once the delay has passed"
    assert elapsed_seen == sorted(elapsed_seen)          # the timer only counts up
    assert elapsed_seen[-1] >= delay - 0.02
    assert snap.live["delay"]["accelerate"] == pytest.approx(delay)


def test_braking_reason_is_reported_when_the_right_hand_accelerates():
    pipe = pipeline(flat_calibration())
    snap = None
    for i in range(1, 40):
        snap = frame(pipe, hands_with_right_at(0.30), i * 0.02, i)
    assert snap.live["winner"] == "accelerate"
    assert snap.live["candidate"]["brake"] is False
    assert snap.live["reasons"]["brake"] == "left hand 0.00 is below the 0.06 engage height"


# ----------------------------------------------------------- export
def test_export_records_numbers_and_labels_only_one_line_per_frame(tmp_path):
    pipe = pipeline(flat_calibration())
    recorder = DiagnosticRecorder(folder=tmp_path)
    path = recorder.start()
    for i in range(1, 6):
        snap = frame(pipe, hands_with_right_at(0.30), i * 0.03, i)
        recorder.record(snap, [])
    recorder.record(snap, [])                            # same camera frame: not written again
    assert recorder.stop() == path
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["type"] == "session_start" and lines[-1]["type"] == "session_end"
    frames = [r for r in lines if r["type"] == "frame"]
    assert len(frames) == 5 == lines[-1]["lines"]
    first = frames[0]
    assert first["hands"][1]["side"] == "right"
    assert first["live"]["engage"]["accelerate"] == pytest.approx(0.06)
    assert "reasons" in first["live"] and "throttle" in first
    forbidden = {"preview", "hand_points", "points", "image", "frame"}
    assert not forbidden & set(first) and not forbidden & set(first["hands"][0])


def test_export_writes_nothing_when_not_recording(tmp_path):
    pipe = pipeline(flat_calibration())
    recorder = DiagnosticRecorder(folder=tmp_path)
    snap = frame(pipe, hands_with_right_at(0.30), 0.0, 1)
    assert recorder.record(snap, []) is False
    assert list(tmp_path.iterdir()) == []


def test_export_folder_default_is_inside_the_local_data_folder(tmp_path, monkeypatch):
    from utils.paths import diagnostics_dir
    monkeypatch.setenv("CSS_DATA_DIR", str(tmp_path))
    assert diagnostics_dir() == tmp_path / "diagnostics"
    assert (tmp_path / "diagnostics").is_dir()
