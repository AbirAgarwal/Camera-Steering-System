"""Steering maths: angles, normalisation, dead zones, smoothing and sensitivity."""
from __future__ import annotations

import math
import random

import pytest

from core.calibration import CalibrationData
from core.steering import (SteeringProcessor, apply_dead_zone, smoothing_alpha,
                           wheel_angle_deg)
from core.synthetic import wheel_hands

CAL = CalibrationData(neutral_angle_deg=0.0, left_angle_deg=-40.0, right_angle_deg=40.0,
                      neutral_wrist_y=0.5)


# ----------------------------------------------------------------- wheel angle
def test_level_hands_give_zero_angle():
    assert wheel_angle_deg((0.3, 0.5), (0.7, 0.5)) == pytest.approx(0.0)


def test_right_hand_lower_is_positive_angle():
    assert wheel_angle_deg((0.3, 0.5), (0.7, 0.6)) > 0


def test_right_hand_higher_is_negative_angle():
    assert wheel_angle_deg((0.3, 0.5), (0.7, 0.4)) < 0


@pytest.mark.parametrize("angle", [-70, -30, 0, 15, 60])
def test_synthetic_wheel_hands_recover_requested_angle(angle):
    left, right = wheel_hands(angle, aspect=1.6)
    measured = wheel_angle_deg(left.palm_xy, right.palm_xy, aspect=1.6)
    assert measured == pytest.approx(angle, abs=0.01)


def test_aspect_ratio_changes_angle_for_same_normalised_points():
    # the same normalised offsets are a steeper line in a wide frame
    wide = wheel_angle_deg((0.4, 0.5), (0.6, 0.6), aspect=2.0)
    square = wheel_angle_deg((0.4, 0.5), (0.6, 0.6), aspect=1.0)
    assert abs(wide) < abs(square)


# ------------------------------------------------------------------ normalise
def test_normalise_endpoints_and_centre():
    assert CAL.normalise(0.0) == pytest.approx(0.0)
    assert CAL.normalise(40.0) == pytest.approx(1.0)
    assert CAL.normalise(-40.0) == pytest.approx(-1.0)
    assert CAL.normalise(20.0) == pytest.approx(0.5)


def test_normalise_clamps_beyond_calibrated_range():
    assert CAL.normalise(90.0) == 1.0
    assert CAL.normalise(-90.0) == -1.0


def test_normalise_handles_asymmetric_calibration():
    cal = CalibrationData(neutral_angle_deg=5.0, left_angle_deg=-25.0, right_angle_deg=35.0)
    assert cal.normalise(-10.0) == pytest.approx(-0.5)   # 15 of 30 degrees left
    assert cal.normalise(20.0) == pytest.approx(0.5)     # 15 of 30 degrees right


# ----------------------------------------------------------------- dead zone
def test_dead_zone_removes_small_values():
    assert apply_dead_zone(0.05, 0.08) == 0.0
    assert apply_dead_zone(-0.08, 0.08) == 0.0


def test_dead_zone_is_continuous_at_its_edge():
    just_outside = apply_dead_zone(0.0801, 0.08)
    assert 0.0 < just_outside < 0.01


def test_dead_zone_keeps_sign_and_reaches_full_scale():
    assert apply_dead_zone(-1.0, 0.2) == pytest.approx(-1.0)
    assert apply_dead_zone(0.6, 0.2) == pytest.approx(0.5)


def test_zero_dead_zone_is_identity():
    assert apply_dead_zone(0.33, 0.0) == pytest.approx(0.33)


# ----------------------------------------------------------------- smoothing
def test_smoothing_alpha_bounds():
    assert smoothing_alpha(0.03, 0.0) == 1.0
    assert 0.0 < smoothing_alpha(0.03, 0.5) < 1.0
    assert smoothing_alpha(0.03, 0.9) < smoothing_alpha(0.03, 0.2)


def test_smoothing_is_frame_rate_independent():
    slow = SteeringProcessor(CAL, smoothing=0.6, dead_zone=0.0)
    fast = SteeringProcessor(CAL, smoothing=0.6, dead_zone=0.0)
    for _ in range(10):
        slow.update(40.0, 0.1)            # 1 second in 10 steps
    for _ in range(100):
        fast.update(40.0, 0.01)           # 1 second in 100 steps
    assert slow.value == pytest.approx(fast.value, abs=0.02)


def test_smoothing_eventually_reaches_target():
    proc = SteeringProcessor(CAL, smoothing=0.9, dead_zone=0.0)
    for _ in range(200):
        out = proc.update(40.0, 0.03)
    assert out == pytest.approx(1.0, abs=0.01)


def test_smoothing_reduces_jitter():
    rng = random.Random(1234)
    noisy = [rng.gauss(0.0, 6.0) for _ in range(300)]   # jittery raw angles (degrees)
    raw_out, smooth_out = [], []
    raw_proc = SteeringProcessor(CAL, smoothing=0.0, dead_zone=0.0)
    smooth_proc = SteeringProcessor(CAL, smoothing=0.8, dead_zone=0.0)
    for angle in noisy:
        raw_out.append(raw_proc.update(angle, 1 / 30))
        smooth_out.append(smooth_proc.update(angle, 1 / 30))

    def variance(values):
        mean = sum(values) / len(values)
        return sum((v - mean) ** 2 for v in values) / len(values)

    assert variance(smooth_out) < 0.5 * variance(raw_out)


# ---------------------------------------------------------- SteeringProcessor
def test_processor_outputs_normalised_value():
    proc = SteeringProcessor(CAL, sensitivity=1.0, smoothing=0.0, dead_zone=0.0)
    assert proc.update(20.0, 0.03) == pytest.approx(0.5)


def test_sensitivity_scales_and_clamps():
    proc = SteeringProcessor(CAL, sensitivity=2.0, smoothing=0.0, dead_zone=0.0)
    assert proc.update(10.0, 0.03) == pytest.approx(0.5)
    assert proc.update(30.0, 0.03) == pytest.approx(1.0)   # 0.75 * 2 clamped to 1


def test_missing_angle_returns_to_centre_immediately():
    proc = SteeringProcessor(CAL, smoothing=0.9, dead_zone=0.0)
    for _ in range(30):
        proc.update(40.0, 0.03)
    assert proc.update(None, 0.03) == 0.0
    assert proc.value == 0.0


def test_no_calibration_means_no_steering():
    proc = SteeringProcessor(None, smoothing=0.0, dead_zone=0.0)
    assert proc.update(40.0, 0.03) == 0.0


def test_dead_zone_applied_in_processor():
    proc = SteeringProcessor(CAL, smoothing=0.0, dead_zone=0.2)
    assert proc.update(4.0, 0.03) == 0.0   # 0.1 normalised, inside the 0.2 dead zone


def test_processor_output_is_bounded_for_random_input():
    rng = random.Random(7)
    proc = SteeringProcessor(CAL, sensitivity=3.0, smoothing=0.3, dead_zone=0.05)
    for _ in range(500):
        value = proc.update(rng.uniform(-200, 200), rng.uniform(0, 0.1))
        assert -1.0 <= value <= 1.0
        assert math.isfinite(value)
