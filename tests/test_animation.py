"""Animation helpers: smooth, frame-rate independent, never overshooting."""
import pytest

from ui.animation import Smoothed, approach, ease_out_cubic, lerp, lerp_colour


def test_approach_moves_towards_target_without_overshoot():
    value = 0.0
    for _ in range(500):
        value = approach(value, 1.0, rate=14.0, dt=1 / 60)
        assert 0.0 <= value <= 1.0
    assert value == pytest.approx(1.0, abs=1e-3)


def test_approach_is_frame_rate_independent():
    # 1 second at 60 fps and 1 second at 20 fps land at the same place
    fast = 0.0
    for _ in range(60):
        fast = approach(fast, 1.0, 5.0, 1 / 60)
    slow = 0.0
    for _ in range(20):
        slow = approach(slow, 1.0, 5.0, 1 / 20)
    assert fast == pytest.approx(slow, abs=1e-6)


def test_approach_with_huge_dt_does_not_overshoot():
    assert approach(0.0, 1.0, rate=10.0, dt=100.0) == pytest.approx(1.0)
    assert approach(0.0, 1.0, rate=10.0, dt=100.0) <= 1.0


def test_approach_zero_dt_keeps_value():
    assert approach(0.3, 1.0, 10.0, 0.0) == 0.3


def test_smoothed_follows_steps_monotonically():
    s = Smoothed(0.0, rate=12.0)
    values = [s.update(1.0, 1 / 60) for _ in range(30)]
    assert all(b >= a for a, b in zip(values, values[1:]))   # no jitter back
    assert values[-1] > 0.9


def test_smoothed_snap_is_immediate():
    s = Smoothed(0.0)
    s.snap(0.7)
    assert s.value == 0.7


def test_lerp_and_clamping():
    assert lerp(0, 10, 0.25) == 2.5
    assert lerp(0, 10, 2.0) == 10
    assert lerp(0, 10, -1.0) == 0


def test_ease_out_cubic_bounds_and_direction():
    assert ease_out_cubic(0) == 0
    assert ease_out_cubic(1) == 1
    assert ease_out_cubic(0.5) > 0.5


def test_lerp_colour_endpoints():
    assert lerp_colour((0, 0, 0), (255, 255, 255), 0.0) == (0, 0, 0)
    assert lerp_colour((0, 0, 0), (255, 255, 255), 1.0) == (255, 255, 255)
    assert lerp_colour((0, 0, 0), (200, 100, 0), 0.5) == (100, 50, 0)
