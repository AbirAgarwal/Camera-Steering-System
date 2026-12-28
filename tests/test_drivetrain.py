"""Display-only drivetrain: gear selection and engine speed."""
from simulator.vehicle import (GEAR_TOP_SPEED_MS, IDLE_RPM, MAX_SPEED, REDLINE_RPM,
                               gear_for_speed, engine_rpm)


def test_gear_selection_at_standstill_and_top_speed():
    assert gear_for_speed(0.0) == 1
    assert gear_for_speed(MAX_SPEED) == 5


def test_gear_increases_monotonically_with_speed():
    gears = [gear_for_speed(v / 10) for v in range(0, 400)]
    assert gears == sorted(gears)
    assert set(gears) == {1, 2, 3, 4, 5}


def test_rpm_stays_within_idle_and_redline():
    for v in [0.0, 3.0, 9.0, 9.1, 20.0, 31.0, MAX_SPEED, MAX_SPEED + 5]:
        for throttle in (0.0, 0.5, 1.0):
            rpm = engine_rpm(v, throttle)
            assert IDLE_RPM <= rpm <= REDLINE_RPM


def test_rpm_rises_with_speed_inside_a_gear():
    assert engine_rpm(2.0) < engine_rpm(7.0)


def test_rpm_drops_on_upshift():
    just_before = engine_rpm(GEAR_TOP_SPEED_MS[0] - 0.01)
    just_after = engine_rpm(GEAR_TOP_SPEED_MS[0] + 0.01)
    assert just_after < just_before


def test_throttle_adds_a_revs_bump_when_standing_still():
    assert engine_rpm(0.0, 1.0) > engine_rpm(0.0, 0.0)
