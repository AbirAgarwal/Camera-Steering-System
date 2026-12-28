"""Racing simulator: physics driven by controls, traffic, collisions, pause/restart."""
from __future__ import annotations

import pytest

from core.controls import ControlFrame
from simulator.environment import TrafficCar
from simulator.game import RacingGame
from simulator.vehicle import GRASS_LIMIT_M, MAX_SPEED, Vehicle

LIVE = dict(tracking_ok=True)


def run_vehicle(v, seconds, **kw):
    dt = 1 / 60
    for _ in range(int(seconds / dt)):
        v.step(dt, kw.get("steering", 0.0), kw.get("throttle", 0.0), kw.get("brake", 0.0))


def test_throttle_accelerates_and_is_capped():
    v = Vehicle()
    run_vehicle(v, 2.0, throttle=1.0)
    assert v.speed > 5
    run_vehicle(v, 60.0, throttle=1.0)
    assert v.speed <= MAX_SPEED + 1e-9


def test_brake_slows_the_car():
    v = Vehicle()
    run_vehicle(v, 5.0, throttle=1.0)
    before = v.speed
    run_vehicle(v, 1.0, brake=1.0)
    assert v.speed < before - 5


def test_coasting_slows_down_without_input():
    v = Vehicle()
    run_vehicle(v, 5.0, throttle=1.0)
    before = v.speed
    run_vehicle(v, 3.0)
    assert v.speed < before


def test_braking_stops_faster_than_coasting():
    coast, brake = Vehicle(), Vehicle()
    run_vehicle(coast, 5.0, throttle=1.0)
    run_vehicle(brake, 5.0, throttle=1.0)
    run_vehicle(coast, 1.0)
    run_vehicle(brake, 1.0, brake=1.0)
    assert brake.speed < coast.speed


def test_steering_moves_car_only_when_moving():
    parked = Vehicle()
    run_vehicle(parked, 1.0, steering=1.0)
    assert parked.x == pytest.approx(0.0)
    moving = Vehicle()
    run_vehicle(moving, 3.0, throttle=0.6)
    run_vehicle(moving, 1.0, steering=1.0, throttle=0.6)
    assert moving.x > 1.0


def test_steering_direction_is_respected():
    v = Vehicle()
    run_vehicle(v, 3.0, throttle=0.6)
    run_vehicle(v, 1.0, steering=-1.0, throttle=0.6)
    assert v.x < 0


def test_leaving_the_tarmac_flags_grass_and_is_bounded():
    v = Vehicle(x=7.0, speed=20.0)
    v.step(1 / 60, 0.0, 0.0, 0.0)
    assert v.on_grass
    run_vehicle(v, 30.0, steering=1.0, throttle=1.0)
    assert abs(v.x) <= GRASS_LIMIT_M + 1e-9


def test_distance_accumulates_with_speed():
    v = Vehicle()
    run_vehicle(v, 5.0, throttle=1.0)
    assert v.distance > 0
    assert v.speed_kmh == pytest.approx(v.speed * 3.6)


# ---------------------------------------------------------------- game level
def test_game_is_driven_by_control_frames():
    game = RacingGame(seed=1)
    for _ in range(120):
        game.update(1 / 60, ControlFrame(throttle=1.0, **LIVE))
    assert game.hud().speed_kmh > 20
    assert game.hud().distance_m > 0


def test_tracking_lost_means_no_driving():
    game = RacingGame(seed=1)
    for _ in range(120):
        game.update(1 / 60, ControlFrame(throttle=1.0, **LIVE))
    speed = game.vehicle.speed
    for _ in range(60):
        game.update(1 / 60, ControlFrame(throttle=1.0, tracking_ok=False))
    assert game.vehicle.speed < speed   # coasting, not accelerating


def test_pause_freezes_the_world_and_resume_continues():
    game = RacingGame(seed=2)
    game.update(1 / 60, ControlFrame(throttle=1.0, **LIVE))
    for _ in range(60):
        game.update(1 / 60, ControlFrame(throttle=1.0, **LIVE))
    game.pause()
    distance = game.vehicle.distance
    for _ in range(60):
        game.update(1 / 60, ControlFrame(throttle=1.0, **LIVE))
    assert game.vehicle.distance == distance
    game.resume()
    game.update(1 / 60, ControlFrame(throttle=1.0, **LIVE))
    assert game.vehicle.distance > distance


def test_pause_and_resume_come_from_control_events():
    game = RacingGame(seed=2)
    game.update(1 / 60, ControlFrame(pause=True, **LIVE))
    assert game.paused
    game.update(1 / 60, ControlFrame(resume=True, **LIVE))
    assert not game.paused


def test_restart_resets_progress():
    game = RacingGame(seed=3)
    for _ in range(300):
        game.update(1 / 60, ControlFrame(throttle=1.0, **LIVE))
    game.restart()
    hud = game.hud()
    assert hud.distance_m == 0 and hud.crashes == 0 and hud.speed_kmh == 0


def test_collision_is_detected_and_counted_once():
    game = RacingGame(seed=4)
    game.environment.traffic.clear()
    game.environment.traffic.append(TrafficCar(lane=0, world_y=0.5, speed=0.0,
                                               colour=(255, 0, 0)))
    game.vehicle.speed = 20.0
    game.update(1 / 60, ControlFrame(**LIVE))
    assert game.crashes == 1
    assert game.vehicle.speed < 20.0 * 0.5
    game.update(1 / 60, ControlFrame(**LIVE))   # cooldown: same car not counted again
    assert game.crashes == 1


def test_no_collision_in_another_lane():
    game = RacingGame(seed=4)
    game.environment.traffic.clear()
    game.environment.traffic.append(TrafficCar(lane=1, world_y=0.5, speed=0.0,
                                               colour=(255, 0, 0)))
    game.update(1 / 60, ControlFrame(**LIVE))
    assert game.crashes == 0


def test_traffic_is_deterministic_for_a_seed():
    a, b = RacingGame(seed=42), RacingGame(seed=42)
    for _ in range(300):
        a.update(1 / 30, ControlFrame(throttle=0.5, **LIVE))
        b.update(1 / 30, ControlFrame(throttle=0.5, **LIVE))
    assert [(c.lane, round(c.world_y, 3)) for c in a.environment.traffic] == \
           [(c.lane, round(c.world_y, 3)) for c in b.environment.traffic]


def test_huge_frame_gap_is_clamped():
    game = RacingGame(seed=5)
    game.vehicle.speed = 10.0
    game.update(5.0, ControlFrame(**LIVE))   # e.g. window was dragged for 5 s
    assert game.vehicle.distance <= 10.0 * 0.1 + 1e-6
