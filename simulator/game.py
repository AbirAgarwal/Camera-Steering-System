"""Racing simulator game state (no pygame here, so it is unit-testable).

Controls arrive as ControlFrame objects. A frame with ``tracking_ok`` False is
treated as neutral: the car coasts and the simulator never drives itself.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum

from core.controls import ControlFrame, NEUTRAL
from simulator.environment import Environment
from simulator.vehicle import Vehicle

MAX_FRAME_DT = 0.1      # larger gaps (e.g. window dragging) are clamped


class GameState(Enum):
    RUNNING = "running"
    PAUSED = "paused"


@dataclass
class HudSnapshot:
    speed_kmh: float
    distance_m: float
    crashes: int
    time_s: float
    paused: bool
    tracking_ok: bool


class RacingGame:
    def __init__(self, seed: int | None = None) -> None:
        self._seed = seed
        self.vehicle = Vehicle()
        self.environment = Environment(rng=random.Random(seed))
        self.state = GameState.RUNNING
        self.crashes = 0
        self.time_s = 0.0
        self.last_control = NEUTRAL
        self.collision_flash = 0.0
        self.restart()

    # ----------------------------------------------------------------- control
    @property
    def paused(self) -> bool:
        return self.state is GameState.PAUSED

    def pause(self) -> None:
        if self.state is GameState.RUNNING:
            self.state = GameState.PAUSED

    def resume(self) -> None:
        if self.state is GameState.PAUSED:
            self.state = GameState.RUNNING

    def toggle_pause(self) -> None:
        if self.paused:
            self.resume()
        else:
            self.pause()

    def restart(self) -> None:
        self.vehicle.reset()
        self.environment = Environment(rng=random.Random(self._seed))
        self.environment.reset(player_y=0.0)
        self.crashes = 0
        self.time_s = 0.0
        self.collision_flash = 0.0
        self.state = GameState.RUNNING
        self.last_control = NEUTRAL

    # ------------------------------------------------------------------ update
    def update(self, dt: float, control: ControlFrame = NEUTRAL) -> None:
        self.last_control = control
        if control.pause:
            self.pause()
        if control.resume:
            self.resume()
        if self.paused:
            return
        dt = max(0.0, min(dt, MAX_FRAME_DT))
        if not control.tracking_ok:
            control = NEUTRAL
        self.vehicle.step(dt, control.steering, control.throttle, control.brake)
        self.time_s += dt
        self.environment.step(dt, self.vehicle.distance)
        self.collision_flash = max(0.0, self.collision_flash - dt)
        hits = self.environment.collisions(self.vehicle.x, self.vehicle.distance)
        for _ in hits:
            self.crashes += 1
            self.vehicle.speed *= 0.4        # heavy speed loss on impact
            self.collision_flash = 0.6

    # --------------------------------------------------------------------- HUD
    def hud(self) -> HudSnapshot:
        return HudSnapshot(
            speed_kmh=self.vehicle.speed_kmh,
            distance_m=self.vehicle.distance,
            crashes=self.crashes,
            time_s=self.time_s,
            paused=self.paused,
            tracking_ok=self.last_control.tracking_ok,
        )
