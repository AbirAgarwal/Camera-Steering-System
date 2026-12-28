"""Road environment: lanes, traffic and collision detection.

Traffic cars are placed in the three lanes at random, always with a safe
gap, drive at their own constant speed and are recycled when behind the
player. Collisions are axis-aligned box overlaps in road coordinates.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

LANE_WIDTH = 3.6          # metres
LANES = (-1, 0, 1)        # lane index -> x = index * LANE_WIDTH
PLAYER_LENGTH = 4.5
PLAYER_WIDTH = 1.8
TRAFFIC_LENGTH = 4.5
TRAFFIC_WIDTH = 1.8
SPAWN_AHEAD_M = 260.0
DESPAWN_BEHIND_M = 60.0
MIN_GAP_M = 28.0
MAX_TRAFFIC = 9
COLLISION_COOLDOWN_S = 1.0


@dataclass
class TrafficCar:
    lane: int
    world_y: float     # metres along the road
    speed: float       # m/s
    colour: tuple[int, int, int]
    cooldown: float = 0.0

    @property
    def x(self) -> float:
        return self.lane * LANE_WIDTH


_COLOURS = ((220, 60, 60), (70, 130, 230), (235, 200, 60), (200, 200, 210), (120, 200, 120))


@dataclass
class Environment:
    rng: random.Random = field(default_factory=random.Random)
    traffic: list[TrafficCar] = field(default_factory=list)
    next_spawn_y: float = 0.0
    time_s: float = 0.0

    def reset(self, player_y: float = 0.0) -> None:
        self.traffic.clear()
        self.next_spawn_y = player_y + 60.0
        self.time_s = 0.0
        self._fill(player_y)

    def step(self, dt: float, player_y: float) -> None:
        self.time_s += dt
        for car in self.traffic:
            car.world_y += car.speed * dt
            car.cooldown = max(0.0, car.cooldown - dt)
        self.traffic = [c for c in self.traffic if c.world_y >= player_y - DESPAWN_BEHIND_M]
        self._fill(player_y)

    def _fill(self, player_y: float) -> None:
        while len(self.traffic) < MAX_TRAFFIC and self.next_spawn_y < player_y + SPAWN_AHEAD_M:
            lane = self.rng.choice(LANES)
            y = max(self.next_spawn_y, player_y + 40.0)
            # keep a gap in every lane so the road is never a wall
            if all(abs(c.world_y - y) >= MIN_GAP_M or c.lane != lane for c in self.traffic):
                self.traffic.append(TrafficCar(
                    lane=lane, world_y=y, speed=self.rng.uniform(10.0, 20.0),
                    colour=self.rng.choice(_COLOURS)))
            self.next_spawn_y = y + self.rng.uniform(18.0, 45.0)

    def collisions(self, player_x: float, player_y: float) -> list[TrafficCar]:
        """Cars overlapping the player this frame (respecting the cooldown)."""
        hits: list[TrafficCar] = []
        half_len = (PLAYER_LENGTH + TRAFFIC_LENGTH) / 2
        half_wid = (PLAYER_WIDTH + TRAFFIC_WIDTH) / 2
        for car in self.traffic:
            if car.cooldown > 0.0:
                continue
            if abs(car.world_y - player_y) < half_len and abs(car.x - player_x) < half_wid:
                car.cooldown = COLLISION_COOLDOWN_S
                hits.append(car)
        return hits
