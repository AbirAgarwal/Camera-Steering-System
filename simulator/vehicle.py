"""Player vehicle physics (1-D lateral model on a straight road).

Units: metres, seconds, metres per second. All motion comes from the control
inputs; nothing is animated on a script.
"""
from __future__ import annotations

from dataclasses import dataclass

from utils.mathx import clamp

MAX_SPEED = 38.0            # m/s  (~137 km/h)
MAX_ACCEL = 6.0             # m/s^2 at full throttle, standing start
MAX_BRAKE = 12.0            # m/s^2 at full brake
ROLLING_RESISTANCE = 0.15   # m/s^2 always opposing motion
AIR_DRAG = 0.0009           # m/s^2 per (m/s)^2
MAX_LATERAL_SPEED = 4.5     # m/s of sideways travel at full steering
LATERAL_FULL_SPEED = 12.0   # m/s speed at which steering reaches full authority
LANE_LIMIT_M = 6.0          # half width of the tarmac
GRASS_LIMIT_M = 9.0         # car cannot drive further onto the grass than this
GRASS_DRAG = 3.0            # extra deceleration (m/s^2) per m/s while on grass


@dataclass
class Vehicle:
    x: float = 0.0          # lateral position, metres from road centre
    speed: float = 0.0      # m/s, never negative
    distance: float = 0.0   # metres travelled (odometer)
    on_grass: bool = False

    def reset(self) -> None:
        self.x = 0.0
        self.speed = 0.0
        self.distance = 0.0
        self.on_grass = False

    def step(self, dt: float, steering: float, throttle: float, brake: float) -> None:
        if dt <= 0.0:
            return
        steering = clamp(steering, -1.0, 1.0)
        throttle = clamp(throttle, 0.0, 1.0)
        brake = clamp(brake, 0.0, 1.0)
        v = self.speed

        accel = throttle * MAX_ACCEL * max(0.0, 1.0 - v / MAX_SPEED)
        accel -= brake * MAX_BRAKE
        accel -= ROLLING_RESISTANCE + AIR_DRAG * v * v
        self.on_grass = abs(self.x) > LANE_LIMIT_M
        if self.on_grass:
            accel -= GRASS_DRAG * v

        # steering authority grows with speed; you cannot turn a parked car
        authority = min(1.0, v / LATERAL_FULL_SPEED)
        lateral_speed = steering * MAX_LATERAL_SPEED * authority

        new_v = v + accel * dt
        self.speed = clamp(new_v, 0.0, MAX_SPEED)
        self.distance += self.speed * dt
        self.x = clamp(self.x + lateral_speed * dt, -GRASS_LIMIT_M, GRASS_LIMIT_M)

    @property
    def speed_kmh(self) -> float:
        return self.speed * 3.6


# ---------------------------------------------------------------- drivetrain
# Display-only drivetrain: gear and engine speed are derived from the vehicle
# speed, so they never influence the physics above.
GEAR_TOP_SPEED_MS = (9.0, 16.0, 24.0, 31.0, MAX_SPEED)   # top speed of gears 1..5
IDLE_RPM = 900.0
REDLINE_RPM = 7600.0


def gear_for_speed(speed_ms: float) -> int:
    """Gear 1..5 that fits the speed (automatic gearbox)."""
    for gear, top in enumerate(GEAR_TOP_SPEED_MS, start=1):
        if speed_ms <= top:
            return gear
    return len(GEAR_TOP_SPEED_MS)


def engine_rpm(speed_ms: float, throttle: float = 0.0) -> float:
    """Engine speed for the speed and gear. Within each gear the rev range runs
    from idle to redline; a small rev bump follows the throttle, as on a real car."""
    gear = gear_for_speed(speed_ms)
    lower = GEAR_TOP_SPEED_MS[gear - 2] if gear > 1 else 0.0
    upper = GEAR_TOP_SPEED_MS[gear - 1]
    fraction = clamp((speed_ms - lower) / max(upper - lower, 1e-6), 0.0, 1.0)
    rpm = IDLE_RPM + fraction * (REDLINE_RPM - IDLE_RPM - 500.0)
    rpm += clamp(throttle, 0.0, 1.0) * 450.0
    return clamp(rpm, IDLE_RPM, REDLINE_RPM)
