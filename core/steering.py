"""Steering maths: wheel angle from two hands, normalisation, dead zone,
sensitivity and smoothing.

Pipeline for each processed frame:

    raw angle (deg) -> normalise with calibration (-1..1)
                    -> smoothing (time-constant based, frame-rate independent)
                    -> dead zone (removes jitter around centre)
                    -> sensitivity gain (clamped to -1..1)
"""
from __future__ import annotations

import math

from utils.mathx import clamp
from core.calibration import CalibrationData


def wheel_angle_deg(left_xy: tuple[float, float], right_xy: tuple[float, float],
                    aspect: float = 1.0) -> float:
    """Angle of the line joining the two hands, in degrees.

    Positive means the right hand is lower than the left one, which is what
    happens when the wheel is turned clockwise (to the right). ``aspect`` is
    frame width divided by height, so the angle is measured in true pixel
    proportions rather than in stretched normalised units.
    """
    dx = (right_xy[0] - left_xy[0]) * aspect
    dy = right_xy[1] - left_xy[1]
    return math.degrees(math.atan2(dy, dx))


def apply_dead_zone(value: float, dead_zone: float) -> float:
    """Zero inside +/- dead_zone; rescale the remainder so the output starts at 0
    (no jump when leaving the dead zone)."""
    if dead_zone <= 0.0:
        return value
    magnitude = abs(value)
    if magnitude <= dead_zone:
        return 0.0
    rescaled = (magnitude - dead_zone) / (1.0 - dead_zone)
    return math.copysign(min(rescaled, 1.0), value)


def smoothing_alpha(dt: float, smoothing: float) -> float:
    """Exponential smoothing factor for a time step.

    smoothing = 0 gives no filtering (alpha 1). Larger values use a longer time
    constant (up to 0.24 s at 0.95) so the result is the same at any frame rate.
    """
    if smoothing <= 0.0 or dt <= 0.0:
        return 1.0
    tau = clamp(smoothing, 0.0, 0.95) * 0.25
    return 1.0 - math.exp(-dt / tau)


class SteeringProcessor:
    """Stateful converter from raw wheel angles to a steering command."""

    MAX_DT = 0.2

    def __init__(self, calibration: CalibrationData | None = None, sensitivity: float = 1.0,
                 smoothing: float = 0.5, dead_zone: float = 0.08) -> None:
        self.calibration = calibration
        self.sensitivity = sensitivity
        self.smoothing = smoothing
        self.dead_zone = dead_zone
        self._smoothed = 0.0   # smoothed normalised angle, before dead zone
        self._output = 0.0     # final steering command

    @property
    def value(self) -> float:
        """Current steering command (-1..1)."""
        return self._output

    def configure(self, calibration: CalibrationData | None, sensitivity: float,
                  smoothing: float, dead_zone: float) -> None:
        self.calibration = calibration
        self.sensitivity = sensitivity
        self.smoothing = smoothing
        self.dead_zone = dead_zone

    def reset(self) -> None:
        self._smoothed = 0.0
        self._output = 0.0

    def normalise(self, raw_angle_deg: float) -> float:
        if self.calibration is None:
            return 0.0
        return self.calibration.normalise(raw_angle_deg)

    def update(self, raw_angle_deg: float | None, dt: float) -> float:
        """Advance one step. ``None`` means no usable two-hand angle: the output
        returns to centre immediately so the car cannot keep turning blind."""
        if raw_angle_deg is None or self.calibration is None:
            self.reset()
            return self._output
        dt = clamp(dt, 0.0, self.MAX_DT)
        target = self.normalise(raw_angle_deg)
        alpha = smoothing_alpha(dt, self.smoothing)
        self._smoothed += (target - self._smoothed) * alpha
        shaped = apply_dead_zone(self._smoothed, self.dead_zone)
        self._output = clamp(shaped * self.sensitivity, -1.0, 1.0)
        return self._output
