"""Small animation helpers. Pure functions and one small class, no pygame.

All motion is time based (frame-rate independent), so the display moves at the
same speed at 30 and at 144 frames per second.
"""
from __future__ import annotations

import math


def approach(current: float, target: float, rate: float, dt: float) -> float:
    """Move ``current`` towards ``target`` exponentially.

    ``rate`` is in 1/seconds: larger is snappier. The step never overshoots the
    target, whatever ``dt`` is.
    """
    if dt <= 0.0 or rate <= 0.0:
        return current
    factor = 1.0 - math.exp(-rate * dt)
    return current + (target - current) * factor


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def lerp_colour(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(lerp(x, y, t))) for x, y in zip(a, b))  # type: ignore[return-value]


class Smoothed:
    """A value that follows a target with exponential smoothing.

    Used for display only (steering wheel, speedometer needle, pedal bars). It
    never feeds back into steering or physics.
    """

    def __init__(self, value: float = 0.0, rate: float = 14.0) -> None:
        self.value = value
        self.rate = rate

    def update(self, target: float, dt: float) -> float:
        self.value = approach(self.value, target, self.rate, dt)
        return self.value

    def snap(self, target: float) -> None:
        self.value = target
