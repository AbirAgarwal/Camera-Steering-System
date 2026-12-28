"""The control frame: the single contract between tracking and everything that
consumes controls (built-in simulator, external keyboard controller)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ControlFrame:
    steering: float = 0.0      # -1 (full left) .. +1 (full right)
    throttle: float = 0.0      # 0 .. 1
    brake: float = 0.0         # 0 .. 1
    tracking_ok: bool = False  # False means every control must be released
    pause: bool = False        # one-shot event
    resume: bool = False       # one-shot event


NEUTRAL = ControlFrame()
