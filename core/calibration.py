"""Steering calibration: data model, validation, persistence and the guided
wizard that records neutral / left / right hand positions.

The wizard is a pure state machine fed with one observation per frame
(raw wheel angle and both wrist heights, or None when hands are not visible),
so it is fully testable without a camera.

Why per-hand heights are recorded
---------------------------------
Turning a wheel lifts one hand and lowers the other. If pedal gestures were
measured against one fixed height, a normal turn would look like a raised
hand and would accelerate or brake. The calibration therefore records where
each wrist sits at full left, neutral and full right, and pedal gestures are
measured against that expected height for the current steering angle.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from utils.paths import calibration_path

log = logging.getLogger(__name__)

CALIBRATION_VERSION = 2
MIN_SIDE_SPAN_DEG = 10.0       # each side must rotate at least this far
MAX_NEUTRAL_SPREAD_DEG = 6.0   # hands must be steady while recording neutral

HandYPoints = tuple[float, float, float]   # wrist y at (left, neutral, right)


@dataclass
class CalibrationData:
    neutral_angle_deg: float
    left_angle_deg: float
    right_angle_deg: float
    neutral_wrist_y: float = 0.5
    created_at: str = ""
    version: int = CALIBRATION_VERSION
    left_hand_y: HandYPoints | None = None    # left wrist height across the turn
    right_hand_y: HandYPoints | None = None   # right wrist height across the turn

    def normalise(self, angle_deg: float) -> float:
        """Map a raw angle to -1 (full left) .. +1 (full right)."""
        if not all(math.isfinite(v) for v in (angle_deg, self.neutral_angle_deg,
                                             self.left_angle_deg, self.right_angle_deg)):
            return 0.0
        if angle_deg >= self.neutral_angle_deg:
            span = self.right_angle_deg - self.neutral_angle_deg
            value = (angle_deg - self.neutral_angle_deg) / span if span > 0 else 0.0
        else:
            span = self.neutral_angle_deg - self.left_angle_deg
            value = (angle_deg - self.neutral_angle_deg) / span if span > 0 else 0.0
        return max(-1.0, min(1.0, value))

    def expected_hand_y(self, angle_deg: float) -> tuple[float, float]:
        """Where (left, right) wrists are expected to sit for a steering angle."""
        if self.left_hand_y is None or self.right_hand_y is None:
            return self.neutral_wrist_y, self.neutral_wrist_y
        xs = [self.left_angle_deg, self.neutral_angle_deg, self.right_angle_deg]
        left_y = float(np.interp(angle_deg, xs, self.left_hand_y))
        right_y = float(np.interp(angle_deg, xs, self.right_hand_y))
        return left_y, right_y

    def problems(self) -> list[str]:
        """Human-readable reasons this calibration is unusable (empty when valid)."""
        issues: list[str] = []
        if not self.left_angle_deg < self.neutral_angle_deg < self.right_angle_deg:
            issues.append("Left, neutral and right positions are not in order. "
                          "Turn the wheel clearly left, then clearly right.")
        if self.neutral_angle_deg - self.left_angle_deg < MIN_SIDE_SPAN_DEG:
            issues.append(f"Left turn is too small (under {MIN_SIDE_SPAN_DEG:.0f} degrees). "
                          "Turn further left.")
        if self.right_angle_deg - self.neutral_angle_deg < MIN_SIDE_SPAN_DEG:
            issues.append(f"Right turn is too small (under {MIN_SIDE_SPAN_DEG:.0f} degrees). "
                          "Turn further right.")
        if not 0.0 <= self.neutral_wrist_y <= 1.0:
            issues.append("Neutral hand height is outside the camera frame.")
        return issues

    def is_valid(self) -> bool:
        return not self.problems()

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "neutral_angle_deg": self.neutral_angle_deg,
            "left_angle_deg": self.left_angle_deg,
            "right_angle_deg": self.right_angle_deg,
            "neutral_wrist_y": self.neutral_wrist_y,
            "left_hand_y": list(self.left_hand_y) if self.left_hand_y else None,
            "right_hand_y": list(self.right_hand_y) if self.right_hand_y else None,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationData":
        def points(key: str) -> HandYPoints | None:
            value = data.get(key)
            if value is None:
                return None
            return tuple(float(v) for v in value)  # type: ignore[return-value]

        return cls(
            neutral_angle_deg=float(data["neutral_angle_deg"]),
            left_angle_deg=float(data["left_angle_deg"]),
            right_angle_deg=float(data["right_angle_deg"]),
            neutral_wrist_y=float(data.get("neutral_wrist_y", 0.5)),
            created_at=str(data.get("created_at", "")),
            version=int(data.get("version", CALIBRATION_VERSION)),
            left_hand_y=points("left_hand_y"),
            right_hand_y=points("right_hand_y"),
        )


class CalibrationStore:
    """Reads and writes the calibration file locally."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else calibration_path()

    def load(self) -> CalibrationData | None:
        if not self.path.exists():
            return None
        try:
            data = CalibrationData.from_dict(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("Ignoring unreadable calibration file: %s", exc)
            return None
        if not data.is_valid():
            log.warning("Stored calibration is invalid: %s", "; ".join(data.problems()))
            return None
        return data

    def save(self, data: CalibrationData) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def delete(self) -> None:
        if self.path.exists():
            self.path.unlink()


def make_calibration(neutral: float, left: float, right: float,
                     neutral_wrist_y: float = 0.5,
                     left_hand_y: HandYPoints | None = None,
                     right_hand_y: HandYPoints | None = None) -> CalibrationData:
    stamp = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    return CalibrationData(neutral, left, right, neutral_wrist_y, created_at=stamp,
                           left_hand_y=left_hand_y, right_hand_y=right_hand_y)


# --------------------------------------------------------------------- wizard

class CalibrationWizard:
    """Guided calibration. Call ``update`` every frame.

    Steps: hands -> neutral -> left -> right -> validate -> done / failed.
    Losing the hands during a recording step restarts that step, so the stored
    values always come from a continuous, steady recording.
    """

    HANDS_HOLD_S = 1.0
    MAX_DT = 0.25
    _INSTRUCTIONS = {
        "neutral": "Hold the wheel steady in the neutral position.",
        "left": "Slowly turn the wheel fully to the LEFT and hold.",
        "right": "Slowly turn the wheel fully to the RIGHT and hold.",
    }

    def __init__(self, neutral_duration: float = 2.0, turn_duration: float = 3.0) -> None:
        self._durations = {"neutral": neutral_duration, "left": turn_duration,
                           "right": turn_duration}
        self.restart()

    # ------------------------------------------------------------ public state
    @property
    def step(self) -> str:
        return self._step

    @property
    def done(self) -> bool:
        return self._step == "done"

    @property
    def failed(self) -> bool:
        return self._step == "failed"

    @property
    def result(self) -> CalibrationData | None:
        return self._result

    @property
    def message(self) -> str:
        return self._message

    @property
    def progress(self) -> float:
        if self._step in ("done", "validate", "failed"):
            return 1.0
        if self._step in self._durations:
            return min(1.0, self._accum / self._durations[self._step])
        return min(1.0, self._hands_accum / self.HANDS_HOLD_S)

    # ----------------------------------------------------------------- control
    def restart(self) -> None:
        self._step = "hands"
        self._notice = ""
        self._message = "Place both hands on the wheel, as if holding it at 9 and 3 o'clock."
        self._hands_accum = 0.0
        self._accum = 0.0
        self._last_now: float | None = None
        self._clear_samples()
        self._neutral: float | None = None
        self._left: float | None = None
        self._right: float | None = None
        self._neutral_wrist = 0.5
        self._hand_points: dict[str, tuple[float, float]] = {}
        self._result: CalibrationData | None = None

    def update(self, raw_angle_deg: float | None, hand_ys: tuple[float, float] | None,
               now: float) -> None:
        """Feed one frame: the raw wheel angle and (left, right) wrist heights."""
        if self._step in ("done", "failed"):
            return
        dt = 0.0 if self._last_now is None else min(max(now - self._last_now, 0.0), self.MAX_DT)
        self._last_now = now
        visible = raw_angle_deg is not None and hand_ys is not None

        if self._step == "hands":
            self._hands_accum = self._hands_accum + dt if visible else 0.0
            if self._hands_accum >= self.HANDS_HOLD_S:
                self._enter("neutral")
            return

        if self._step == "validate":
            return

        if not visible:
            self._accum = 0.0
            self._clear_samples()
            self._message = ("Hands not detected - show both hands to the camera. "
                             + self._INSTRUCTIONS[self._step])
            return

        self._angles.append(raw_angle_deg)
        self._left_ys.append(hand_ys[0])
        self._right_ys.append(hand_ys[1])
        self._accum += dt
        self._message = ((self._notice + " ") if self._notice else "") + self._INSTRUCTIONS[self._step]
        if self._accum >= self._durations[self._step]:
            self._finish_step(self._step)

    # ----------------------------------------------------------------- helpers
    def _clear_samples(self) -> None:
        self._angles: list[float] = []
        self._left_ys: list[float] = []
        self._right_ys: list[float] = []

    def _enter(self, step: str) -> None:
        self._step = step
        self._accum = 0.0
        self._notice = ""
        self._clear_samples()
        self._message = self._INSTRUCTIONS.get(step, "")

    def _finish_step(self, step: str) -> None:
        angles = np.asarray(self._angles, dtype=float)
        if step == "neutral":
            spread = float(angles.max() - angles.min()) if angles.size else 0.0
            if spread > MAX_NEUTRAL_SPREAD_DEG:
                self._notice = ("Hands were moving too much to record neutral - "
                                "hold the wheel still.")
                self._accum = 0.0
                self._clear_samples()
                self._message = self._notice + " " + self._INSTRUCTIONS["neutral"]
                return
            self._neutral = float(np.median(angles))
            self._hand_points["left_neutral"] = float(np.median(self._left_ys))
            self._hand_points["right_neutral"] = float(np.median(self._right_ys))
            self._neutral_wrist = (self._hand_points["left_neutral"]
                                   + self._hand_points["right_neutral"]) / 2
            self._enter("left")
        elif step == "left":
            self._left = float(np.percentile(angles, 5))
            self._hand_points["left_left"] = float(np.percentile(self._left_ys, 5))
            self._hand_points["right_left"] = float(np.percentile(self._right_ys, 5))
            self._enter("right")
        elif step == "right":
            self._right = float(np.percentile(angles, 95))
            self._hand_points["left_right"] = float(np.percentile(self._left_ys, 95))
            self._hand_points["right_right"] = float(np.percentile(self._right_ys, 95))
            self._validate()

    def _validate(self) -> None:
        self._step = "validate"
        hp = self._hand_points
        left_points = (hp["left_left"], hp["left_neutral"], hp["left_right"])
        right_points = (hp["right_left"], hp["right_neutral"], hp["right_right"])
        data = make_calibration(self._neutral, self._left, self._right, self._neutral_wrist,
                                left_hand_y=left_points, right_hand_y=right_points)
        issues = data.problems()
        if issues:
            self._step = "failed"
            self._message = " ".join(issues) + " Press Recalibrate to try again."
            self._result = None
        else:
            self._step = "done"
            self._message = "Calibration complete and saved."
            self._result = data
