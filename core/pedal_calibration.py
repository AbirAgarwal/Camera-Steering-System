"""Per-pedal calibration for acceleration (right hand) and braking (left hand).

The wizard is a pure state machine fed one observation per frame, so it can be
tested without a camera. For each pedal it walks through:

1. prepare  both hands visible and relaxed on the wheel for PREPARE_S seconds
2. perform  the user raises the intended hand; a raise of MIN_RAISE starts the hold
3. hold     the raise must stay up for HOLD_S seconds; the samples are checked
4. review   the detected hand, peak raise and other-hand raise are shown; the
            user confirms (saved) or retries (nothing learned)

A recording is rejected (and never saved) when the hand identity is not
established, when the other hand is raised by a similar amount (both pedals at
once), or when the raise is implausibly small or large.

The saved engage height is ENGAGE_SHARE of the recorded raise, clamped, so a
user who raises less high gets a lower threshold without touching sensitivity.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from core.hand_identity import SOURCE_POSITION, SOURCE_TRACKED
from utils.paths import pedal_calibration_path

log = logging.getLogger(__name__)

PEDAL_CALIBRATION_VERSION = 1
ACCELERATE = "accelerate"
BRAKE = "brake"
PEDALS = (ACCELERATE, BRAKE)
SIDE_OF = {ACCELERATE: "right", BRAKE: "left"}
OTHER_SIDE = {ACCELERATE: "left", BRAKE: "right"}

MIN_RAISE = 0.04            # a deliberate raise reaches at least this (frame heights)
MAX_RAISE = 0.60            # anything above this is not a raise of one hand
PREPARE_S = 1.0
HOLD_S = 1.0
PERFORM_TIMEOUT_S = 8.0
ENGAGE_SHARE = 0.5
ENGAGE_MIN = 0.03
ENGAGE_MAX = 0.15
OTHER_HAND_LIMIT = 0.5      # other hand must stay below this share of the raise


@dataclass(frozen=True)
class Observation:
    now: float
    raise_by_side: dict          # "left"/"right" -> raise fraction, or None if not visible
    source_by_side: dict         # "left"/"right" -> identity source string


@dataclass
class PedalCalibration:
    accelerate_engage: float | None = None
    brake_engage: float | None = None
    accelerate_peak: float | None = None
    brake_peak: float | None = None
    created_at: str = ""
    version: int = PEDAL_CALIBRATION_VERSION

    def engage_map(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if self.accelerate_engage is not None:
            out[ACCELERATE] = self.accelerate_engage
        if self.brake_engage is not None:
            out[BRAKE] = self.brake_engage
        return out

    def to_dict(self) -> dict:
        return {"version": self.version, "created_at": self.created_at,
                "accelerate": {"engage": self.accelerate_engage, "peak": self.accelerate_peak},
                "brake": {"engage": self.brake_engage, "peak": self.brake_peak}}

    @classmethod
    def from_dict(cls, data: dict) -> "PedalCalibration":
        def value(section: str, key: str) -> float | None:
            entry = data.get(section) or {}
            raw = entry.get(key)
            try:
                number = float(raw)
            except (TypeError, ValueError):
                return None
            return number if 0.0 < number <= 1.0 else None

        return cls(accelerate_engage=value("accelerate", "engage"),
                   brake_engage=value("brake", "engage"),
                   accelerate_peak=value("accelerate", "peak"),
                   brake_peak=value("brake", "peak"),
                   created_at=str(data.get("created_at", "")))


class PedalCalibrationStore:
    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path) if path else pedal_calibration_path()

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> PedalCalibration | None:
        if not self._path.exists():
            return None
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("Pedal calibration unreadable - using defaults: %s", self._path)
            return None
        if not isinstance(data, dict):
            return None
        calibration = PedalCalibration.from_dict(data)
        if calibration.accelerate_engage is None and calibration.brake_engage is None:
            return None
        return calibration

    def save(self, calibration: PedalCalibration) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(calibration.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(self._path)

    def delete(self) -> None:
        try:
            self._path.unlink()
        except FileNotFoundError:
            pass


def engage_from_peak(peak: float) -> float:
    return max(ENGAGE_MIN, min(ENGAGE_MAX, ENGAGE_SHARE * peak))


class PedalWizard:
    """Walks through acceleration then brake. ``update`` takes one observation."""

    def __init__(self) -> None:
        self._index = 0
        self.phase = "prepare"          # prepare | perform | hold | review | done
        self.message = ""
        self.hint = ""                  # e.g. "You raised the left hand"
        self.progress = 0.0             # hold progress 0..1
        self.attempts = {p: 0 for p in PEDALS}
        self.results: dict[str, dict] = {}
        self._phase_since: float | None = None
        self._hold_since: float | None = None
        self._samples: list[tuple[float, float, str]] = []   # (own raise, other raise, source)
        self._review: dict | None = None
        self._prepare_message()

    # ------------------------------------------------------------- properties
    @property
    def pedal(self) -> str | None:
        return PEDALS[self._index] if self._index < len(PEDALS) else None

    @property
    def done(self) -> bool:
        return self.phase == "done"

    @property
    def review(self) -> dict | None:
        """Detected values for the pedal under review (None unless reviewing)."""
        return self._review if self.phase == "review" else None

    def result(self) -> PedalCalibration | None:
        if not self.done:
            return None
        return PedalCalibration(
            accelerate_engage=self.results[ACCELERATE]["engage"],
            brake_engage=self.results[BRAKE]["engage"],
            accelerate_peak=self.results[ACCELERATE]["peak"],
            brake_peak=self.results[BRAKE]["peak"],
            created_at=_dt.datetime.now().isoformat(timespec="seconds"))

    # ----------------------------------------------------------------- control
    def confirm(self) -> None:
        """User accepts the reviewed recording for the current pedal."""
        if self.phase != "review" or self._review is None or self.pedal is None:
            return
        peak = self._review["peak"]
        self.results[self.pedal] = {"engage": engage_from_peak(peak), "peak": peak}
        self._index += 1
        self._review = None
        if self.pedal is None:
            self.phase = "done"
            self.message = "Pedal calibration saved."
            self.hint = ""
        else:
            self._enter("prepare")
            self._prepare_message()

    def retry(self) -> None:
        """Discard the reviewed or failed recording and perform the same pedal again.
        Nothing from a discarded recording is saved."""
        if self.phase not in ("review", "failed") or self.pedal is None:
            return
        self._review = None
        if self.phase == "review":
            self.attempts[self.pedal] += 1
        self._enter("prepare")
        self._prepare_message()

    # ----------------------------------------------------------------- update
    def update(self, obs: Observation) -> None:
        pedal = self.pedal
        if pedal is None or self.phase in ("done", "review"):
            return
        own = obs.raise_by_side.get(SIDE_OF[pedal])
        other = obs.raise_by_side.get(OTHER_SIDE[pedal])
        own_src = obs.source_by_side.get(SIDE_OF[pedal])
        other_visible = other is not None
        own_visible = own is not None
        self.hint = ""

        if self.phase == "prepare":
            if not (own_visible and other_visible):
                self._phase_since = None
                self.message = "Show both hands to the camera, resting on the wheel."
                return
            if own >= MIN_RAISE or other >= MIN_RAISE:
                self._phase_since = None
                self.message = "Keep both hands relaxed on the wheel."
                return
            if self._phase_since is None:
                self._phase_since = obs.now
            if obs.now - self._phase_since >= PREPARE_S:
                self._enter("perform")
                self._prepare_message(perform=True)
            return

        if self.phase == "perform":
            if (own_visible and own >= MIN_RAISE and own_src in (SOURCE_TRACKED, SOURCE_POSITION)):
                self._enter("hold")
                self._hold_since = obs.now
                self._samples = []
                self.message = f"Hold it up - {HOLD_S:.0f} second."
                return
            if own_visible and own >= MIN_RAISE and own_src not in (SOURCE_TRACKED, SOURCE_POSITION):
                self.hint = "Hand not identified - keep both hands in view."
            elif other_visible and other >= MIN_RAISE and not (own_visible and own >= MIN_RAISE):
                self.hint = (f"You raised the {OTHER_SIDE[pedal].upper()} hand. "
                             f"{pedal.capitalize()} uses the {SIDE_OF[pedal].upper()} hand.")
            if self._phase_since is None:
                self._phase_since = obs.now
            elif obs.now - self._phase_since >= PERFORM_TIMEOUT_S:
                self._enter("failed")
                self.attempts[pedal] += 1
                self.message = (f"Not detected within {PERFORM_TIMEOUT_S:.0f} seconds. "
                                "Press Retry, then raise the hand.")
            return

        if self.phase == "hold":
            if not (own_visible and own >= MIN_RAISE):
                self._enter("perform")
                self._prepare_message(perform=True)
                self.message = "Gesture dropped - raise the hand again and keep it up."
                return
            self._samples.append((own, other if other_visible else 0.0, own_src or ""))
            elapsed = obs.now - (self._hold_since or obs.now)
            self.progress = min(1.0, elapsed / HOLD_S)
            if elapsed >= HOLD_S:
                self._evaluate(pedal)
            return

        if self.phase == "failed":
            return

    # ------------------------------------------------------------- internals
    def _enter(self, phase: str) -> None:
        self.phase = phase
        self._phase_since = None
        self.progress = 0.0
        if phase != "hold":
            self._hold_since = None

    def _prepare_message(self, perform: bool = False) -> None:
        pedal = self.pedal
        if pedal is None:
            return
        side = SIDE_OF[pedal].upper()
        verb = "accelerate" if pedal == ACCELERATE else "brake"
        if perform:
            self.message = f"Now raise your {side} hand to {verb}, palm open."
        else:
            self.message = (f"Step {self._index + 1} of 2: {verb} with your {side} hand. "
                            "Keep both hands on the wheel until the prompt.")

    def _evaluate(self, pedal: str) -> None:
        own_values = [s[0] for s in self._samples]
        other_values = [s[1] for s in self._samples]
        sources = {s[2] for s in self._samples}
        peak = statistics.median(own_values) if own_values else 0.0
        other_peak = max(other_values) if other_values else 0.0
        self._samples = []
        self._hold_since = None
        self.progress = 1.0
        reason = ""
        if not sources or not sources <= {SOURCE_TRACKED, SOURCE_POSITION}:
            reason = "The hand could not be identified reliably. Keep both hands in view."
        elif peak < MIN_RAISE:
            reason = "The raise was too small. Lift the hand higher."
        elif peak > MAX_RAISE:
            reason = "The hand was raised too high to be a pedal gesture."
        elif other_peak >= peak * OTHER_HAND_LIMIT:
            reason = (f"The {OTHER_SIDE[pedal]} hand was raised too. Raise only the "
                      f"{SIDE_OF[pedal]} hand for this pedal.")
        if reason:
            self._enter("failed")
            self.message = reason + " Press Retry."
            self.attempts[pedal] += 1
            self._review = None
            return
        self._review = {"peak": peak, "other_peak": other_peak,
                        "side": SIDE_OF[pedal], "engage": engage_from_peak(peak)}
        self._enter("review")
        self.message = "Check the reading, then Confirm to save or Retry."
