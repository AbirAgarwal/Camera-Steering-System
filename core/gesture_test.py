"""Guided gesture test: a pure state machine, independent of pygame and the camera.

The screen feeds it what the tracking pipeline recognised each frame. A step
passes when its gesture becomes *active* (pedals) or fires as an
event (pause, resume, recalibrate). A step fails when nothing is detected
within ``timeout_s``. The user can retry a step or skip it.

Nothing here changes the app's behaviour: the screen decides what to show, and
the app keeps controls neutral while the test runs.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from core.gesture_engine import (ACCELERATE, BRAKE, PAUSE, RECALIBRATE, RESUME)

PEDAL_GESTURES = (ACCELERATE, BRAKE)

DEFAULT_TIMEOUT_S = 15.0
PASS_DISPLAY_S = 1.2     # how long a pass is shown before moving on


@dataclass(frozen=True)
class TestStep:
    gesture: str
    title: str
    instructions: tuple[str, ...]
    kind: str            # "held" (pedal) or "event" (one-shot)


STEPS: tuple[TestStep, ...] = (
    TestStep(ACCELERATE, "Accelerate",
             ("Keep the left hand on the wheel.",
              "Raise your RIGHT hand, palm open, above the wheel line.",
              "Hold it up for about half a second."),
             "held"),
    TestStep(BRAKE, "Brake",
             ("Keep the right hand on the wheel.",
              "Raise your LEFT hand, palm open, above the wheel line.",
              "Hold it up for about half a second."),
             "held"),
    TestStep(PAUSE, "Pause",
             ("Raise BOTH open palms together, above the wheel line.",
              "Hold them for about 0.6 seconds. The game pauses; nothing is driven."),
             "event"),
    TestStep(RESUME, "Resume",
             ("Make a thumbs-up with either hand.",
              "Hold it for about half a second."),
             "event"),
    TestStep(RECALIBRATE, "Recalibrate",
             ("Make BOTH hands into fists and hold them.",
              "Hold for about 2 seconds. The calibration screen opens in normal use,",
              "but is suppressed during this test."),
             "event"),
)


class StepStatus(Enum):
    WAITING = "waiting"
    TESTING = "testing"
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class GestureTestSession:
    def __init__(self, steps: tuple[TestStep, ...] = STEPS,
                 timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.steps = steps
        self.timeout_s = timeout_s
        self.statuses = [StepStatus.WAITING] * len(steps)
        self.attempts = [0] * len(steps)
        self.failure_reason = [""] * len(steps)
        self.index = 0
        self._started_at: float | None = None
        self._passed_at: float | None = None
        self.last_seen: frozenset[str] = frozenset()   # gestures seen in the last update

    # ----------------------------------------------------------------- state
    @property
    def current(self) -> TestStep | None:
        return self.steps[self.index] if 0 <= self.index < len(self.steps) else None

    @property
    def finished(self) -> bool:
        return all(s in (StepStatus.PASSED, StepStatus.FAILED, StepStatus.SKIPPED)
                   for s in self.statuses)

    @property
    def passed_count(self) -> int:
        return sum(1 for s in self.statuses if s is StepStatus.PASSED)

    @property
    def failed_count(self) -> int:
        return sum(1 for s in self.statuses if s is StepStatus.FAILED)

    def elapsed(self, now: float) -> float:
        return 0.0 if self._started_at is None else max(0.0, now - self._started_at)

    def time_left(self, now: float) -> float:
        return max(0.0, self.timeout_s - self.elapsed(now))

    # --------------------------------------------------------------- control
    def start(self, now: float) -> None:
        self.statuses = [StepStatus.WAITING] * len(self.steps)
        self.attempts = [0] * len(self.steps)
        self.failure_reason = [""] * len(self.steps)
        self.index = 0
        self._begin(now)

    def retry(self, now: float) -> None:
        if self.current is None:
            return
        self.statuses[self.index] = StepStatus.TESTING
        self.attempts[self.index] += 1
        self.failure_reason[self.index] = ""
        self._begin(now)

    def skip(self, now: float) -> None:
        """Mark the current step as not passed and move on."""
        if self.current is None:
            return
        self.statuses[self.index] = StepStatus.SKIPPED
        self._advance(now)

    def _begin(self, now: float) -> None:
        self._started_at = now
        self._passed_at = None
        if self.current is not None:
            self.statuses[self.index] = StepStatus.TESTING
            self.attempts[self.index] = max(1, self.attempts[self.index])

    def _advance(self, now: float) -> None:
        self._passed_at = None
        self.index += 1
        if self.index < len(self.steps):
            self._begin(now)
        else:
            self._started_at = None

    # ---------------------------------------------------------------- update
    def update(self, now: float, active: set[str] | frozenset[str],
               events: set[str] | frozenset[str]) -> None:
        """Feed one frame of recognition results.

        ``active``: gestures currently engaged (held pedals).
        ``events``: one-shot gestures that fired this frame.
        """
        self.last_seen = frozenset(active) | frozenset(events)
        if self.current is None:
            return
        if self._passed_at is not None:
            if now - self._passed_at >= PASS_DISPLAY_S:
                self._advance(now)
            return
        if self.statuses[self.index] is not StepStatus.TESTING:
            return
        step = self.current
        # each pedal is tested on its own: the step fails if the other pedal engages
        # while it runs
        if step.kind == "held":
            others = (set(PEDAL_GESTURES) - {step.gesture}) if step.gesture in PEDAL_GESTURES \
                else set(PEDAL_GESTURES)
            clashing = sorted(set(active) & others)
            if clashing:
                names = " and ".join(g.capitalize() for g in clashing)
                self.failure_reason[self.index] = (
                    f"{names} engaged during the {step.title} test. Keep the other hand still "
                    "and try again.")
                self.statuses[self.index] = StepStatus.FAILED
                return
        # held gestures pass while engaged; one-shot gestures pass only on their event
        seen = step.gesture in (events if step.kind == "event" else active)
        if seen:
            self.statuses[self.index] = StepStatus.PASSED
            self._passed_at = now
            return
        if self._started_at is not None and now - self._started_at >= self.timeout_s:
            self.statuses[self.index] = StepStatus.FAILED
            self.failure_reason[self.index] = (
                "Not detected in time. Check the diagnostic panel for the reason.")

    # ------------------------------------------------------------- feedback
    def feedback(self, now: float) -> str:
        """Short message for the banner: passed / failed / testing."""
        if self.current is None:
            return "passed" if self.failed_count == 0 else "finished"
        status = self.statuses[self.index]
        if status is StepStatus.PASSED:
            return "passed"
        if status is StepStatus.FAILED:
            return "failed"
        return "testing"
