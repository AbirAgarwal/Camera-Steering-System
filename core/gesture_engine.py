"""Gesture recognition.

Independent of the camera and of the UI: it takes classified hands and a clock
and returns what the user is asking for.

Gestures and default bindings
-----------------------------
accelerate  right hand open, raised above the wheel line   (continuous, 0..1)
brake       left hand open, raised above the wheel line    (continuous, 0..1)
pause       both open palms raised together                (one-shot event)
resume      thumbs-up with either hand                     (one-shot event)
recalibrate both hands closed into fists, held             (one-shot event)

Which hand does what
--------------------
Accelerate is decided by the hand passed as ``right`` and brake only by the hand
passed as ``left``. Callers must supply anatomical identity (see
core/hand_identity.py); this engine never guesses a side from screen position.

Safety rules
------------
* Accelerate and brake are mutually exclusive. A pedal can only become active
  while the other is inactive. If both hands are raised by similar amounts the
  input is ambiguous and both pedals stay neutral.
* Every gesture must be held for its activation delay before it takes effect.
* A pedal stays engaged until its hand drops below a hysteresis floor, so a hand
  hovering near the threshold does not flicker between on and off.
* Discrete events fire once per gesture and must be released before they can
  fire again, with a short cooldown, so a held pose never toggles repeatedly.
* Conflicts are resolved in favour of the safer action: pause, resume and
  recalibration suppress the pedals, and a fist on the right hand is not an
  acceleration (it is neutral).
* Lowering a hand or opening a fist releases a pedal immediately (down to the
  hysteresis floor); only engaging a gesture waits for the delay.
* Every gesture that is not active reports a reason (``GestureFrame.reasons``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from core.landmarks import FINGERS, MIDDLE_MCP, THUMB_IP, THUMB_TIP, WRIST, Hand
from utils.mathx import clamp

ACCELERATE = "accelerate"
BRAKE = "brake"
PAUSE = "pause"
RESUME = "resume"
RECALIBRATE = "recalibrate"
GESTURE_NAMES = (ACCELERATE, BRAKE, PAUSE, RESUME, RECALIBRATE)
DISCRETE_GESTURES = (PAUSE, RESUME, RECALIBRATE)
PEDALS = (ACCELERATE, BRAKE)

GESTURE_LABELS = {
    ACCELERATE: "Accelerate (right hand up)",
    BRAKE: "Brake (left hand up)",
    PAUSE: "Pause (both palms up)",
    RESUME: "Resume (thumbs up)",
    RECALIBRATE: "Recalibrate (both fists)",
}

# Fractions of frame height (hand raised above the neutral wrist height).
BASE_ENGAGE_FRACTION = 0.06
MIN_ENGAGE_FRACTION = 0.02
MAX_ENGAGE_FRACTION = 0.25
FULL_PEDAL_FRACTION = 0.25
PAUSE_RAISE_FRACTION = 0.10
DISCRETE_COOLDOWN_S = 1.0
PEDAL_RELEASE_RATIO = 0.5    # active pedal releases below this share of its engage height
AMBIGUITY_RATIO = 0.5        # both pedals raised: weaker/stronger >= this -> ambiguous

FIST_MAX_FINGERS = 0
OPEN_MIN_FINGERS = 3


@dataclass(frozen=True)
class HandPose:
    fingers_up: int      # extended fingers among index, middle, ring, pinky (0..4)
    thumb_extended: bool
    thumb_up: bool       # thumb extended and pointing up, other fingers folded

    @property
    def is_fist(self) -> bool:
        return self.fingers_up <= FIST_MAX_FINGERS and not self.thumb_up

    @property
    def is_open(self) -> bool:
        return self.fingers_up >= OPEN_MIN_FINGERS

    @property
    def label(self) -> str:
        if self.thumb_up:
            return "thumbs up"
        if self.is_fist:
            return "fist"
        if self.is_open:
            return f"open ({self.fingers_up}/4 fingers)"
        return f"partly open ({self.fingers_up}/4 fingers)"


def _dist(hand: Hand, a: int, b: int, aspect: float) -> float:
    pa, pb = hand.points[a], hand.points[b]
    return math.hypot((pa[0] - pb[0]) * aspect, pa[1] - pb[1])


def analyze_pose(hand: Hand, aspect: float = 1.0) -> HandPose:
    """Classify finger extension from landmark geometry.

    A finger counts as extended when its tip is clearly farther from the wrist
    than its middle joint. This works for any hand orientation.
    """
    fingers_up = 0
    for mcp, pip, _dip, tip in FINGERS:
        if _dist(hand, tip, WRIST, aspect) > _dist(hand, pip, WRIST, aspect) * 1.1:
            fingers_up += 1
    thumb_extended = _dist(hand, THUMB_TIP, WRIST, aspect) > _dist(hand, THUMB_IP, WRIST, aspect) * 1.15
    hand_size = max(_dist(hand, MIDDLE_MCP, WRIST, aspect), 1e-6)
    tip_above = (hand.points[WRIST, 1] - hand.points[THUMB_TIP, 1]) > 0.5 * hand_size
    thumb_up = thumb_extended and tip_above and fingers_up == 0
    return HandPose(fingers_up=fingers_up, thumb_extended=thumb_extended, thumb_up=thumb_up)


@dataclass
class GestureFrame:
    throttle: float = 0.0
    brake: float = 0.0
    pedal_active: bool = False         # either pedal engaged
    events: list[str] = field(default_factory=list)   # one-shot events this frame
    active: set[str] = field(default_factory=set)     # gestures engaged now
    recognised: set[str] = field(default_factory=set) # gestures currently visible
    progress: dict[str, float] = field(default_factory=dict)  # hold progress 0..1
    reasons: dict[str, str] = field(default_factory=dict)     # why a gesture is not active
    raise_fraction: dict[str, float | None] = field(default_factory=dict)  # "left"/"right"
    ambiguous: bool = False            # both pedals raised by similar amounts
    # live diagnostics: the values the decision was made from (never used by control)
    engage: dict[str, float] = field(default_factory=dict)        # threshold per pedal
    candidate: dict[str, bool] = field(default_factory=dict)      # pedal may run this frame
    winner: str | None = None                                     # pedal chosen this frame
    hold_elapsed: dict[str, float] = field(default_factory=dict)  # seconds held so far
    delay: dict[str, float] = field(default_factory=dict)         # activation delay per gesture


class _Hold:
    """Tracks how long a condition has been continuously true."""

    def __init__(self) -> None:
        self.since: float | None = None

    def update(self, condition: bool, now: float, delay: float) -> tuple[bool, float]:
        if not condition:
            self.since = None
            return False, 0.0
        if self.since is None:
            self.since = now
        elapsed = now - self.since
        if delay <= 0:
            return True, 1.0
        return elapsed >= delay, min(1.0, elapsed / delay)

    def reset(self) -> None:
        self.since = None


class GestureEngine:
    def __init__(self, gestures: dict | None = None, sensitivity: float = 1.0,
                 neutral_y: float = 0.5, pedal_engage: dict | None = None) -> None:
        self._gestures: dict = {}
        self._sensitivity = 1.0
        self._neutral_y = 0.5
        self._pedal_engage: dict[str, float] = {}
        self._holds = {name: _Hold() for name in GESTURE_NAMES}
        self._fired = {name: False for name in GESTURE_NAMES}
        self._last_event_time = {name: -math.inf for name in DISCRETE_GESTURES}
        self._active = {name: False for name in PEDALS}
        self.configure(gestures or {}, sensitivity, neutral_y, pedal_engage)

    def configure(self, gestures: dict, sensitivity: float, neutral_y: float,
                  pedal_engage: dict | None = None) -> None:
        """``pedal_engage`` holds personal engage heights (fractions of frame height)
        from the pedal calibration; missing entries use the default."""
        self._gestures = gestures
        self._sensitivity = clamp(sensitivity, 0.5, 2.0)
        self._neutral_y = neutral_y
        self._pedal_engage = {k: float(v) for k, v in (pedal_engage or {}).items()
                              if k in PEDALS and v is not None}

    def set_neutral_y(self, neutral_y: float) -> None:
        self._neutral_y = neutral_y

    def set_pedal_engage(self, pedal_engage: dict | None) -> None:
        self._pedal_engage = {k: float(v) for k, v in (pedal_engage or {}).items()
                              if k in PEDALS and v is not None}

    def reset(self) -> None:
        for hold in self._holds.values():
            hold.reset()
        for name in GESTURE_NAMES:
            self._fired[name] = False
        for name in PEDALS:
            self._active[name] = False

    def _enabled(self, name: str) -> bool:
        return bool(self._gestures.get(name, {}).get("enabled", True))

    def _delay(self, name: str) -> float:
        return float(self._gestures.get(name, {}).get("delay", 0.25))

    def engage_fraction(self, name: str) -> float:
        """The raise (fraction of frame height) that starts a pedal."""
        base = self._pedal_engage.get(name, BASE_ENGAGE_FRACTION)
        return clamp(base / self._sensitivity, MIN_ENGAGE_FRACTION, MAX_ENGAGE_FRACTION)

    def _tick(self, name: str, condition: bool, now: float) -> tuple[bool, float]:
        if not self._enabled(name):
            self._holds[name].reset()
            self._fired[name] = False
            return False, 0.0
        if not condition:
            self._fired[name] = False
        return self._holds[name].update(condition, now, self._delay(name))

    def _pedal_candidate(self, name: str, raise_value: float | None, engage: float) -> bool:
        """A pedal is a candidate when its hand is above the engage height, or, once
        active, above the lower hysteresis floor."""
        if raise_value is None:
            return False
        floor = engage * PEDAL_RELEASE_RATIO if self._active[name] else engage
        return raise_value >= floor

    def update(self, left: Hand | None, right: Hand | None, now: float,
               aspect: float = 1.0,
               reference_y: tuple[float, float] | None = None,
               visible: tuple = ()) -> GestureFrame:
        """Recognise gestures for one frame.

        ``left`` and ``right`` are the anatomical hands (see core/hand_identity).
        ``reference_y`` is where the (left, right) wrists are expected to sit on
        the wheel for the current steering angle (see CalibrationData.expected_hand_y).
        A hand counts as raised when it is above that expected height.
        """
        frame = GestureFrame()
        lp = analyze_pose(left, aspect) if left is not None else None
        rp = analyze_pose(right, aspect) if right is not None else None
        pause_raise = PAUSE_RAISE_FRACTION / self._sensitivity
        ref_l, ref_r = reference_y if reference_y is not None else (self._neutral_y, self._neutral_y)
        raise_l = (ref_l - left.wrist_xy[1]) if left is not None else None
        raise_r = (ref_r - right.wrist_xy[1]) if right is not None else None
        frame.raise_fraction = {"left": raise_l, "right": raise_r}
        engage_a = self.engage_fraction(ACCELERATE)
        engage_b = self.engage_fraction(BRAKE)

        pause_c = (lp is not None and rp is not None and lp.is_open and rp.is_open
                   and raise_l is not None and raise_r is not None
                   and raise_l >= pause_raise and raise_r >= pause_raise)
        recal_c = (lp is not None and rp is not None and lp.is_fist and rp.is_fist)
        resume_c = ((lp is not None and lp.thumb_up) or (rp is not None and rp.thumb_up))
        # Pause and resume are whole-scene poses. They also count when the identity
        # tracker could not tell the two palms apart (they are close together), so
        # ``visible`` holds every hand in view. Pedals never use these: they stay
        # on the identified hands only.
        if visible:
            if self._two_palms_raised(visible, aspect, ref_l, ref_r, pause_raise):
                pause_c = True
            if any(analyze_pose(h, aspect).thumb_up for h in visible):
                resume_c = True
        suppress_pedals = pause_c or recal_c or resume_c

        # which pedal may run -------------------------------------------------
        if suppress_pedals:
            a_cand = b_cand = False
        else:
            a_cand = (rp is not None and not rp.is_fist
                      and self._pedal_candidate(ACCELERATE, raise_r, engage_a))
            b_cand = self._pedal_candidate(BRAKE, raise_l, engage_b)

        winner: str | None = None
        if a_cand and b_cand:
            if self._active[ACCELERATE]:
                winner = ACCELERATE              # a running pedal keeps control
            elif self._active[BRAKE]:
                winner = BRAKE
            else:
                na = raise_r / engage_a
                nb = raise_l / engage_b
                hi, lo = max(na, nb), min(na, nb)
                if hi > 0 and lo / hi >= AMBIGUITY_RATIO:
                    frame.ambiguous = True       # both hands raised: neither pedal
                else:
                    winner = ACCELERATE if na > nb else BRAKE
        elif a_cand:
            winner = ACCELERATE
        elif b_cand:
            winner = BRAKE

        # reasons for pedals that are not going to run -------------------------
        if suppress_pedals:
            reason = "pause, resume or recalibrate pose"
            frame.reasons[ACCELERATE] = reason
            frame.reasons[BRAKE] = reason
        else:
            frame.reasons[ACCELERATE] = self._pedal_reason(
                ACCELERATE, rp is not None, rp is not None and rp.is_fist, raise_r, engage_a,
                winner, frame.ambiguous, "right", "left")
            frame.reasons[BRAKE] = self._pedal_reason(
                BRAKE, lp is not None, False, raise_l, engage_b,
                winner, frame.ambiguous, "left", "right")

        frame.engage = {ACCELERATE: engage_a, BRAKE: engage_b}
        frame.candidate = {ACCELERATE: a_cand, BRAKE: b_cand}
        frame.winner = winner

        # continuous pedals ---------------------------------------------------
        acc_on, acc_prog = self._tick(ACCELERATE, winner == ACCELERATE, now)
        brk_on, brk_prog = self._tick(BRAKE, winner == BRAKE, now)
        for name in (ACCELERATE, BRAKE):
            since = self._holds[name].since
            frame.hold_elapsed[name] = (now - since) if since is not None else 0.0
            frame.delay[name] = self._delay(name)
        self._active[ACCELERATE] = acc_on and self._enabled(ACCELERATE)
        self._active[BRAKE] = brk_on and self._enabled(BRAKE)

        if winner == ACCELERATE and self._enabled(ACCELERATE):
            frame.recognised.add(ACCELERATE)
        if winner == BRAKE and self._enabled(BRAKE):
            frame.recognised.add(BRAKE)

        if acc_on:
            frame.active.add(ACCELERATE)
            frame.throttle = self._pedal_amount(raise_r, engage_a * PEDAL_RELEASE_RATIO)
        if brk_on:
            frame.active.add(BRAKE)
            frame.brake = self._pedal_amount(raise_l, engage_b * PEDAL_RELEASE_RATIO)
        frame.pedal_active = frame.throttle > 0 or frame.brake > 0
        frame.progress[ACCELERATE] = acc_prog
        frame.progress[BRAKE] = brk_prog

        # discrete events -----------------------------------------------------
        recognised_discrete = {PAUSE: pause_c, RESUME: resume_c, RECALIBRATE: recal_c}
        for name, condition in recognised_discrete.items():
            if condition and self._enabled(name):
                frame.recognised.add(name)
        for name, condition in ((PAUSE, pause_c), (RESUME, resume_c), (RECALIBRATE, recal_c)):
            satisfied, prog = self._tick(name, condition, now)
            frame.progress[name] = prog
            if satisfied:
                frame.active.add(name)
                if (not self._fired[name]
                        and now - self._last_event_time[name] >= DISCRETE_COOLDOWN_S):
                    self._fired[name] = True
                    self._last_event_time[name] = now
                    frame.events.append(name)
        return frame

    @staticmethod
    def _two_palms_raised(visible: tuple, aspect: float, ref_l: float, ref_r: float,
                          pause_raise: float) -> bool:
        """Two open palms, each raised by ``pause_raise`` above the lower expected
        height (the stricter of the two sides, since their side is unknown here)."""
        ref = min(ref_l, ref_r)
        raised = sum(1 for hand in visible
                     if analyze_pose(hand, aspect).is_open
                     and ref - hand.wrist_xy[1] >= pause_raise)
        return raised >= 2

    def _pedal_reason(self, name: str, visible: bool, blocked_by_fist: bool,
                      raise_value: float | None, engage: float, winner: str | None,
                      ambiguous: bool, own_side: str, other_side: str) -> str:
        """Plain-language reason a pedal is not running ("" when it is running)."""
        if self._active[name] and winner == name:
            return ""
        if not self._enabled(name):
            return "gesture disabled in settings"
        if not visible or raise_value is None:
            return f"{own_side} hand not visible"
        if blocked_by_fist:
            return "right fist is not an acceleration gesture"
        if raise_value < engage:
            return f"{own_side} hand {raise_value:.2f} is below the {engage:.2f} engage height"
        if ambiguous:
            return "both hands raised by similar amounts - ambiguous, neutral"
        if winner is not None and winner != name:
            other = "brake" if name == ACCELERATE else "accelerate"
            return f"{other} is the dominant pedal"
        return "held for the activation delay"

    @staticmethod
    def _pedal_amount(raise_fraction: float, floor: float) -> float:
        span = FULL_PEDAL_FRACTION - floor
        if span <= 0:
            return 1.0
        return clamp((raise_fraction - floor) / span, 0.0, 1.0)
