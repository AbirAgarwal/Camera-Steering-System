"""Tracking pipeline: the thread that turns camera frames into controls.

Flow per frame:  frame -> hand detection -> left/right assignment
                 -> calibration wizard (when active)
                 -> gesture engine (pedals, one-shot events)
                 -> steering (angle, calibration, smoothing, dead zone)
                 -> published TrackingSnapshot

The UI only reads snapshots, so it never blocks on the camera or MediaPipe.
One-shot gesture events (pause, resume, recalibrate) go through a queue so
none is lost between UI frames.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from config.settings import Settings
from core.calibration import CalibrationData, CalibrationWizard
from core.camera import CONNECTED
from core.controls import ControlFrame, NEUTRAL
from core.gesture_engine import ACCELERATE, BRAKE, GestureEngine, analyze_pose
from core.hand_identity import HandIdentityTracker, LEFT, RIGHT, SOURCE_UNIDENTIFIED
from core.landmarks import Hand
from core.pedal_calibration import Observation, PedalCalibration, PedalWizard
from core.steering import SteeringProcessor, wheel_angle_deg
from utils.mathx import clamp

log = logging.getLogger(__name__)

HAND_LOSS_TIMEOUT_S = 0.5    # no hands for this long -> controls released
# While a pedal hand is a candidate or running, the wheel angle and the reference
# heights are held, so a raised hand cannot steer the car or move the reference
# that the other hand is judged against. A candidate that never becomes active
# for this long is not a pedal (for example a wrong reference at start-up), so the
# reference re-synchronises rather than locking.
REFERENCE_RESYNC_S = 3.0
# A hand this far (frame heights) above where it is expected on the wheel is on its
# way up to a pedal. The palm line already moves during the rise, before the pedal
# is recognised, so the steering is held from here rather than from recognition.
# Below this the wheel is steered normally; only a clear raise counts.
APPROACH_FRACTION = 0.02
# Calibration interpolates between the three recorded wheel angles, so a hand at rest
# can sit this far above its expected height without being raised. Only a raise
# beyond this dead band is taken out of the palm line.
RAISE_DEAD_BAND = 0.02
STEER_GRACE_S = 0.3          # one hand briefly lost -> steering holds this long
MAX_DT_S = 0.2


@dataclass(frozen=True)
class HandDiagnostic:
    """What the pipeline knows about one visible hand this frame."""
    side: str                       # "left" / "right" / "unidentified"
    source: str                     # how the side was decided (see core.hand_identity)
    palm_xy: tuple                  # normalised 0..1, mirrored picture
    wrist_xy: tuple
    pose: str                       # human-readable pose
    raise_fraction: float | None    # raise above the expected wheel height
    detector_score: float           # MediaPipe hand-detection confidence (not gesture)
    recognised: tuple = ()          # gestures this hand produced this frame
    reason: str = ""                # why its pedal is not running ("" when running)
    expected_y: float | None = None # wrist height the wheel angle predicts for this side


@dataclass(frozen=True)
class TrackingSnapshot:
    status: str = "idle"          # idle|camera_missing|no_hands|one_hand|tracking|
                                  # needs_calibration|calibrating|error
    message: str = "Starting..."
    hands_visible: int = 0
    both_hands: bool = False
    tracking_ok: bool = False
    raw_angle_deg: float | None = None
    steering: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    active_gestures: tuple = ()
    recognised_gestures: tuple = ()
    gesture_progress: dict = field(default_factory=dict)
    calibration_step: str = ""
    calibration_message: str = ""
    calibration_progress: float = 0.0
    calibration_failed: bool = False
    fps: float = 0.0
    frame_id: int = 0
    preview: np.ndarray | None = None
    hand_points: tuple = ()
    hand_scores: tuple = ()      # per visible hand: detector confidence 0..1
    hand_diag: tuple = ()        # HandDiagnostic per visible hand
    pedal_ambiguous: bool = False
    pedal: dict = field(default_factory=dict)   # pedal calibration progress, when running
    live: dict = field(default_factory=dict)    # live diagnostic values (see _live_values)

    @property
    def controls(self) -> ControlFrame:
        if not self.tracking_ok:
            return NEUTRAL
        return ControlFrame(steering=self.steering, throttle=self.throttle,
                            brake=self.brake, tracking_ok=True)


def _on_wheel(hand: Hand, raise_value: float | None) -> tuple[float, float]:
    """The palm grip point of ``hand`` with the part of its raise beyond the dead
    band removed, so a hand resting on the wheel is never moved."""
    x, y = hand.palm_xy
    if raise_value is not None and raise_value > RAISE_DEAD_BAND:
        y += raise_value - RAISE_DEAD_BAND
    return x, y


class TrackingPipeline:
    def __init__(self, capture, detector, settings: Settings,
                 calibration: CalibrationData | None = None,
                 on_calibrated: Callable[[CalibrationData], None] | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 pedal_calibration: PedalCalibration | None = None,
                 on_pedal_calibrated: Callable[[PedalCalibration], None] | None = None) -> None:
        self._capture = capture
        self._detector = detector
        self._clock = clock
        self._on_calibrated = on_calibrated
        self._on_pedal_calibrated = on_pedal_calibrated
        self._lock = threading.RLock()
        self._events: "queue.Queue[str]" = queue.Queue()
        self._steer = SteeringProcessor()
        self._gestures = GestureEngine()
        self._tracker = HandIdentityTracker()
        self._pedal_calibration: PedalCalibration | None = pedal_calibration
        self._pedal_wizard: PedalWizard | None = None
        self._calibration: CalibrationData | None = None
        self._wizard: CalibrationWizard | None = None
        self._snapshot = TrackingSnapshot()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._camera_ready = True
        self._last_step: float | None = None
        self._last_any_hand = -1e9
        self._last_both_hands = -1e9
        self._aspect = 4.0 / 3.0
        self._reference_angle: float | None = None   # set from the first two-hand frame
        self._candidate_since: float | None = None
        # The wheel angle at which a raise began. While any hand is raised the raise is
        # measured against this, not the live reference: measuring against the live
        # reference feeds the raised palm back into the angle, and the angle can slide.
        self._raise_pin: float | None = None
        self._raise_side: str | None = None      # the hand that began the raise
        self._approach_since: float | None = None
        self._show_preview = True
        self._preview_forced = False
        self._step_times: deque[float] = deque(maxlen=120)
        self._detector_errors = 0
        self._last_error_log = -1e9
        self.apply_settings(settings)
        self.set_calibration(calibration)

    # ------------------------------------------------------------ configuration
    def apply_settings(self, settings: Settings) -> None:
        with self._lock:
            self._show_preview = settings.camera_preview
            self._steer.configure(self._calibration, settings.steering_sensitivity,
                                  settings.steering_smoothing, settings.dead_zone)
            self._gestures.configure(settings.gestures, settings.gesture_sensitivity,
                                     self._neutral_y(), self._pedal_engage_map())

    def _pedal_engage_map(self) -> dict:
        return self._pedal_calibration.engage_map() if self._pedal_calibration else {}

    def set_pedal_calibration(self, calibration: PedalCalibration | None) -> None:
        with self._lock:
            self._pedal_calibration = calibration
            self._gestures.set_pedal_engage(self._pedal_engage_map())

    @property
    def pedal_calibration(self) -> PedalCalibration | None:
        with self._lock:
            return self._pedal_calibration

    def begin_pedal_calibration(self) -> None:
        with self._lock:
            self._pedal_wizard = PedalWizard()
            self._steer.reset()
            self._gestures.reset()

    def cancel_pedal_calibration(self) -> None:
        with self._lock:
            self._pedal_wizard = None

    @property
    def pedal_wizard(self) -> PedalWizard | None:
        with self._lock:
            return self._pedal_wizard

    def force_preview(self, enabled: bool) -> None:
        """Publish camera frames even when the preview setting is off. Used by
        screens that must show the camera (the gesture test)."""
        with self._lock:
            self._preview_forced = bool(enabled)

    def set_calibration(self, calibration: CalibrationData | None) -> None:
        with self._lock:
            self._calibration = calibration
            self._steer.configure(calibration, self._steer.sensitivity,
                                  self._steer.smoothing, self._steer.dead_zone)
            self._steer.reset()
            self._gestures.set_neutral_y(self._neutral_y())
            self._reference_angle = None    # re-taken from the next two-hand frame

    def _neutral_y(self) -> float:
        return self._calibration.neutral_wrist_y if self._calibration else 0.5

    def begin_calibration(self) -> None:
        with self._lock:
            self._wizard = CalibrationWizard()
            self._steer.reset()

    def cancel_calibration(self) -> None:
        with self._lock:
            self._wizard = None

    @property
    def calibration(self) -> CalibrationData | None:
        with self._lock:
            return self._calibration

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._capture.start()
        self._thread = threading.Thread(target=self.run, name="tracking", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._capture.stop()
        try:
            self._detector.close()
        except Exception:  # pragma: no cover
            log.debug("Detector close failed", exc_info=True)
        with self._lock:
            self._snapshot = replace(TrackingSnapshot(status="idle", message="Stopped"))

    def snapshot(self) -> TrackingSnapshot:
        with self._lock:
            return self._snapshot

    @property
    def camera_status(self) -> str:
        return self._capture.status

    @property
    def camera_message(self) -> str:
        return self._capture.message

    def pop_events(self) -> list[str]:
        events: list[str] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                return events

    # --------------------------------------------------------------- main loop
    def run(self) -> None:
        last_id = -1
        while not self._stop_event.is_set():
            try:
                frame, frame_id = self._capture.latest()
                with self._lock:
                    self._camera_ready = self._capture.status == CONNECTED
                    camera_message = self._capture.message
                now = self._clock()
                if frame is None or frame_id == last_id:
                    if self._last_step is None or now - self._last_step > HAND_LOSS_TIMEOUT_S / 2:
                        self._idle_step(now, camera_message)
                    self._stop_event.wait(0.004)
                    continue
                last_id = frame_id
                hands = self._detect(frame, now)
                self.step(frame, hands, now, frame_id=frame_id, camera_message=camera_message)
            except Exception as exc:  # keep the loop alive; controls are released below
                log.exception("Tracking loop error")
                with self._lock:
                    self._snapshot = replace(TrackingSnapshot(status="error",
                                                              message=f"Tracking error: {exc}"))
                self._stop_event.wait(0.2)

    def _detect(self, frame: np.ndarray, now: float) -> list[Hand]:
        try:
            hands = self._detector.detect(frame, now)
            self._detector_errors = 0
            return hands
        except Exception as exc:
            self._detector_errors += 1
            if now - self._last_error_log > 5.0:
                log.error("Hand detection failed (%d in a row): %s", self._detector_errors, exc)
                self._last_error_log = now
            return []

    def _idle_step(self, now: float, camera_message: str) -> None:
        self.step(None, [], now, camera_message=camera_message)

    # -------------------------------------------------------------- core logic
    def step(self, frame: np.ndarray | None, hands: list[Hand], now: float, *,
             frame_id: int = 0, camera_message: str = "") -> TrackingSnapshot:
        with self._lock:
            return self._step_locked(frame, hands, now, frame_id, camera_message)

    def _step_locked(self, frame, hands, now, frame_id, camera_message) -> TrackingSnapshot:
        if frame is not None:
            self._aspect = frame.shape[1] / frame.shape[0]
        dt = 0.0 if self._last_step is None else clamp(now - self._last_step, 0.0, MAX_DT_S)
        self._last_step = now
        self._step_times.append(now)
        fps = self._fps(now)

        assignment = self._tracker.assign(hands, now, self._aspect)
        left, right = assignment.left, assignment.right
        both = left is not None and right is not None
        if hands:
            self._last_any_hand = now
        if both:
            self._last_both_hands = now
        raw = wheel_angle_deg(left.palm_xy, right.palm_xy, self._aspect) if both else None
        hand_ys = (left.wrist_xy[1], right.wrist_xy[1]) if both else None
        show = self._show_preview or self._preview_forced
        preview = frame if (frame is not None and show) else None
        hand_points = tuple(h.points for h in hands)
        hand_scores = tuple(float(h.score) for h in hands)
        if self._reference_angle is None and both and raw is not None:
            # first two-handed frame: the wheel as it is now is the reference, so a
            # hand that is already on the wheel cannot look raised from a stale 0 deg
            self._reference_angle = raw
        raise_by_side = self._raise_by_side(left, right)
        if both and self._has_per_hand_heights():
            # A raised palm moves the palm line without moving the wheel. Measure each
            # raised palm at its expected wheel height, so raising a hand to pedal does
            # not turn the steering or move the reference. A hand below its expected
            # height is left alone: only a raise is removed.
            rising = {side: v for side, v in raise_by_side.items()
                      if v is not None and v > APPROACH_FRACTION}
            if rising:
                if self._raise_pin is None:
                    self._raise_pin = self._reference_value()
                    self._raise_side = max(rising, key=rising.get)
                raises = self._raise_by_side_at(left, right, self._raise_pin)
                # Only the hand that began the raise is compensated. The other hand
                # may be turning the wheel, and a turn must not look like a raise.
                other = RIGHT if self._raise_side == LEFT else LEFT
                raises = {**raises, other: None}
            else:
                self._raise_pin = None
                self._raise_side = None
                raises = raise_by_side
            raw = wheel_angle_deg(_on_wheel(left, raises[LEFT]),
                                  _on_wheel(right, raises[RIGHT]), self._aspect)
        else:
            self._raise_pin = None
            self._raise_side = None
        common = dict(hands_visible=len(hands), both_hands=both, raw_angle_deg=raw,
                      fps=fps, frame_id=frame_id, preview=preview, hand_points=hand_points,
                      hand_scores=hand_scores,
                      hand_diag=self._hand_diagnostics(hands, assignment, raise_by_side))

        # calibration takes over the controls while it runs
        if self._wizard is not None:
            self._wizard.update(raw, hand_ys, now)
            wiz = self._wizard
            if wiz.done and wiz.result is not None:
                self._calibration = wiz.result
                self._wizard = None
                self._steer.configure(wiz.result, self._steer.sensitivity,
                                      self._steer.smoothing, self._steer.dead_zone)
                self._steer.reset()
                self._gestures.set_neutral_y(wiz.result.neutral_wrist_y)
                if self._on_calibrated is not None:
                    try:
                        self._on_calibrated(wiz.result)
                    except Exception:
                        log.exception("Saving calibration failed")
            self._snapshot = TrackingSnapshot(
                status="calibrating", message=wiz.message, tracking_ok=False,
                calibration_step=wiz.step, calibration_message=wiz.message,
                calibration_progress=wiz.progress, calibration_failed=wiz.failed,
                **common)
            return self._snapshot

        # pedal calibration takes over the pedals (controls stay neutral) while it runs
        if self._pedal_wizard is not None:
            pw = self._pedal_wizard
            pw.update(Observation(now=now, raise_by_side=raise_by_side,
                                  source_by_side=dict(assignment.sources)))
            if pw.done and pw.result() is not None:
                result = pw.result()
                self._pedal_calibration = result
                self._pedal_wizard = None
                self._gestures.set_pedal_engage(self._pedal_engage_map())
                self._gestures.reset()
                if self._on_pedal_calibrated is not None:
                    try:
                        self._on_pedal_calibrated(result)
                    except Exception:
                        log.exception("Saving pedal calibration failed")
            self._snapshot = TrackingSnapshot(
                status="pedal_calibrating", message=pw.message, tracking_ok=False,
                pedal=self._pedal_status(pw), **common)
            return self._snapshot

        if not self._camera_ready:
            self._gestures.reset()
            self._steer.reset()
            self._snapshot = TrackingSnapshot(status="camera_missing",
                                              message=camera_message or "Camera unavailable",
                                              **common)
            return self._snapshot

        hands_recent = (now - self._last_any_hand) <= HAND_LOSS_TIMEOUT_S
        if not hands_recent:
            self._gestures.reset()
            self._steer.reset()
            self._snapshot = TrackingSnapshot(
                status="no_hands", message="No hands detected - controls released.", **common)
            return self._snapshot

        reference = (self._calibration.expected_hand_y(self._reference_value())
                     if self._calibration is not None else None)
        gf = self._gestures.update(left, right, now, self._aspect, reference_y=reference,
                                   visible=tuple(hands))
        live = self._live_values(gf, raw, self._expected_heights())
        common = {**common,
                  "hand_diag": self._hand_diagnostics(hands, assignment, raise_by_side, gf),
                  "pedal_ambiguous": gf.ambiguous}
        for event in gf.events:
            self._events.put(event)
        # A pedal hand (candidate or running) moves the wheel
        # angle without the wheel moving, so the angle and the reference are held
        # while one is present. A candidate that stays unconfirmed for longer than
        # REFERENCE_RESYNC_S is not a pedal: the reference is then allowed to update.
        # Only a calibration with per-hand heights can tell a raised hand from a turned
        # wheel. Without them, a turn looks like a pedal gesture, so only a running
        # pedal holds the wheel then.
        per_hand = (self._calibration is not None and self._calibration.left_hand_y is not None
                    and self._calibration.right_hand_y is not None)
        pedal_candidate = per_hand and any(gf.candidate.values())
        # How long a pedal has been waiting to activate. The reference is held only
        # for that wait, so the raised hand cannot move it. Past REFERENCE_RESYNC_S it
        # re-synchronises: a candidate that never activates is not a pedal.
        unconfirmed = pedal_candidate and not gf.pedal_active
        if unconfirmed:
            if self._candidate_since is None:
                self._candidate_since = now
        else:
            self._candidate_since = None
        # A hand rising towards a pedal (not yet a candidate) also holds the wheel. It
        # times out like a candidate, so a hand resting high cannot freeze steering.
        approaching = per_hand and any(v is not None and v >= APPROACH_FRACTION
                                       for v in raise_by_side.values())
        approach = bool(approaching and not pedal_candidate and not gf.pedal_active)
        if approach:
            if self._approach_since is None:
                self._approach_since = now
        else:
            self._approach_since = None
        approach_busy = approach and now - self._approach_since <= REFERENCE_RESYNC_S
        # The approach holds the steering output only. The reference keeps following
        # the wheel while a hand rises: freezing it there would let a turn made during
        # the rise read as a raised hand (a false brake that then froze the reference).
        # While a pedal hand is up, the palm line cannot read the wheel angle (one hand
        # is off the wheel), so the steering holds its last stable value. The reference
        # still follows the wheel while a pedal runs, so a turn does not look like a
        # raised hand to the brake. A pedal that never activates, and an approach, hold
        # for at most REFERENCE_RESYNC_S, so a resting hand cannot freeze the wheel.
        resync = (self._candidate_since is not None
                  and now - self._candidate_since > REFERENCE_RESYNC_S)
        unconfirmed_busy = unconfirmed and not resync
        reference_hold = unconfirmed_busy
        steer_held = gf.pedal_active or unconfirmed_busy or approach_busy
        live["reference_updated"] = bool(both and raw is not None and not reference_hold)
        live["steering_held"] = bool(both and steer_held)
        live["approaching"] = bool(approach_busy)
        if live["reference_updated"]:
            self._reference_angle = raw
        common = {**common, "live": live}

        if self._calibration is None:
            self._steer.reset()
            self._snapshot = TrackingSnapshot(
                status="needs_calibration", tracking_ok=True,
                message="Calibrate steering before driving (Calibration screen).",
                throttle=gf.throttle, brake=gf.brake,
                active_gestures=tuple(sorted(gf.active)),
                recognised_gestures=tuple(sorted(gf.recognised)),
                gesture_progress=dict(gf.progress), **common)
            return self._snapshot

        if both:
            if steer_held:
                steering = self._steer.value          # hold the last stable angle
            else:
                steering = self._steer.update(raw, dt)
            status = "tracking"
            message = "Tracking both hands."
        else:
            if (now - self._last_both_hands) <= STEER_GRACE_S:
                steering = self._steer.value
            else:
                steering = self._steer.update(None, dt)
            status = "one_hand"
            message = "Only one hand visible - show both hands to steer."

        self._snapshot = TrackingSnapshot(
            status=status, message=message, tracking_ok=True,
            steering=steering, throttle=gf.throttle, brake=gf.brake,
            active_gestures=tuple(sorted(gf.active)),
            recognised_gestures=tuple(sorted(gf.recognised)),
            gesture_progress=dict(gf.progress), **common)
        return self._snapshot

    # ------------------------------------------------------------ diagnostics
    def _has_per_hand_heights(self) -> bool:
        return (self._calibration is not None and self._calibration.left_hand_y is not None
                and self._calibration.right_hand_y is not None)

    def _reference_value(self) -> float:
        """The wheel angle the expected heights are taken at."""
        if self._reference_angle is not None:
            return self._reference_angle
        return self._calibration.neutral_angle_deg if self._calibration is not None else 0.0

    def _expected_heights(self) -> tuple[float, float]:
        """Wrist heights (left, right) the wheel angle predicts right now. These are
        the same heights the gesture engine measures raises against."""
        reference = (self._calibration.expected_hand_y(self._reference_value())
                     if self._calibration is not None else None)
        return reference if reference is not None else (self._neutral_y(), self._neutral_y())

    def _live_values(self, gf, raw: float | None, expected: tuple[float, float]) -> dict:
        """Numbers behind one gesture decision, for the live diagnostic overlay and
        the local export. Read-only: nothing here changes control output."""
        raises = gf.raise_fraction
        return {
            "threshold_source": "saved" if self._pedal_calibration is not None else "defaults",
            "reference_angle_deg": float(self._reference_value()),
            "raw_angle_deg": None if raw is None else float(raw),
            "expected_left_y": float(expected[0]),
            "expected_right_y": float(expected[1]),
            "raise_left": raises.get("left"),
            "raise_right": raises.get("right"),
            "engage": dict(gf.engage),
            "candidate": dict(gf.candidate),
            "winner": gf.winner or "",
            "ambiguous": bool(gf.ambiguous),
            "active": sorted(gf.active),
            "recognised": sorted(gf.recognised),
            "hold_elapsed": dict(gf.hold_elapsed),
            "delay": dict(gf.delay),
            "reasons": dict(gf.reasons),
            "throttle": float(gf.throttle),
            "brake": float(gf.brake),
            "reference_updated": False,
        }

    def _raise_by_side_at(self, left: Hand | None, right: Hand | None, angle: float) -> dict:
        """Raise of each wrist above where it is expected at wheel angle ``angle``."""
        ref_l, ref_r = self._calibration.expected_hand_y(angle)
        return {
            LEFT: (ref_l - left.wrist_xy[1]) if left is not None else None,
            RIGHT: (ref_r - right.wrist_xy[1]) if right is not None else None,
        }

    def _raise_by_side(self, left: Hand | None, right: Hand | None) -> dict:
        """Raise of each wrist above where it is expected on the wheel, in frame
        heights. Same reference the gesture engine uses."""
        ref_l, ref_r = self._expected_heights()
        return {
            LEFT: (ref_l - left.wrist_xy[1]) if left is not None else None,
            RIGHT: (ref_r - right.wrist_xy[1]) if right is not None else None,
        }

    def _hand_diagnostics(self, hands: list[Hand], assignment, raise_by_side: dict,
                          gf=None) -> tuple:
        """One HandDiagnostic per visible hand: its side, how that side was decided,
        where it is, its pose and what it did. Nothing here is saved."""
        side_of: dict[int, str] = {}
        if assignment.left is not None:
            side_of[id(assignment.left)] = LEFT
        if assignment.right is not None:
            side_of[id(assignment.right)] = RIGHT
        expected = self._expected_heights()
        out = []
        for hand in hands:
            side = side_of.get(id(hand), SOURCE_UNIDENTIFIED)
            source = assignment.sources.get(side, SOURCE_UNIDENTIFIED) if side != SOURCE_UNIDENTIFIED \
                else SOURCE_UNIDENTIFIED
            recognised: tuple = ()
            reason = ""
            if side == SOURCE_UNIDENTIFIED:
                reason = "identity not established - keep both hands in view (neutral)"
            elif gf is not None:
                if side == RIGHT:
                    recognised = tuple(g for g in (ACCELERATE,) if g in gf.recognised)
                    reason = gf.reasons.get(ACCELERATE, "")
                else:
                    recognised = tuple(g for g in (BRAKE,) if g in gf.recognised)
                    reason = gf.reasons.get(BRAKE, "")
            out.append(HandDiagnostic(
                side=side, source=source,
                palm_xy=tuple(float(v) for v in hand.palm_xy),
                wrist_xy=tuple(float(v) for v in hand.wrist_xy),
                pose=analyze_pose(hand, self._aspect).label,
                raise_fraction=raise_by_side.get(side) if side in (LEFT, RIGHT) else None,
                detector_score=float(hand.score),
                recognised=recognised, reason=reason,
                expected_y=(expected[0] if side == LEFT else expected[1] if side == RIGHT else None)))
        return tuple(out)

    @staticmethod
    def _pedal_status(pw: PedalWizard) -> dict:
        return {"pedal": pw.pedal or "", "phase": pw.phase, "message": pw.message,
                "hint": pw.hint, "progress": pw.progress, "attempts": dict(pw.attempts),
                "review": pw.review, "done": pw.done}

    def _fps(self, now: float) -> float:
        while self._step_times and now - self._step_times[0] > 1.0:
            self._step_times.popleft()
        return float(len(self._step_times))

    # ------------------------------------------------------------------ helpers
    @property
    def is_calibrating(self) -> bool:
        with self._lock:
            return self._wizard is not None

    @property
    def wizard(self) -> CalibrationWizard | None:
        with self._lock:
            return self._wizard
