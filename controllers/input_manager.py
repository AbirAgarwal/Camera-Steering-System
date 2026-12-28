"""Routes control frames to the active destination.

* ``builtin``  - the control frame drives the built-in simulator; no keys are sent.
* ``external`` - the control frame is converted to keyboard input for another
  PC game, but only while the external control is *armed* (the user confirms
  and a countdown elapses). Disarming, errors and shutdown all release keys.

Safety: whenever tracking is lost (``tracking_ok`` False) every control is
released, both for the simulator (neutral frame) and for external keys.
"""
from __future__ import annotations

import logging
import time
from typing import Callable

from controllers.keyboard_controller import KeyboardController, KeySender, PyAutoGuiKeySender
from core.controls import ControlFrame, NEUTRAL

log = logging.getLogger(__name__)

BUILTIN = "builtin"
EXTERNAL = "external"
ARM_COUNTDOWN_S = 3.0


class InputManager:
    def __init__(self, mapping: dict[str, str], steer_threshold: float = 0.15,
                 sender_factory: Callable[[], KeySender] = PyAutoGuiKeySender,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._mapping = dict(mapping)
        self._steer_threshold = steer_threshold
        self._sender_factory = sender_factory
        self._clock = clock
        self._mode = BUILTIN
        self._controller: KeyboardController | None = None
        self._armed_at: float | None = None      # time the countdown started
        self._armed = False
        self.last_error: str = ""

    # ------------------------------------------------------------------ state
    @property
    def mode(self) -> str:
        return self._mode

    @property
    def armed(self) -> bool:
        return self._armed

    @property
    def countdown_remaining(self) -> float:
        """Seconds left before external control starts (0 when not counting)."""
        if self._armed_at is None or self._armed:
            return 0.0
        return max(0.0, ARM_COUNTDOWN_S - (self._clock() - self._armed_at))

    @property
    def held_keys(self) -> frozenset[str]:
        return self._controller.held_keys if self._controller else frozenset()

    def configure(self, mapping: dict[str, str], steer_threshold: float) -> None:
        """Apply new key bindings. Keys held under the old bindings are released."""
        self.release_all()
        self._mapping = dict(mapping)
        self._steer_threshold = steer_threshold
        if self._controller is not None:
            self._controller = None
            if self._armed:
                self.disarm()

    # ------------------------------------------------------------ mode control
    def set_mode(self, mode: str) -> None:
        if mode not in (BUILTIN, EXTERNAL):
            raise ValueError(f"Unknown control mode {mode!r}")
        if mode != self._mode:
            self.disarm()
        self._mode = mode

    def request_arm(self) -> None:
        """Start the countdown that precedes external control."""
        if self._mode != EXTERNAL:
            raise RuntimeError("Switch to external control mode before arming it")
        self._armed_at = self._clock()
        self._armed = False

    def disarm(self) -> None:
        self._armed = False
        self._armed_at = None
        self.release_all()

    def _update_arm(self) -> None:
        if self._armed_at is not None and not self._armed:
            if self._clock() - self._armed_at >= ARM_COUNTDOWN_S:
                try:
                    self._controller = KeyboardController(
                        self._sender_factory(), self._mapping, self._steer_threshold)
                    self._armed = True
                    self.last_error = ""
                    log.info("External control armed")
                except Exception as exc:  # e.g. pyautogui unavailable
                    self.last_error = f"Keyboard output unavailable: {exc}"
                    log.error(self.last_error)
                    self._armed_at = None

    # ---------------------------------------------------------------- dispatch
    def dispatch(self, frame: ControlFrame) -> ControlFrame:
        """Send ``frame`` to the destination. Returns the frame that was used."""
        self._update_arm()
        if self._mode == BUILTIN:
            return frame
        if not self._armed or self._controller is None:
            return NEUTRAL
        try:
            self._controller.apply(frame)
        except Exception as exc:
            self.last_error = f"Keyboard output failed: {exc}"
            log.exception("Keyboard output failed; releasing all keys")
            self.disarm()
            return NEUTRAL
        return frame

    def release_all(self) -> None:
        if self._controller is not None:
            self._controller.release_all()

    def shutdown(self) -> None:
        """Release everything. Always safe to call, even after an error."""
        try:
            self.disarm()
        finally:
            self._controller = None
