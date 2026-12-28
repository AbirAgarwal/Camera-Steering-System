"""Turns control frames into keyboard presses for an external game.

Design rules
------------
* The controller tracks exactly which keys it is holding. It only sends
  press/release for changes, so a key is never pressed twice or left down.
* ``release_all`` releases every key it holds. The input manager calls it on
  tracking loss, on errors, on mode change and on application exit.
* Keyboard keys are binary. Analogue steering and pedal values are converted
  with thresholds; this is a real limitation of keyboard output.
"""
from __future__ import annotations

import logging
from typing import Protocol

from core.controls import ControlFrame

log = logging.getLogger(__name__)

TAP_DURATION_S = 0.05


_PYGAME_TO_PYAUTOGUI = {
    "escape": "esc",
    "return": "enter",
    "left shift": "shift", "right shift": "shift",
    "left ctrl": "ctrl", "right ctrl": "ctrl",
    "left alt": "alt", "right alt": "alt",
    "left meta": "win", "right meta": "win",
    "backspace": "backspace",
    "page up": "pageup", "page down": "pagedown",
    "caps lock": "capslock",
}


def normalise_key_name(pygame_name: str) -> str:
    """Convert a pygame key name ("left shift", "escape") to PyAutoGUI's name."""
    name = pygame_name.strip().lower()
    if not name or name == "unknown":
        return ""
    return _PYGAME_TO_PYAUTOGUI.get(name, name)


class KeySender(Protocol):
    def press(self, key: str) -> None: ...
    def release(self, key: str) -> None: ...
    def tap(self, key: str) -> None: ...


class PyAutoGuiKeySender:
    """Sends real key events through PyAutoGUI (SendInput on Windows)."""

    def __init__(self) -> None:
        import pyautogui

        self._gui = pyautogui
        pyautogui.PAUSE = 0          # no implicit delay between calls
        pyautogui.FAILSAFE = False   # moving the mouse to a corner must not abort the app

    def press(self, key: str) -> None:
        self._gui.keyDown(key)

    def release(self, key: str) -> None:
        self._gui.keyUp(key)

    def tap(self, key: str) -> None:
        import time

        self.press(key)
        time.sleep(TAP_DURATION_S)
        self.release(key)


class RecordingKeySender:
    """Test double: records every event instead of sending keys."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []
        self.down: set[str] = set()

    def press(self, key: str) -> None:
        self.events.append(("press", key))
        self.down.add(key)

    def release(self, key: str) -> None:
        self.events.append(("release", key))
        self.down.discard(key)

    def tap(self, key: str) -> None:
        self.events.append(("tap", key))


class KeyboardController:
    def __init__(self, sender: KeySender, mapping: dict[str, str],
                 steer_threshold: float = 0.15, pedal_threshold: float = 0.15) -> None:
        self._sender = sender
        self._mapping = dict(mapping)
        self._steer_threshold = steer_threshold
        self._pedal_threshold = pedal_threshold
        self._held: set[str] = set()
        self._game_paused = False

    @property
    def held_keys(self) -> frozenset[str]:
        return frozenset(self._held)

    @property
    def mapping(self) -> dict[str, str]:
        return dict(self._mapping)

    def desired_keys(self, frame: ControlFrame) -> set[str]:
        keys: set[str] = set()
        if frame.steering > self._steer_threshold:
            keys.add(self._mapping["steer_right"])
        elif frame.steering < -self._steer_threshold:
            keys.add(self._mapping["steer_left"])
        if frame.throttle > self._pedal_threshold:
            keys.add(self._mapping["accelerate"])
        if frame.brake > self._pedal_threshold:
            keys.add(self._mapping["brake"])
        return keys

    def apply(self, frame: ControlFrame) -> None:
        """Bring the held keys in line with ``frame``."""
        desired = self.desired_keys(frame) if frame.tracking_ok else set()
        for key in sorted(self._held - desired):
            self._sender.release(key)
        for key in sorted(desired - self._held):
            self._sender.press(key)
        self._held = desired

        pause_key = self._mapping["pause"]
        if frame.tracking_ok and frame.pause and not self._game_paused:
            self._sender.tap(pause_key)
            self._game_paused = True
        if frame.tracking_ok and frame.resume and self._game_paused:
            self._sender.tap(pause_key)
            self._game_paused = False

    def release_all(self) -> None:
        """Release every key this controller is holding. Safe to call repeatedly."""
        for key in sorted(self._held):
            try:
                self._sender.release(key)
            except Exception:  # keep releasing the others
                log.exception("Failed to release key %r", key)
        self._held.clear()
