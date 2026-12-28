"""External game control: choose the output mode, bind keys, and arm/disarm
keyboard output with a countdown and a panic stop."""
from __future__ import annotations

import pygame

from controllers.input_manager import ARM_COUNTDOWN_S, BUILTIN, EXTERNAL
from core.tracking_pipeline import TrackingSnapshot
from ui import theme
from ui.components.widgets import Button, Choice, KeyBinder, Slider, draw_panel, draw_text
from ui.screens.base import Screen

MODES = [("Built-in simulator", BUILTIN), ("External game controls", EXTERNAL)]
ACTIONS = [
    ("steer_left", "Steer left"),
    ("steer_right", "Steer right"),
    ("accelerate", "Accelerate"),
    ("brake", "Brake"),
    ("pause", "Pause / resume"),
]

WARNINGS = [
    "Keys go to the focused window. Click the game after arming.",
    "Keys are on/off: steering and pedals become key presses.",
    "Some games ignore simulated keys, need a gamepad, or block input.",
    "Lost tracking, errors, disarming and quitting release every key.",
]


class ExternalScreen(Screen):
    name = "external"
    title = "External Game Control"

    def build(self) -> None:
        s = self.app.settings
        left = pygame.Rect(40, 120, 600, 660)
        self.left = left
        self.widgets.append(Choice(pygame.Rect(left.x + 20, left.y + 56, 560, 44), "Output mode",
                                   MODES, s.control_mode, self._mode_changed))
        y = left.y + 130
        for i, (action, label) in enumerate(ACTIONS):
            self.widgets.append(KeyBinder(pygame.Rect(left.x + 20, y + i * 50, 560, 44), label,
                                          s.key_mapping[action], self._binding_setter(action)))
        self.widgets.append(Slider(pygame.Rect(left.x + 20, y + 6 * 50 + 16, 560, 60),
                                   "Steering threshold for keys", s.steering_key_threshold,
                                   0.02, 0.9, 0.01, self._threshold_changed, fmt="{:.2f}"))

        right = pygame.Rect(660, 120, 580, 660)
        self.right = right
        self.widgets.append(Button(pygame.Rect(right.x + 24, right.y + 330, 300, 52),
                                   "Arm external control", self.arm, primary=True, size=19))
        self.widgets.append(Button(pygame.Rect(right.x + 340, right.y + 330, 216, 52),
                                   "Disarm / panic stop", self.disarm, danger=True, size=18))

    # --------------------------------------------------------------- handlers
    def _mode_changed(self, value) -> None:
        self.app.input.disarm()
        self.app.settings.control_mode = value
        self.app.save_settings()

    def _binding_setter(self, action):
        def handler(key):
            self.app.settings.key_mapping[action] = key
            self.app.save_settings()
        return handler

    def _threshold_changed(self, value) -> None:
        self.app.settings.steering_key_threshold = round(value, 2)
        self.app.save_settings()

    def arm(self) -> None:
        if self.app.input.mode != EXTERNAL:
            self.app.toast("Select 'External game controls' first")
            return
        self.app.input.request_arm()
        self.app.toast(f"Arming in {ARM_COUNTDOWN_S:.0f} seconds - focus the game window")

    def disarm(self) -> None:
        self.app.input.disarm()
        self.app.toast("External control disarmed - all keys released")

    def leave(self) -> None:
        self.app.input.disarm()

    # ------------------------------------------------------------------- draw
    def draw(self, surface, snap: TrackingSnapshot) -> None:
        draw_panel(surface, self.left, "Key mapping")
        draw_panel(surface, self.right, "Output status")
        super().draw(surface, snap)
        inp = self.app.input
        x, y = self.right.x + 24, self.right.y + 56
        if inp.mode != EXTERNAL:
            state, colour = "Built-in simulator selected - no keys are sent.", theme.MUTED
        elif inp.armed:
            state, colour = "ARMED - keys are being sent", theme.GOOD
        elif inp.countdown_remaining > 0:
            state = f"Arming... {inp.countdown_remaining:.1f} s - click the game window now"
            colour = theme.ACCENT_2
        else:
            state, colour = "Disarmed - press Arm to start sending keys", theme.WARN
        draw_text(surface, state, (x, y), 19, colour, bold=True)
        y += 44
        draw_text(surface, "Keys currently held:", (x, y), 17, theme.MUTED)
        held = ", ".join(sorted(k.upper() for k in inp.held_keys)) or "none"
        draw_text(surface, held, (x, y + 26), 20, theme.TEXT, bold=True)
        y += 70
        for line in WARNINGS:
            draw_text(surface, "- " + line, (x, y), 16, theme.MUTED)
            y += 28
        if inp.last_error:
            draw_text(surface, inp.last_error, (x, self.right.bottom - 40), 16, theme.BAD, bold=True)
        draw_text(surface, "Tracking: " + snap.message, (x, self.right.bottom - 70), 16,
                  theme.status_colour(snap.status))
