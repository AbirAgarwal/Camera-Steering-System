"""Gesture configuration: enable/disable, activation delay and sensitivity,
with live feedback of what the camera currently recognises."""
from __future__ import annotations

import pygame

from config.settings import GESTURE_DEFAULTS, Settings
from core.gesture_engine import (ACCELERATE, BRAKE, GESTURE_LABELS, GESTURE_NAMES, PAUSE,
                                 RECALIBRATE, RESUME)
from core.tracking_pipeline import TrackingSnapshot
from ui import theme
from ui.components.widgets import Button, Slider, Toggle, draw_bar, draw_panel, draw_pill, draw_text
from ui.screens.base import Screen

GESTURE_HELP = {
    ACCELERATE: "Right hand open, held above the wheel line. Further up = more throttle.",
    BRAKE: "Left hand open, held above the wheel line. Further up = more brake.",
    PAUSE: "Raise both open palms together.",
    RESUME: "Thumbs up with either hand.",
    RECALIBRATE: "Make both hands into fists and hold them. Starts calibration.",
}
ROW_H = 78
TOP = 150


class GesturesScreen(Screen):
    name = "gestures"
    title = "Gesture Configuration"

    def build(self) -> None:
        s = self.app.settings
        for i, name in enumerate(GESTURE_NAMES):
            y = TOP + i * ROW_H
            cfg = s.gestures[name]
            self.widgets.append(Toggle(pygame.Rect(60, y + 8, 360, 30), GESTURE_LABELS[name],
                                       cfg["enabled"], self._enabled_setter(name)))
            self.widgets.append(Slider(pygame.Rect(470, y + 2, 360, 60), "",
                                       cfg["delay"], 0.05, 5.0, 0.05, self._delay_setter(name),
                                       fmt="{:.2f} s"))
        self.widgets.append(Slider(pygame.Rect(60, TOP + len(GESTURE_NAMES) * ROW_H + 20, 500, 60),
                                   "Gesture sensitivity", s.gesture_sensitivity, 0.5, 2.0, 0.05,
                                   self._sensitivity_setter, fmt="{:.2f}x"))
        self.widgets.append(Button(pygame.Rect(620, TOP + len(GESTURE_NAMES) * ROW_H + 24, 260, 46),
                                   "Pedal calibration", lambda: self.app.goto("pedal_calibration"),
                                   primary=True, size=18))
        self.widgets.append(Button(pygame.Rect(900, TOP + len(GESTURE_NAMES) * ROW_H + 24, 260, 46),
                                   "Restore defaults", self.restore, size=18))

    def _enabled_setter(self, name):
        def handler(value):
            self.app.settings.gestures[name]["enabled"] = value
            self.app.save_settings()
        return handler

    def _delay_setter(self, name):
        def handler(value):
            self.app.settings.gestures[name]["delay"] = round(value, 2)
            self.app.save_settings()
        return handler

    def _sensitivity_setter(self, value):
        self.app.settings.gesture_sensitivity = round(value, 2)
        self.app.save_settings()

    def restore(self) -> None:
        import copy
        self.app.settings.gestures = copy.deepcopy(GESTURE_DEFAULTS)
        self.app.save_settings()
        self.enter()

    def draw(self, surface, snap: TrackingSnapshot) -> None:
        panel = pygame.Rect(40, 110, 1200, 650)
        draw_panel(surface, panel)
        draw_text(surface, "GESTURE", (60, 124), 15, theme.MUTED, bold=True)
        draw_text(surface, "ACTIVATION DELAY  (hold time before it counts)", (470, 124), 15, theme.MUTED, bold=True)
        draw_text(surface, "LIVE", (900, 124), 15, theme.MUTED, bold=True)
        for i, name in enumerate(GESTURE_NAMES):
            y = TOP + i * ROW_H
            if i:
                pygame.draw.line(surface, theme.BORDER, (60, y - 8), (1200, y - 8), 1)
            draw_text(surface, GESTURE_HELP[name], (80, y + 42), 15, theme.MUTED)
            progress = snap.gesture_progress.get(name, 0.0)
            live = self._live_state(name, snap)
            draw_bar(surface, pygame.Rect(900, y + 14, 260, 12), progress,
                     theme.GOOD if name in snap.active_gestures else theme.ACCENT_2)
            draw_pill(surface, pygame.Rect(900, y + 34, 160, 26), live[0], live[1])
        super().draw(surface, snap)
        draw_text(surface, "Gestures are only recognised while the camera sees the hands. "
                  "Disabled gestures are ignored.", (60, 720), 17, theme.MUTED)

    def _live_state(self, name, snap):
        if not self.app.settings.gestures[name]["enabled"]:
            return "Disabled", theme.MUTED
        if name in snap.active_gestures:
            return "Active", theme.GOOD
        if name in snap.recognised_gestures:
            return "Holding...", theme.ACCENT_2
        return "Idle", theme.MUTED
