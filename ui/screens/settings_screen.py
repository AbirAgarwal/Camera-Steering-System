"""Settings, organised in sections: Steering, Gestures, Camera, Display, External.

Every change is saved immediately and pushed to the running pipeline. Sections
that belong to a larger screen (gesture configuration, camera setup, external
keys) are reached with a button, so each setting lives in one place.
"""
from __future__ import annotations

import pygame

from config.settings import CONTROL_MODES, Settings
from core.tracking_pipeline import TrackingSnapshot
from ui import theme
from ui.components.widgets import Button, Choice, Slider, Toggle, draw_card, draw_text
from ui.screens.base import Screen

SECTIONS = (
    ("steering", "Steering"),
    ("gestures", "Gestures"),
    ("camera", "Camera"),
    ("display", "Display"),
    ("external", "External game"),
)
NAV = pygame.Rect(40, 120, 220, 650)
CONTENT = pygame.Rect(280, 120, 960, 650)


class SettingsScreen(Screen):
    name = "settings"
    title = "Settings"

    def __init__(self, app) -> None:
        super().__init__(app)
        self.section = "steering"

    # ------------------------------------------------------------ structure
    def build(self) -> None:
        self.widgets = []
        for i, (key, label) in enumerate(SECTIONS):
            rect = pygame.Rect(NAV.x + 10, NAV.y + 14 + i * 60, NAV.width - 20, 48)
            self.widgets.append(Button(rect, label, lambda k=key: self._select(k),
                                       primary=(key == self.section), size=18))
        self.widgets += self._section_widgets()

    def _select(self, key: str) -> None:
        self.section = key
        self.build()

    def _section_widgets(self):
        s = self.app.settings
        x, y = CONTENT.x + 36, CONTENT.y + 84
        if self.section == "steering":
            return [
                Slider(pygame.Rect(x, y, 560, 66), "Sensitivity", s.steering_sensitivity,
                       0.2, 3.0, 0.05, self._slider("steering_sensitivity"), fmt="{:.2f}x"),
                Slider(pygame.Rect(x, y + 92, 560, 66), "Smoothing (0 = raw, 0.95 = very smooth)",
                       s.steering_smoothing, 0.0, 0.95, 0.05, self._slider("steering_smoothing")),
                Slider(pygame.Rect(x, y + 184, 560, 66), "Dead zone (centre without response)",
                       s.dead_zone, 0.0, 0.4, 0.01, self._slider("dead_zone"), fmt="{:.2f}"),
            ]
        if self.section == "gestures":
            return [
                Slider(pygame.Rect(x, y, 560, 66), "Gesture sensitivity", s.gesture_sensitivity,
                       0.5, 2.0, 0.05, self._slider("gesture_sensitivity"), fmt="{:.2f}x"),
                Button(pygame.Rect(x, y + 150, 300, 48), "Gesture configuration",
                       lambda: self.app.goto("gestures"), size=17),
                Button(pygame.Rect(x + 316, y + 150, 260, 48), "Guided gesture test",
                       lambda: self.app.goto("gesture_test"), primary=True, size=17),
            ]
        if self.section == "camera":
            return [
                Toggle(pygame.Rect(x, y, 560, 40), "Show camera preview", s.camera_preview,
                       self._toggle("camera_preview")),
                Button(pygame.Rect(x, y + 120, 300, 48), "Camera setup",
                       lambda: self.app.goto("camera"), size=17),
            ]
        if self.section == "display":
            return [
                Toggle(pygame.Rect(x, y, 560, 40), "Show virtual steering wheel",
                       s.show_virtual_wheel, self._toggle("show_virtual_wheel")),
                Slider(pygame.Rect(x, y + 80, 560, 66), "Virtual wheel lock (degrees)",
                       s.wheel_max_angle_deg, 90, 1080, 10, self._slider("wheel_max_angle_deg"),
                       fmt="{:.0f}"),
                Button(pygame.Rect(x, CONTENT.bottom - 150, 300, 48), "Reset all settings",
                       self.reset, danger=True, size=17),
            ]
        if self.section == "external":
            return [
                Choice(pygame.Rect(x, y, 560, 44), "Control mode",
                       [("Built-in simulator", "builtin"), ("External game (keys)", "external")],
                       s.control_mode, self._choice("control_mode")),
                Button(pygame.Rect(x, y + 80, 320, 48), "External game controls",
                       lambda: self.app.goto("external"), size=17),
            ]
        return []

    # ----------------------------------------------------------- handlers
    def _toggle(self, name):
        def handler(value):
            setattr(self.app.settings, name, bool(value))
            self.app.save_settings()
        return handler

    def _slider(self, name):
        def handler(value):
            setattr(self.app.settings, name, round(float(value), 3))
            self.app.save_settings()
        return handler

    def _choice(self, name):
        def handler(value):
            if name == "control_mode" and value not in CONTROL_MODES:
                return
            setattr(self.app.settings, name, value)
            self.app.save_settings()
        return handler

    def reset(self) -> None:
        self.app.settings = Settings()
        self.app.save_settings()
        self.app.build_tracking()
        self.app.toast("Settings reset to defaults")
        self.build()

    # ------------------------------------------------------------- drawing
    def enter(self) -> None:
        self.build()

    def draw(self, surface, snap: TrackingSnapshot) -> None:
        draw_card(surface, NAV)
        draw_card(surface, CONTENT)
        title = dict(SECTIONS)[self.section]
        draw_text(surface, title.upper(), (CONTENT.x + 36, CONTENT.y + 30), 15, theme.MUTED, bold=True)
        draw_text(surface, self._note(), (CONTENT.x + 36, CONTENT.bottom - 46), 15, theme.MUTED)
        super().draw(surface, snap)
        self._draw_extras(surface)

    def _draw_extras(self, surface) -> None:
        s = self.app.settings
        x, y = CONTENT.x + 36, CONTENT.y + 84
        if self.section == "camera":
            source = "Simulated" if self.app.uses_simulated_camera() else f"Camera {s.camera_index}"
            draw_text(surface, f"Source: {source}   Resolution: {s.camera_width} x {s.camera_height}",
                      (x, y + 52), 17, theme.TEXT_DIM)
        if self.section == "steering":
            draw_text(surface, "Normalised angle, then smoothing, dead zone and sensitivity. "
                      "The wheel display never changes these.", (x, y + 270), 16, theme.TEXT_DIM)

    def _note(self) -> str:
        return {
            "steering": "Changes apply immediately.",
            "gestures": "Gesture sensitivity scales every gesture's activation threshold.",
            "camera": "Choose the webcam and resolution in Camera setup.",
            "display": "Display settings never change steering or controls.",
            "external": "Keys are bound on the External game screen. Nothing is sent until you arm it.",
        }[self.section]
