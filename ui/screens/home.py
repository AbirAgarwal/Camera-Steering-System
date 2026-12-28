"""Landing screen: branding, the start action, live status and configuration."""
from __future__ import annotations

import pygame

from core.tracking_pipeline import TrackingSnapshot
from ui import theme
from ui.components.camera_preview import CameraPreview
from ui.components.widgets import Button, draw_card, draw_text
from ui.screens.base import Screen

LEFT = pygame.Rect(40, 120, 760, 280)
RIGHT = pygame.Rect(820, 120, 420, 280)
CONFIG = pygame.Rect(40, 420, 760, 160)
PREVIEW = pygame.Rect(820, 420, 420, 240)
NAV_Y = 690


class HomeScreen(Screen):
    name = "home"
    title = "Camera Steering System"

    def __init__(self, app) -> None:
        super().__init__(app)
        self._preview = CameraPreview()

    def build(self) -> None:
        self.widgets.append(Button(pygame.Rect(72, 300, 250, 56), "Start Driving",
                                   lambda: self.app.goto("drive"), primary=True, size=22))
        self.widgets.append(Button(pygame.Rect(338, 300, 250, 56), "Guided Gesture Test",
                                   lambda: self.app.goto("gesture_test"), size=19))
        nav = [
            ("Calibration", "calibration"),
            ("Gestures", "gestures"),
            ("Camera Setup", "camera"),
            ("External Game", "external"),
            ("Settings", "settings"),
        ]
        width = (1200 - 4 * 16) // len(nav)
        for i, (label, target) in enumerate(nav):
            rect = pygame.Rect(40 + i * (width + 16), NAV_Y, width, 52)
            self.widgets.append(Button(rect, label, lambda t=target: self.app.goto(t), size=18))

    def draw(self, surface, snap: TrackingSnapshot) -> None:
        self._draw_hero(surface, snap)
        self._draw_status(surface, snap)
        self._draw_config(surface)
        self._draw_preview(surface, snap)
        super().draw(surface, snap)

    # --------------------------------------------------------------- sections
    def _draw_hero(self, surface, snap) -> None:
        draw_card(surface, LEFT)
        draw_text(surface, "READY TO DRIVE" if self.app.calibration else "CALIBRATION NEEDED",
                  (LEFT.x + 32, LEFT.y + 30), 14, theme.ACCENT if self.app.calibration else theme.ACCENT_2,
                  bold=True)
        draw_text(surface, "Steer with both hands.", (LEFT.x + 32, LEFT.y + 56), 36, theme.TEXT,
                  bold=True)
        draw_text(surface, "Hold your hands on an imaginary wheel. Raise the right hand to accelerate, "
                  "the left to brake,", (LEFT.x + 32, LEFT.y + 110), 17, theme.TEXT_DIM)
        draw_text(surface, "open both palms to pause, and give a thumbs-up to resume.",
                  (LEFT.x + 32, LEFT.y + 136), 17, theme.TEXT_DIM)
        message = self.app.detector_error or snap.message
        colour = theme.BAD if self.app.detector_error else theme.status_colour(snap.status)
        draw_text(surface, message, (LEFT.x + 32, LEFT.y + 252), 16, colour, bold=True)

    def _draw_status(self, surface, snap) -> None:
        draw_card(surface, RIGHT)
        draw_text(surface, "LIVE STATUS", (RIGHT.x + 24, RIGHT.y + 20), 14, theme.MUTED, bold=True)
        rows = [
            ("Camera", self.app._camera_text(), self.app._camera_colour()),
            ("Tracking", self.app._tracking_text(), theme.status_colour(snap.status)),
            ("Hands visible", str(snap.hands_visible),
             theme.GOOD if snap.hands_visible >= 2 else (theme.WARN if snap.hands_visible else theme.MUTED)),
            ("Calibration", "Saved" if self.app.calibration else "Not calibrated",
             theme.GOOD if self.app.calibration else theme.WARN),
            ("Control mode", self.app._mode_text(),
             theme.INFO if self.app.input.mode == "external" else theme.MUTED),
            ("Frame rate", f"{snap.fps:.0f} fps", theme.TEXT_DIM),
        ]
        y = RIGHT.y + 56
        for label, value, colour in rows:
            pygame.draw.circle(surface, colour, (RIGHT.x + 30, y + 10), 5)
            draw_text(surface, label, (RIGHT.x + 46, y), 17, theme.TEXT_DIM, anchor="topleft")
            draw_text(surface, value, (RIGHT.right - 24, y), 17, theme.TEXT, bold=True,
                      anchor="topright")
            y += 36

    def _draw_config(self, surface) -> None:
        draw_card(surface, CONFIG)
        s = self.app.settings
        draw_text(surface, "CURRENT CONFIGURATION", (CONFIG.x + 24, CONFIG.y + 18), 14, theme.MUTED,
                  bold=True)
        items = [
            ("Steering sensitivity", f"{s.steering_sensitivity:.2f}x"),
            ("Smoothing", f"{s.steering_smoothing:.2f}"),
            ("Dead zone", f"{s.dead_zone:.2f}"),
            ("Gesture sensitivity", f"{s.gesture_sensitivity:.2f}x"),
            ("Wheel lock", f"{s.wheel_max_angle_deg:.0f}\u00b0"),
            ("Camera source", "Simulated" if self.app.uses_simulated_camera() else f"Camera {s.camera_index}"),
        ]
        col_w = (CONFIG.width - 48) // 3
        for i, (label, value) in enumerate(items):
            col, row = i % 3, i // 3
            x = CONFIG.x + 24 + col * col_w
            y = CONFIG.y + 52 + row * 52
            draw_text(surface, label, (x, y), 15, theme.MUTED)
            draw_text(surface, value, (x, y + 20), 19, theme.TEXT, bold=True)

    def _draw_preview(self, surface, snap) -> None:
        draw_card(surface, PREVIEW)
        draw_text(surface, "CAMERA", (PREVIEW.x + 24, PREVIEW.y + 16), 14, theme.MUTED, bold=True)
        inner = pygame.Rect(PREVIEW.x + 16, PREVIEW.y + 44, PREVIEW.width - 32, PREVIEW.height - 60)
        if self.app.settings.camera_preview:
            pipeline = self.app.pipeline
            message = pipeline.camera_message if pipeline else ""
            self._preview.draw(surface, inner, snap.preview, snap.frame_id, snap.hand_points, message)
        else:
            pygame.draw.rect(surface, theme.PANEL_LO, inner, border_radius=theme.RADIUS_SMALL)
            draw_text(surface, "Camera preview is off (Camera Setup)", inner.center, 16, theme.MUTED,
                      anchor="center")
