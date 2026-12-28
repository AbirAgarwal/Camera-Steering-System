"""Built-in driving simulator screen.

The car is moved only by the control frame coming from the tracking pipeline
(or neutral when tracking is lost). Everything shown here is display-only:
the virtual wheel, the gauges and the bars read smoothed copies of the values,
which never feed back into physics or controls.
"""
from __future__ import annotations

import pygame

from core.controls import ControlFrame
from core.gesture_engine import GESTURE_LABELS
from core.tracking_pipeline import TrackingSnapshot
from simulator.renderer import CockpitReadout, RoadRenderer, readout_from_game
from ui import theme
from ui.animation import Smoothed
from ui.components.camera_preview import CameraPreview
from ui.components.virtual_wheel import draw_virtual_wheel
from ui.components.widgets import draw_card, draw_centre_bar, draw_pill, draw_text
from ui.screens.base import Screen

ROAD_RECT = pygame.Rect(40, 110, 800, 660)
SIDE = pygame.Rect(860, 110, 380, 660)
DISPLAY_RATE = 14.0      # 1/s: how quickly the display follows the real values


class DrivingScreen(Screen):
    name = "drive"
    title = "Driving Simulator"

    def __init__(self, app) -> None:
        super().__init__(app)
        self._road = RoadRenderer()
        self._preview = CameraPreview()
        self._steer = Smoothed(0.0, DISPLAY_RATE)
        self._speed = Smoothed(0.0, 8.0)
        self._rpm = Smoothed(900.0, 10.0)
        self._throttle = Smoothed(0.0, DISPLAY_RATE)
        self._brake = Smoothed(0.0, DISPLAY_RATE)
        self._readout = CockpitReadout()

    def enter(self) -> None:
        self.widgets = []

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type != pygame.KEYDOWN:
            return False
        game = self.app.game
        if event.key in (pygame.K_p, pygame.K_PAUSE):
            game.toggle_pause()
            return True
        if event.key == pygame.K_ESCAPE:
            if game.paused:
                self.app.goto("home")
            else:
                game.pause()
            return True
        if event.key == pygame.K_r:
            game.restart()
            return True
        return False

    def update(self, dt: float, snap: TrackingSnapshot, control: ControlFrame) -> None:
        self.app.game.update(dt, control)
        truth = readout_from_game(self.app.game)
        self._steer.update(snap.steering, dt)
        self._speed.update(truth.speed_kmh, dt)
        self._rpm.update(truth.rpm, dt)
        self._throttle.update(truth.throttle, dt)
        self._brake.update(truth.brake, dt)
        self._readout = CockpitReadout(
            speed_kmh=self._speed.value, rpm=self._rpm.value, gear=truth.gear,
            throttle=self._throttle.value, brake=self._brake.value,
            tracking_ok=truth.tracking_ok, paused=truth.paused)

    def draw(self, surface, snap: TrackingSnapshot) -> None:
        game = self.app.game
        self._road.draw(surface, ROAD_RECT, game, self._readout)
        self._road.draw_hud(surface, ROAD_RECT, game, self._readout)
        self._draw_side(surface, snap)

    # ----------------------------------------------------------- side panel
    def _draw_side(self, surface, snap: TrackingSnapshot) -> None:
        draw_card(surface, SIDE)
        draw_text(surface, "CONTROLS", (SIDE.x + 22, SIDE.y + 18), 14, theme.MUTED, bold=True)

        if self.app.settings.show_virtual_wheel:
            centre = (SIDE.centerx, SIDE.y + 150)
            draw_virtual_wheel(surface, centre, 66, self._steer.value,
                               self.app.settings.wheel_max_angle_deg)
        else:
            draw_text(surface, "Virtual wheel hidden (Settings > Display)",
                      (SIDE.centerx, SIDE.y + 150), 16, theme.MUTED, anchor="center")

        draw_text(surface, "Steering", (SIDE.x + 22, SIDE.y + 262), 15, theme.TEXT_DIM)
        draw_centre_bar(surface, pygame.Rect(SIDE.x + 22, SIDE.y + 286, SIDE.width - 44, 12),
                        self._steer.value, theme.ACCENT_2)

        # status chips
        chip_y = SIDE.y + 324
        ok = snap.tracking_ok
        draw_pill(surface, pygame.Rect(SIDE.x + 22, chip_y, 154, 30),
                  "Tracking OK" if ok else "No tracking", theme.GOOD if ok else theme.BAD)

        # recognised gestures
        draw_text(surface, "RECOGNISED", (SIDE.x + 22, SIDE.y + 376), 13, theme.MUTED, bold=True)
        names = [GESTURE_LABELS[g].split(" (")[0] for g in snap.recognised_gestures]
        y = SIDE.y + 400
        for name in (names or ["Nothing"])[:3]:
            draw_text(surface, name, (SIDE.x + 22, y), 16, theme.TEXT if names else theme.MUTED)
            y += 22

        # camera preview (letterboxed, never stretched)
        if self.app.settings.camera_preview:
            inner = pygame.Rect(SIDE.x + 22, SIDE.y + 462, SIDE.width - 44, 124)
            message = self.app.pipeline.camera_message if self.app.pipeline else ""
            self._preview.draw(surface, inner, snap.preview, snap.frame_id, snap.hand_points, message)

        draw_text(surface, snap.message, (SIDE.x + 22, SIDE.bottom - 58), 14,
                  theme.status_colour(snap.status), bold=True)
        draw_text(surface, "P pause    R restart    Esc menu", (SIDE.x + 22, SIDE.bottom - 30), 14,
                  theme.MUTED)
