"""Calibration screen: guides the user through neutral, left and right positions
and shows the result. The wizard itself lives in the tracking pipeline."""
from __future__ import annotations

import pygame

from core.tracking_pipeline import TrackingSnapshot
from ui import theme
from ui.components.camera_preview import CameraPreview
from ui.components.widgets import Button, draw_bar, draw_panel, draw_text
from ui.components.virtual_wheel import draw_virtual_wheel
from ui.screens.base import Screen

STEPS = [
    ("hands", "Detect both hands"),
    ("neutral", "Record neutral position"),
    ("left", "Record full left turn"),
    ("right", "Record full right turn"),
    ("validate", "Validate and save"),
]
ORDER = {name: i for i, (name, _) in enumerate(STEPS)}


class CalibrationScreen(Screen):
    name = "calibration"
    title = "Calibration"

    def __init__(self, app) -> None:
        super().__init__(app)
        self._preview = CameraPreview()
        self._started = False

    def build(self) -> None:
        self._started = False
        self.widgets = [
            Button(pygame.Rect(60, 520, 260, 52), "Start calibration",
                   self.start, primary=True, size=20),
            Button(pygame.Rect(340, 520, 200, 52), "Cancel", self.cancel, size=20),
            Button(pygame.Rect(60, 584, 480, 44), "Delete saved calibration",
                   self.delete, danger=True, size=18),
        ]

    # ---------------------------------------------------------------- actions
    def start(self) -> None:
        if self.app.pipeline is None:
            return
        self.app.pipeline.begin_calibration()
        self._started = True

    def cancel(self) -> None:
        if self.app.pipeline is not None:
            self.app.pipeline.cancel_calibration()
        self._started = False

    def delete(self) -> None:
        self._started = False
        self.app.delete_calibration()

    def leave(self) -> None:
        self.cancel()

    # ----------------------------------------------------------------- update
    def update(self, dt, snap: TrackingSnapshot, control) -> None:
        if self._started and snap.status != "calibrating":
            # finished (success) or the wizard was cancelled elsewhere
            self._started = False

    # ------------------------------------------------------------------ draw
    def draw(self, surface, snap: TrackingSnapshot) -> None:
        steps_rect = pygame.Rect(40, 120, 520, 380)
        draw_panel(surface, steps_rect, "Steps")
        current = snap.calibration_step if snap.status == "calibrating" else ""
        if self.app.calibration and not current:
            current = "done"
        y = steps_rect.y + 52
        for idx, (key, label) in enumerate(STEPS):
            done = (current == "done") or (current in ORDER and ORDER[current] > idx)
            active = current == key
            colour = theme.GOOD if done else theme.ACCENT_2 if active else theme.MUTED
            marker = "\u2713" if done else str(idx + 1)
            pygame.draw.circle(surface, colour, (steps_rect.x + 34, y + 14), 16, 0 if done else 2)
            draw_text(surface, marker, (steps_rect.x + 34, y + 14), 18, theme.BG if done else colour,
                      bold=True, anchor="center")
            draw_text(surface, label, (steps_rect.x + 66, y + 14), 22, theme.TEXT if active else colour,
                      bold=active, anchor="midleft")
            y += 62

        instr_rect = pygame.Rect(40, 640, 520, 140)
        draw_panel(surface, instr_rect)
        if snap.status == "calibrating":
            message = snap.calibration_message or "Calibrating..."
            colour = theme.ACCENT_2 if not snap.calibration_failed else theme.BAD
            draw_text(surface, message, (instr_rect.x + 18, instr_rect.y + 16), 19, colour, bold=True)
            draw_bar(surface, pygame.Rect(instr_rect.x + 18, instr_rect.y + 96, instr_rect.width - 36, 14),
                     snap.calibration_progress, theme.INFO)
        else:
            draw_text(surface, "Press Start, then follow the on-screen instructions.",
                      (instr_rect.x + 18, instr_rect.y + 16), 19, theme.TEXT, bold=True)
            draw_text(surface, "Hold the wheel steady for neutral, then turn fully left and right.",
                      (instr_rect.x + 18, instr_rect.y + 50), 17, theme.MUTED)
        super().draw(surface, snap)

        # right side: live preview, wheel and saved values
        info = pygame.Rect(600, 120, 640, 560)
        draw_panel(surface, info, "Live")
        pv = pygame.Rect(info.x + 20, info.y + 50, 360, 270)
        frame, fid = snap.preview, snap.frame_id
        self._preview.draw(surface, pv, frame, fid, snap.hand_points,
                           self.app.pipeline.camera_message if self.app.pipeline else "")
        draw_virtual_wheel(surface, (info.x + 490, info.y + 120), 70, snap.steering,
                           self.app.settings.wheel_max_angle_deg)
        cal = self.app.calibration
        lines = ["Saved calibration"]
        if cal:
            lines += [
                f"Neutral: {cal.neutral_angle_deg:+.1f} deg",
                f"Full left: {cal.left_angle_deg:+.1f} deg",
                f"Full right: {cal.right_angle_deg:+.1f} deg",
                f"Recorded: {cal.created_at or 'unknown'}",
            ]
        else:
            lines += ["None yet - steering stays off until calibrated."]
        y = info.y + 350
        for i, text in enumerate(lines):
            draw_text(surface, text, (info.x + 20, y + i * 30), 20 if i == 0 else 17,
                      theme.TEXT if i == 0 else theme.MUTED, bold=(i == 0))
        if snap.status not in ("tracking", "one_hand", "calibrating"):
            self.status_line(surface, snap, (info.x + 20, info.bottom - 40))
