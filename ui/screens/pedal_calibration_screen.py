"""Pedal calibration: a guided check of the accelerate (right hand) and brake
(left hand) gestures, one at a time.

The wizard lives in the tracking pipeline and is fed one observation per frame.
This screen shows its state, the live readings and the diagnostic overlay. A
recording is saved only after the user confirms the reading. Controls stay
neutral while this screen runs.
"""
from __future__ import annotations

import pygame

from core.gesture_engine import ACCELERATE, BRAKE, GESTURE_LABELS
from core.pedal_calibration import ENGAGE_MAX, MIN_RAISE, PEDALS
from core.tracking_pipeline import TrackingSnapshot
from ui import theme
from ui.components.camera_preview import CameraPreview
from ui.components.diagnostics import draw_overlay
from ui.components.widgets import Button, draw_bar, draw_card, draw_text
from ui.screens.base import Screen

CAMERA = pygame.Rect(580, 120, 660, 420)
STEPS_CARD = pygame.Rect(40, 120, 520, 300)
REVIEW_CARD = pygame.Rect(40, 436, 520, 170)
READINGS = pygame.Rect(580, 556, 660, 200)

PEDAL_TITLE = {ACCELERATE: "Accelerate", BRAKE: "Brake"}
PEDAL_HAND = {ACCELERATE: "RIGHT", BRAKE: "LEFT"}


class PedalCalibrationScreen(Screen):
    name = "pedal_calibration"
    title = "Pedal Calibration"

    def __init__(self, app) -> None:
        super().__init__(app)
        self._preview = CameraPreview()
        self._started = False

    def build(self) -> None:
        self._started = False
        self.widgets = [
            Button(pygame.Rect(40, 628, 250, 46), "Start check", self._start, primary=True, size=18),
            Button(pygame.Rect(306, 628, 254, 46), "Cancel", self._cancel, size=18),
            Button(pygame.Rect(40, 684, 250, 46), "Confirm and save", self._confirm,
                   primary=True, size=18, enabled=self._can_confirm()),
            Button(pygame.Rect(306, 684, 254, 46), "Retry this pedal", self._retry, size=18,
                   enabled=self._can_retry()),
            Button(pygame.Rect(580, 684, 660, 46), "Delete saved pedal calibration", self._delete,
                   danger=True, size=17),
        ]

    # ------------------------------------------------------------- state
    def _wizard(self):
        return self.app.pipeline.pedal_wizard if self.app.pipeline is not None else None

    def _can_confirm(self) -> bool:
        wiz = self._wizard()
        return wiz is not None and wiz.phase == "review"

    def _can_retry(self) -> bool:
        wiz = self._wizard()
        return wiz is not None and wiz.phase in ("review", "failed")

    # ----------------------------------------------------------- actions
    def _start(self) -> None:
        if self.app.pipeline is None:
            return
        self.app.pipeline.begin_pedal_calibration()
        self._started = True
        self.build()

    def _cancel(self) -> None:
        if self.app.pipeline is not None:
            self.app.pipeline.cancel_calibration()
            self.app.pipeline.cancel_pedal_calibration()
        self._started = False
        self.build()

    def _confirm(self) -> None:
        wiz = self._wizard()
        if wiz is not None:
            wiz.confirm()
        self.build()

    def _retry(self) -> None:
        wiz = self._wizard()
        if wiz is not None:
            wiz.retry()
        self.build()

    def _delete(self) -> None:
        self._started = False
        self.app.delete_pedal_calibration()
        self.build()

    def leave(self) -> None:
        self._cancel()

    # ------------------------------------------------------------ update
    def update(self, dt, snap: TrackingSnapshot, control) -> None:
        wiz = self._wizard()
        if self._started and wiz is None:
            self._started = False
            self.build()
        elif wiz is not None and self._can_confirm() != self.widgets[2].enabled:
            self.build()

    # ------------------------------------------------------------- draw
    def draw(self, surface, snap: TrackingSnapshot) -> None:
        self._draw_steps(surface, snap)
        self._draw_review(surface, snap)
        self._draw_camera(surface, snap)
        self._draw_readings(surface, snap)
        super().draw(surface, snap)

    def _draw_steps(self, surface, snap) -> None:
        draw_card(surface, STEPS_CARD)
        wiz = self._wizard()
        draw_text(surface, "PEDAL CHECK", (STEPS_CARD.x + 24, STEPS_CARD.y + 16), 13, theme.MUTED,
                  bold=True)
        y = STEPS_CARD.y + 44
        for index, pedal in enumerate(PEDALS):
            if wiz is None:
                state, colour = "not started", theme.MUTED
            elif wiz.done or (wiz.pedal != pedal and PEDALS.index(pedal) < PEDALS.index(wiz.pedal or pedal)):
                state, colour = "saved", theme.GOOD
            elif wiz.pedal == pedal:
                state = {"prepare": "get ready", "perform": "raise now", "hold": "hold it",
                         "review": "check the reading", "failed": "not accepted"}.get(wiz.phase, "")
                colour = theme.BAD if wiz.phase == "failed" else theme.ACCENT_2
            else:
                state, colour = "waiting", theme.MUTED
            draw_text(surface, f"{index + 1}. {PEDAL_TITLE[pedal]} - {PEDAL_HAND[pedal]} hand",
                      (STEPS_CARD.x + 24, y), 20, theme.TEXT, bold=True)
            draw_text(surface, state, (STEPS_CARD.right - 24, y), 17, colour, bold=True,
                      anchor="topright")
            y += 34
        if wiz is None:
            message, hint = ("Press Start check, then follow the prompts. "
                             "Keep both hands on the wheel."), ""
        else:
            message, hint = wiz.message, wiz.hint
        draw_text(surface, message, (STEPS_CARD.x + 24, STEPS_CARD.y + 160), 17, theme.TEXT_DIM)
        if hint:
            draw_text(surface, hint, (STEPS_CARD.x + 24, STEPS_CARD.y + 190), 17, theme.WARN, bold=True)
        if wiz is not None and wiz.phase == "hold":
            draw_bar(surface, pygame.Rect(STEPS_CARD.x + 24, STEPS_CARD.bottom - 40, 470, 12),
                     wiz.progress, theme.GOOD)

    def _draw_review(self, surface, snap) -> None:
        draw_card(surface, REVIEW_CARD)
        wiz = self._wizard()
        draw_text(surface, "READING", (REVIEW_CARD.x + 24, REVIEW_CARD.y + 16), 13, theme.MUTED,
                  bold=True)
        review = wiz.review if wiz is not None else None
        if review is None:
            draw_text(surface, "Nothing to confirm yet.", (REVIEW_CARD.x + 24, REVIEW_CARD.y + 44), 18,
                      theme.TEXT_DIM)
            draw_text(surface, "A reading appears here once a raise has been held for one second.",
                      (REVIEW_CARD.x + 24, REVIEW_CARD.y + 72), 15, theme.MUTED)
            return
        pedal = wiz.pedal
        draw_text(surface, f"{PEDAL_TITLE[pedal]}: detected the {review['side'].upper()} hand",
                  (REVIEW_CARD.x + 24, REVIEW_CARD.y + 40), 22, theme.TEXT, bold=True)
        draw_text(surface, f"Peak raise +{review['peak']:.2f}   other hand +{review['other_peak']:.2f}",
                  (REVIEW_CARD.x + 24, REVIEW_CARD.y + 76), 17, theme.TEXT_DIM)
        draw_text(surface, f"Engage height will be {review['engage']:.2f} (half the raise, limited)",
                  (REVIEW_CARD.x + 24, REVIEW_CARD.y + 104), 17, theme.TEXT_DIM)
        draw_text(surface, "Confirm only if this is the hand you meant to raise.",
                  (REVIEW_CARD.x + 24, REVIEW_CARD.y + 132), 15, theme.ACCENT_2, bold=True)

    def _draw_camera(self, surface, snap) -> None:
        draw_card(surface, CAMERA)
        inner = CAMERA.inflate(-20, -20)
        message = self.app.pipeline.camera_message if self.app.pipeline else ""
        self._preview.draw(surface, inner, snap.preview, snap.frame_id, snap.hand_points, message)
        draw_overlay(surface, inner, snap)

    def _draw_readings(self, surface, snap) -> None:
        draw_card(surface, READINGS)
        draw_text(surface, "LIVE READINGS", (READINGS.x + 24, READINGS.y + 16), 13, theme.MUTED,
                  bold=True)
        y = READINGS.y + 44
        raises = {d.side: d.raise_fraction for d in snap.hand_diag}
        for side, label in (("right", "Right hand"), ("left", "Left hand")):
            value = raises.get(side)
            draw_text(surface, label, (READINGS.x + 24, y), 17, theme.TEXT, bold=True)
            text = "not visible" if value is None else f"raise {value:+.2f}"
            draw_text(surface, text, (READINGS.x + 170, y), 17, theme.TEXT_DIM)
            if value is not None:
                draw_bar(surface, pygame.Rect(READINGS.x + 330, y + 6, 300, 12),
                         max(0.0, min(1.0, value / ENGAGE_MAX)), theme.ACCENT)
            y += 34
        calibration = self.app.pedal_calibration
        if calibration is None:
            saved = "No pedal calibration saved - defaults are used."
        else:
            acc = calibration.accelerate_engage
            brk = calibration.brake_engage
            saved = ("Saved: accelerate "
                     + ("default" if acc is None else f"{acc:.2f}")
                     + ", brake "
                     + ("default" if brk is None else f"{brk:.2f}"))
        draw_text(surface, saved, (READINGS.x + 24, READINGS.bottom - 40), 16, theme.TEXT_DIM)
        draw_text(surface, f"Raises below {MIN_RAISE:.2f} are not counted.",
                  (READINGS.x + 24, READINGS.bottom - 18), 14, theme.MUTED)
