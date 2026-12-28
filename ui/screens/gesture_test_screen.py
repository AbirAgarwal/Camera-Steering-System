"""Guided gesture test: one gesture at a time, with live feedback.

Shows the live camera with hand landmarks, the instructions for the current
gesture, what the tracking recognised, the control action it produces, the
activation progress, hand-detection confidence and a pass/fail result. A
diagnostic overlay on the camera shows each hand's physical side, how that side
was decided, its pose, coordinates, raise and the reason a pedal is not running.

While this screen is open the app sends nothing to the built-in game or to the
keyboard (see App.run). Results are kept for this session only.
"""
from __future__ import annotations

import time

import pygame

from core.controls import ControlFrame
from core.gesture_engine import (ACCELERATE, BRAKE, GESTURE_LABELS, PAUSE, RECALIBRATE, RESUME)
from core.gesture_test import GestureTestSession, StepStatus
from core.tracking_pipeline import TrackingSnapshot
from ui import theme
from ui.animation import Smoothed
from ui.components.camera_preview import CameraPreview
from ui.components.diagnostics import draw_overlay
from ui.components.widgets import Button, draw_bar, draw_card, draw_pill, draw_text
from ui.screens.base import Screen

CAMERA = pygame.Rect(40, 120, 640, 420)
INSTRUCTIONS = pygame.Rect(700, 120, 540, 236)
LIVE = pygame.Rect(700, 372, 540, 196)
STEPS_CARD = pygame.Rect(700, 584, 540, 186)

STATUS_COLOUR = {
    StepStatus.WAITING: theme.MUTED,
    StepStatus.TESTING: theme.ACCENT_2,
    StepStatus.PASSED: theme.GOOD,
    StepStatus.FAILED: theme.BAD,
    StepStatus.SKIPPED: theme.MUTED,
}
STATUS_TEXT = {
    StepStatus.WAITING: "Waiting",
    StepStatus.TESTING: "Testing",
    StepStatus.PASSED: "Passed",
    StepStatus.FAILED: "Not detected",
    StepStatus.SKIPPED: "Skipped",
}


class GestureTestScreen(Screen):
    name = "gesture_test"
    title = "Guided Gesture Test"

    def __init__(self, app) -> None:
        super().__init__(app)
        self._preview = CameraPreview()
        self.session = GestureTestSession()
        self._progress = Smoothed(0.0, 10.0)

    # lifecycle ------------------------------------------------------------
    def build(self) -> None:
        self.session.start(time.monotonic())
        self._progress.snap(0.0)
        self.widgets = [
            Button(pygame.Rect(40, 592, 190, 44), "Retry step", self._retry, primary=True, size=17),
            Button(pygame.Rect(246, 592, 190, 44), "Skip step", self._skip, size=17),
            Button(pygame.Rect(452, 592, 228, 44), "Restart test", self._restart, size=17),
            self._record_button(),
        ]

    def _record_button(self) -> Button:
        label = "Stop diagnostic export" if self.app.diagnostics.recording else "Record diagnostics"
        return Button(pygame.Rect(700, 592, 540, 44), label, self._toggle_recording, size=17)

    def _toggle_recording(self) -> None:
        self.app.toggle_diagnostic_recording()
        self.build_buttons_only()

    def build_buttons_only(self) -> None:
        """Refresh the record button label without restarting the test."""
        self.widgets = [w for w in self.widgets if not isinstance(w, Button) or
                        w.rect.topleft != (700, 592)] + [self._record_button()]

    def enter(self) -> None:
        self.widgets = []
        self.build()
        if self.app.pipeline is not None:
            self.app.pipeline.force_preview(True)

    def leave(self) -> None:
        if self.app.pipeline is not None:
            self.app.pipeline.force_preview(False)

    def _retry(self) -> None:
        self.session.retry(time.monotonic())

    def _skip(self) -> None:
        self.session.skip(time.monotonic())

    def _restart(self) -> None:
        self.session.start(time.monotonic())

    # per frame --------------------------------------------------------------
    def update(self, dt: float, snap: TrackingSnapshot, control: ControlFrame) -> None:
        now = time.monotonic()
        self.session.update(now, active=set(snap.active_gestures),
                            events=set(self.app.frame_events))
        step = self.session.current
        target = 0.0
        if step is not None:
            target = snap.gesture_progress.get(step.gesture, 0.0)
        self._progress.update(target, dt)

    # drawing ------------------------------------------------------------------
    def draw(self, surface, snap: TrackingSnapshot) -> None:
        now = time.monotonic()
        self._draw_camera(surface, snap)
        self._draw_instructions(surface, snap, now)
        self._draw_live(surface, snap, now)
        self._draw_steps(surface)
        super().draw(surface, snap)
        draw_text(surface, "Nothing is sent to the game or the keyboard during this test. "
                  "Results are not saved.", (40, 652), 15, theme.MUTED)
        draw_text(surface, "Hold your hands 40-70 cm from the camera, palms facing it, in good light.",
                  (40, 676), 15, theme.MUTED)

    def _draw_camera(self, surface, snap) -> None:
        draw_card(surface, CAMERA)
        inner = CAMERA.inflate(-20, -20)
        message = self.app.pipeline.camera_message if self.app.pipeline else ""
        self._preview.draw(surface, inner, snap.preview, snap.frame_id, snap.hand_points, message)
        failure = ""
        if self.session.current is not None and \
                self.session.statuses[self.session.index] is StepStatus.FAILED:
            failure = self.session.failure_reason[self.session.index]
        draw_overlay(surface, inner, snap, failure)
        count = snap.hands_visible
        scores = snap.hand_scores
        confidence = f"{100 * sum(scores) / len(scores):.0f}%" if scores else "--"
        draw_text(surface, f"Hands detected: {count}", (CAMERA.x, CAMERA.bottom + 14), 17,
                  theme.TEXT, bold=True)
        draw_text(surface, f"Hand detection confidence: {confidence}", (CAMERA.x + 230, CAMERA.bottom + 14),
                  17, theme.TEXT_DIM)

    def _draw_instructions(self, surface, snap, now) -> None:
        draw_card(surface, INSTRUCTIONS)
        session = self.session
        if session.finished:
            self._draw_summary(surface, INSTRUCTIONS)
            return
        step = session.current
        draw_text(surface, f"STEP {session.index + 1} OF {len(session.steps)}",
                  (INSTRUCTIONS.x + 24, INSTRUCTIONS.y + 18), 14, theme.MUTED, bold=True)
        draw_text(surface, step.title, (INSTRUCTIONS.x + 24, INSTRUCTIONS.y + 40), 32, theme.TEXT,
                  bold=True)
        y = INSTRUCTIONS.y + 92
        for line in step.instructions:
            draw_text(surface, line, (INSTRUCTIONS.x + 24, y), 17, theme.TEXT_DIM)
            y += 26
        kind = "Hold the gesture" if step.kind == "held" else "Hold until the game reacts"
        draw_text(surface, kind, (INSTRUCTIONS.x + 24, INSTRUCTIONS.bottom - 28), 15, theme.ACCENT_2,
                  bold=True)

    def _draw_summary(self, surface, rect) -> None:
        session = self.session
        draw_text(surface, "TEST COMPLETE", (rect.x + 24, rect.y + 18), 14, theme.MUTED, bold=True)
        draw_text(surface, f"{session.passed_count} passed, {session.failed_count} not detected, "
                  f"{sum(1 for s in session.statuses if s is StepStatus.SKIPPED)} skipped",
                  (rect.x + 24, rect.y + 44), 22, theme.TEXT, bold=True)
        y = rect.y + 86
        for step, status in zip(session.steps, session.statuses):
            draw_text(surface, step.title, (rect.x + 24, y), 17, theme.TEXT_DIM)
            draw_text(surface, STATUS_TEXT[status], (rect.right - 24, y), 17,
                      STATUS_COLOUR[status], bold=True, anchor="topright")
            y += 22
        draw_text(surface, "Use Restart test to run it again.", (rect.x + 24, rect.bottom - 28), 15,
                  theme.MUTED)

    def _draw_live(self, surface, snap, now) -> None:
        draw_card(surface, LIVE)
        session = self.session
        step = session.current
        x = LIVE.x + 24
        y = LIVE.y + 16

        # recognised gestures
        draw_text(surface, "RECOGNISED", (x, y), 13, theme.MUTED, bold=True)
        names = [GESTURE_LABELS[g].split(" (")[0] for g in snap.recognised_gestures]
        chip_x = x
        for name in (names or ["None"])[:3]:
            label = theme.font(15, bold=True).render(name, True, theme.TEXT)
            width = label.get_width() + 26
            pygame.draw.rect(surface, theme.PANEL_HI, (chip_x, y + 22, width, 26), border_radius=13)
            surface.blit(label, label.get_rect(center=(chip_x + width // 2, y + 35)))
            chip_x += width + 8
        y += 62

        # control action
        draw_text(surface, "CONTROL ACTION", (x, y), 13, theme.MUTED, bold=True)
        draw_text(surface, self._action_text(snap, session), (x, y + 20), 19, theme.TEXT, bold=True)
        y += 56

        # activation
        draw_text(surface, "ACTIVATION", (x, y), 13, theme.MUTED, bold=True)
        if step is not None:
            state = self._activation_text(step.gesture, snap, session)
            draw_text(surface, state, (x, y + 20), 17, theme.TEXT_DIM)
            draw_bar(surface, pygame.Rect(x + 300, y + 26, 150, 10), self._progress.value,
                     theme.GOOD if state.startswith("Active") or state.startswith("Event") else theme.ACCENT_2)
        feedback = session.feedback(now)
        self._feedback_pill(surface, feedback, LIVE.right - 24, LIVE.y + 16, session.time_left(now))

    def _draw_steps(self, surface) -> None:
        draw_card(surface, STEPS_CARD)
        draw_text(surface, "ALL GESTURES", (STEPS_CARD.x + 24, STEPS_CARD.y + 16), 13, theme.MUTED,
                  bold=True)
        y = STEPS_CARD.y + 42
        for i, (step, status) in enumerate(zip(self.session.steps, self.session.statuses)):
            current = i == self.session.index and not self.session.finished
            if current:
                pygame.draw.rect(surface, theme.PANEL_HI, (STEPS_CARD.x + 12, y - 4, STEPS_CARD.width - 24, 24),
                                 border_radius=6)
            draw_text(surface, f"{i + 1}. {step.title}", (STEPS_CARD.x + 24, y), 17,
                      theme.TEXT if current else theme.TEXT_DIM, bold=current)
            draw_text(surface, STATUS_TEXT[status], (STEPS_CARD.right - 24, y), 17,
                      STATUS_COLOUR[status], bold=True, anchor="topright")
            y += 24

    # helpers ------------------------------------------------------------------
    @staticmethod
    def _action_text(snap, session) -> str:
        parts = []
        if snap.throttle > 0.01:
            parts.append(f"Throttle {snap.throttle * 100:.0f}%")
        if snap.brake > 0.01:
            parts.append(f"Brake {snap.brake * 100:.0f}%")
        if PAUSE in session.last_seen:
            parts.append("Pause requested")
        if RESUME in session.last_seen:
            parts.append("Resume requested")
        if RECALIBRATE in session.last_seen:
            parts.append("Recalibrate requested (not run in test)")
        return ", ".join(parts) if parts else "None - controls neutral"

    @staticmethod
    def _activation_text(gesture: str, snap, session) -> str:
        if gesture in snap.active_gestures or gesture in session.last_seen:
            return "Active - gesture accepted"
        progress = snap.gesture_progress.get(gesture, 0.0)
        if gesture in snap.recognised_gestures or progress > 0:
            return "Holding - keep it steady"
        return "Not engaged"

    def _feedback_pill(self, surface, feedback: str, right: int, top: int, time_left: float) -> None:
        if feedback == "passed":
            text, colour = "PASSED", theme.GOOD
        elif feedback == "failed":
            text, colour = "NOT DETECTED - PRESS RETRY", theme.BAD
        elif feedback == "finished":
            text, colour = "FINISHED", theme.INFO
        else:
            text, colour = f"WAITING  {time_left:4.1f} s", theme.ACCENT_2
        label = theme.font(15, bold=True).render(text, True, theme.WHITE)
        width = label.get_width() + 34
        box = pygame.Rect(right - width, top, width, 30)
        pygame.draw.rect(surface, colour, box, border_radius=15)
        surface.blit(label, label.get_rect(center=box.center))
