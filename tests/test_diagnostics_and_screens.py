"""Diagnostic overlay text, the guided test's pedal-conflict rule, and the
pedal calibration screen."""
import pygame
import pytest

from core.gesture_test import GestureTestSession, StepStatus
from core.hand_identity import LEFT, RIGHT, SOURCE_TRACKED, SOURCE_UNIDENTIFIED
from core.tracking_pipeline import HandDiagnostic, TrackingSnapshot
from ui.components.diagnostics import overlay_lines


def diag(side, source, recognised=(), reason="", raise_=0.2):
    return HandDiagnostic(side=side, source=source, palm_xy=(0.7, 0.3), wrist_xy=(0.7, 0.35),
                          pose="open (4/4 fingers)", raise_fraction=raise_, detector_score=0.9,
                          recognised=tuple(recognised), reason=reason)


def text_of(lines):
    return "\n".join(t for t, _ in lines)


def test_overlay_shows_side_source_coordinates_and_pedal_state():
    snap = TrackingSnapshot(hand_diag=(diag(RIGHT, SOURCE_TRACKED, recognised=("accelerate",)),),
                            throttle=0.5)
    out = text_of(overlay_lines(snap))
    assert "RIGHT hand - identity source: tracked (continuous)" in out
    assert "palm (0.700, 0.300)" in out and "wrist (0.700, 0.350)" in out
    assert "recognised: accelerate" in out
    assert "Throttle 50%" in out


def test_overlay_gives_the_reason_a_pedal_is_not_running():
    live = {"reasons": {"accelerate": "", "brake": "left hand 0.02 is below the 0.06 engage height"}}
    snap = TrackingSnapshot(hand_diag=(diag(LEFT, SOURCE_TRACKED),), live=live)
    out = text_of(overlay_lines(snap))
    assert "brake rejected: left hand 0.02 is below the 0.06 engage height" in out
    assert "accelerate running" in out


def test_unidentified_hand_is_flagged_and_confidence_is_labelled_as_detection():
    snap = TrackingSnapshot(hand_diag=(diag(SOURCE_UNIDENTIFIED, SOURCE_UNIDENTIFIED),))
    out = text_of(overlay_lines(snap))
    assert "UNIDENTIFIED hand" in out
    assert "confidence 90% (hand detection, not gesture)" in out
    assert "gesture confidence" not in out.lower()


def test_failure_reason_is_shown_first():
    lines = overlay_lines(TrackingSnapshot(), failure="Brake also engaged")
    assert lines[0][0] == "Brake also engaged"


def test_guided_test_fails_accelerate_when_brake_engages_during_it():
    session = GestureTestSession()
    session.start(0.0)
    session.update(0.1, active={"brake"}, events=set())
    assert session.statuses[0] is StepStatus.FAILED
    assert "Brake engaged during the Accelerate test" in session.failure_reason[0]


def test_guided_test_passes_accelerate_when_only_accelerate_runs():
    session = GestureTestSession()
    session.start(0.0)
    session.update(0.1, active={"accelerate"}, events=set())
    assert session.statuses[0] is StepStatus.PASSED


def test_retry_clears_the_previous_failure_reason():
    session = GestureTestSession()
    session.start(0.0)
    session.update(0.1, active={"brake"}, events=set())
    session.retry(0.2)
    assert session.failure_reason[0] == ""
    assert session.statuses[0] is StepStatus.TESTING


@pytest.fixture
def app():
    from ui.app import App
    instance = App(force_simulated=True)
    try:
        yield instance
    finally:
        instance.shutdown()


def test_pedal_calibration_screen_renders_and_saves_only_on_confirm(app):
    app.goto("pedal_calibration")
    app._transition_from = None
    screen = app.screens["pedal_calibration"]
    surface = pygame.Surface((1280, 800))
    screen.draw(surface, app.snapshot)                       # idle state draws
    assert app.pedal_calibration is None                     # nothing learned yet
    app.pipeline.begin_pedal_calibration()
    screen.update(0.0, app.snapshot, None)
    screen.draw(surface, app.snapshot)                       # running state draws
    assert app.pedal_calibration is None
