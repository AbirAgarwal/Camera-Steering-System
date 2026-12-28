"""Tests for the redesigned UI: screen transitions, settings sections and
persistence, display-only steering animation, the gesture-test routing and
the letterboxed camera preview."""
import time

import pygame
import pytest

from config.settings import SettingsStore
from core.controls import ControlFrame, NEUTRAL
from core.tracking_pipeline import TrackingSnapshot
from ui.components.camera_preview import fitted_rect
from ui.screens.settings_screen import SECTIONS


@pytest.fixture
def app():
    from ui.app import App

    instance = App(force_simulated=True)
    try:
        yield instance
    finally:
        instance.shutdown()


# ------------------------------------------------------------- transitions
def test_goto_starts_a_cross_fade_that_finishes(app):
    app.goto("settings")
    assert app.transition_active
    assert app.transition_progress() < 0.5
    # pretend the transition has run its full course
    app._transition_started -= 10.0
    assert app.transition_progress() == 1.0
    assert not app.transition_active


def test_draw_clears_the_old_picture_after_the_transition(app):
    app.goto("settings")
    app._transition_started -= 10.0
    app.draw()
    assert app._transition_from is None


def test_same_screen_does_not_start_a_transition(app):
    app.goto("home")
    assert app._transition_from is None


def test_every_screen_is_reachable_and_drawn(app):
    for name in app.screens:
        app.goto(name)
        app._transition_from = None
        app.draw()
        assert app.current == name


# -------------------------------------------------------------- settings
def test_settings_sections_are_the_five_requested():
    assert [key for key, _ in SECTIONS] == ["steering", "gestures", "camera", "display", "external"]


def test_every_settings_section_builds_widgets(app):
    screen = app.screens["settings"]
    for key, _ in SECTIONS:
        screen._select(key)
        assert screen.section == key
        assert len(screen.widgets) >= 5   # five nav buttons plus section content


def test_steering_slider_change_is_saved_and_reloaded(app):
    screen = app.screens["settings"]
    screen._select("steering")
    screen._slider("steering_smoothing")(0.7)
    assert app.settings.steering_smoothing == pytest.approx(0.7)
    loaded = SettingsStore().load()
    assert loaded.steering_smoothing == pytest.approx(0.7)


def test_display_toggle_is_saved_and_reloaded(app):
    screen = app.screens["settings"]
    screen._toggle("show_virtual_wheel")(False)
    assert SettingsStore().load().show_virtual_wheel is False


def test_control_mode_choice_is_saved_and_reloaded(app):
    screen = app.screens["settings"]
    screen._choice("control_mode")("external")
    assert SettingsStore().load().control_mode == "external"
    screen._choice("control_mode")("bogus")          # rejected, value unchanged
    assert app.settings.control_mode == "external"


def test_gesture_slider_is_saved_through_settings_section(app):
    screen = app.screens["settings"]
    screen._select("gestures")
    screen._slider("gesture_sensitivity")(1.5)
    assert SettingsStore().load().gesture_sensitivity == pytest.approx(1.5)


# ------------------------------------------------------- steering animation
def test_wheel_display_follows_steering_smoothly_without_overshoot(app):
    drive = app.screens["drive"]
    snap = TrackingSnapshot(steering=0.8, tracking_ok=True)
    control = ControlFrame(steering=0.8, tracking_ok=True)
    values = []
    for _ in range(90):
        drive.update(1 / 60, snap, control)
        values.append(drive._steer.value)
    assert all(b >= a for a, b in zip(values, values[1:]))   # monotonic, no jitter back
    assert values[0] < 0.8                                    # eases in, does not jump
    assert values[-1] == pytest.approx(0.8, abs=0.01)
    assert max(values) <= 0.8 + 1e-9                          # never overshoots


def test_speedometer_eases_towards_the_real_speed(app):
    drive = app.screens["drive"]
    app.game.vehicle.speed = 20.0                 # 72 km/h
    snap = TrackingSnapshot(steering=0.0, tracking_ok=True)
    drive.update(1 / 60, snap, NEUTRAL)
    first = drive._readout.speed_kmh
    assert first < 20.0 * 3.6                     # starts below the real speed
    for _ in range(240):
        drive.update(1 / 60, snap, NEUTRAL)
    # the car coasts meanwhile, so compare with the live speed, not the start value
    assert drive._readout.speed_kmh == pytest.approx(app.game.vehicle.speed_kmh, abs=1.0)


def test_display_smoothing_does_not_change_steering_output(app):
    """The display follows the value; the value the car uses is untouched."""
    drive = app.screens["drive"]
    drive.update(1 / 60, TrackingSnapshot(steering=0.5), ControlFrame(steering=0.5, tracking_ok=True))
    assert app.game.last_control.steering == 0.5


# ------------------------------------------------------- gesture test routing
def test_gesture_test_never_sends_controls_to_the_keyboard(app):
    """While the gesture test is open, the keyboard receives only neutral controls."""
    sent = []
    original = app.input.dispatch

    def recorder(control):
        sent.append(control)
        return original(control)

    app.input.dispatch = recorder
    app.goto("gesture_test")
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    app.run()
    assert sent, "the main loop should have dispatched at least one frame"
    assert all(c == NEUTRAL for c in sent)


def test_gesture_test_forces_preview_on_and_releases_it(app):
    pipeline = app.pipeline
    app.goto("gesture_test")
    assert pipeline._preview_forced is True
    app.goto("home")
    assert pipeline._preview_forced is False


def test_gesture_test_starts_from_the_first_gesture(app):
    app.goto("gesture_test")
    session = app.screens["gesture_test"].session
    assert session.current.gesture == "accelerate"
    assert session.statuses[0].value == "testing"


def test_gesture_test_result_for_a_held_gesture_is_shown_as_passed(app):
    screen = app.screens["gesture_test"]
    app.goto("gesture_test")
    snap = TrackingSnapshot(active_gestures=("accelerate",), throttle=0.5, tracking_ok=True)
    screen.update(1 / 60, snap, NEUTRAL)
    assert screen.session.statuses[0].value == "passed"
    assert screen.session.feedback(time.monotonic()) == "passed"


# ------------------------------------------------------- camera preview
def test_fitted_rect_keeps_aspect_ratio_and_centres():
    outer = pygame.Rect(0, 0, 400, 300)
    fitted = fitted_rect(outer, 4 / 3)
    assert fitted.width / fitted.height == pytest.approx(4 / 3, rel=0.02)
    assert fitted.centerx == outer.centerx and fitted.centery == outer.centery
    assert outer.contains(fitted)


def test_fitted_rect_wide_frame_in_tall_box():
    outer = pygame.Rect(0, 0, 200, 400)
    fitted = fitted_rect(outer, 16 / 9)
    assert fitted.width == 200
    assert fitted.height == round(200 / (16 / 9))


def test_fitted_rect_handles_zero_aspect():
    outer = pygame.Rect(5, 5, 100, 50)
    assert fitted_rect(outer, 0) == outer
