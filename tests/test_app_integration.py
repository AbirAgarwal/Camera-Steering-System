"""Integration checks: key naming, wheel display independence, shutdown safety
and the real main loop exiting cleanly."""
from __future__ import annotations

import pygame

from config.settings import Settings
from controllers.keyboard_controller import normalise_key_name
from core.calibration import CalibrationData
from core.simulated_source import neutral_calibration
from core.synthetic import wheel_hands
from core.tracking_pipeline import TrackingPipeline
from core.simulated_source import SimulatedCapture, SimulatedHandDetector
import time


def test_pygame_key_names_are_converted_for_pyautogui():
    assert normalise_key_name("escape") == "esc"
    assert normalise_key_name("left shift") == "shift"
    assert normalise_key_name("space") == "space"
    assert normalise_key_name("a") == "a"
    assert normalise_key_name("unknown") == ""


def test_wheel_display_setting_never_changes_steering():
    """Showing or hiding the virtual wheel must not change the calculations."""
    results = []
    for show in (True, False):
        settings = Settings(show_virtual_wheel=show, steering_smoothing=0.5, dead_zone=0.1)
        pipe = TrackingPipeline(None, None, settings, calibration=neutral_calibration())
        values = []
        t = 0.0
        for _ in range(60):
            t += 1 / 30
            values.append(pipe.step(None, list(wheel_hands(35.0)), t).steering)
        results.append(values)
    assert results[0] == results[1]


def test_app_main_loop_exits_cleanly_and_releases_everything(monkeypatch):
    from ui.app import App

    app = App(force_simulated=True)
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    start = time.monotonic()
    app.run()          # returns after handling the QUIT event
    assert time.monotonic() - start < 10
    assert app.pipeline is None
    assert app.input.held_keys == frozenset()


def test_settings_saved_on_shutdown(tmp_path):
    from ui.app import App

    app = App(force_simulated=True)
    app.settings.steering_sensitivity = 1.9
    app.shutdown()
    from config.settings import SettingsStore
    assert SettingsStore().load().steering_sensitivity == 1.9


def test_calibration_saved_by_app_is_reloaded(tmp_path):
    from ui.app import App

    app = App(force_simulated=True)
    try:
        cal = CalibrationData(0.0, -40.0, 40.0, 0.5)
        app.save_calibration(cal)
    finally:
        app.shutdown()
    from core.calibration import CalibrationStore
    loaded = CalibrationStore().load()
    assert loaded is not None and loaded.left_angle_deg == -40.0


def test_simulated_capture_and_detector_interfaces():
    cap = SimulatedCapture(fps=120)
    cap.start()
    try:
        time.sleep(0.1)
        frame, fid = cap.latest()
        assert frame is not None and fid > 0
    finally:
        cap.stop()
    assert SimulatedHandDetector("neutral").detect(None, 0.0)
