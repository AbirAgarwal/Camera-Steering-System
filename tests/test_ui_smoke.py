"""UI smoke test: every screen draws without errors with simulated tracking.

Set CSS_SCREENSHOT_DIR to save a PNG of each screen (used for visual review).
"""
from __future__ import annotations

import os
from pathlib import Path

import pygame

from core.controls import NEUTRAL


def test_every_screen_renders_with_simulated_tracking():
    from ui.app import App

    app = App(force_simulated=True)
    shots = os.environ.get("CSS_SCREENSHOT_DIR")
    try:
        for name in app.screens:
            app.goto(name)
            app._transition_from = None   # capture the settled screen, not the cross-fade
            for _ in range(6):
                snap = app.pipeline.snapshot()
                app.screens[name].update(1 / 60, snap, NEUTRAL)
                app.draw()
            if shots:
                Path(shots).mkdir(parents=True, exist_ok=True)
                pygame.image.save(app.window, str(Path(shots) / f"{name}.png"))
        assert app.current == "settings"  # last screen in the loop
    finally:
        app.shutdown()


def test_driving_screen_moves_car_from_simulated_controls():
    from ui.app import App

    app = App(force_simulated=True)
    try:
        app.goto("drive")
        from core.controls import ControlFrame
        control = ControlFrame(throttle=1.0, tracking_ok=True)
        for _ in range(120):
            app.screens["drive"].update(1 / 60, app.pipeline.snapshot(), control)
        assert app.game.vehicle.speed > 5
    finally:
        app.shutdown()
