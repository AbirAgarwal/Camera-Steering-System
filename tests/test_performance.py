"""Simulator and UI render budgets.

These are generous ceilings, not benchmarks: they fail only if rendering becomes
far too slow for a 60 fps UI on ordinary hardware. The measured numbers are
reported in the README and in the project notes.
"""
import statistics
import time

import pygame

from core.controls import ControlFrame
from core.tracking_pipeline import TrackingSnapshot
from simulator.renderer import RoadRenderer
from simulator.game import RacingGame
from ui.app import App

FRAME_BUDGET_MS = 10.0     # full driving screen, per frame (60 fps leaves ~16 ms)
ROAD_BUDGET_MS = 6.0       # road + cockpit renderer alone


def _timed(fn, frames=240, warmup=30):
    times = []
    for i in range(frames):
        t = time.perf_counter()
        fn()
        if i >= warmup:
            times.append(time.perf_counter() - t)
    return statistics.mean(times) * 1000.0


def test_driving_screen_frame_is_within_budget():
    app = App(force_simulated=True)
    try:
        app.goto("drive")
        app._transition_from = None
        snap = TrackingSnapshot(steering=0.3, throttle=0.8, tracking_ok=True)
        control = ControlFrame(steering=0.3, throttle=0.8, tracking_ok=True)

        def frame():
            app.screens["drive"].update(1 / 60, snap, control)
            app.draw()

        mean_ms = _timed(frame)
        assert mean_ms < FRAME_BUDGET_MS, f"driving frame {mean_ms:.2f} ms"
    finally:
        app.shutdown()


def test_road_renderer_is_within_budget_with_traffic():
    app = App(force_simulated=True)
    try:
        game = RacingGame(seed=3)
        game.vehicle.speed = 30.0
        for _ in range(600):                      # let traffic build up on screen
            game.update(1 / 60, ControlFrame(throttle=0.6, tracking_ok=True))
        renderer = RoadRenderer()
        rect = pygame.Rect(40, 110, 800, 660)
        mean_ms = _timed(lambda: renderer.draw(app.window, rect, game))
        assert mean_ms < ROAD_BUDGET_MS, f"road renderer {mean_ms:.2f} ms"
    finally:
        app.shutdown()


def test_gesture_test_screen_frame_is_within_budget():
    app = App(force_simulated=True)
    try:
        app.goto("gesture_test")
        app._transition_from = None
        snap = TrackingSnapshot(tracking_ok=False)
        screen = app.screens["gesture_test"]

        def frame():
            screen.update(1 / 60, snap, ControlFrame())
            app.draw()

        mean_ms = _timed(frame)
        assert mean_ms < FRAME_BUDGET_MS, f"gesture test frame {mean_ms:.2f} ms"
    finally:
        app.shutdown()
