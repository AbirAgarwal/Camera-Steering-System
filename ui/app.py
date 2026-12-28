"""Application shell: window, screen navigation, the main loop, and wiring
between tracking, controls, the simulator and external output.

Threading model
---------------
* camera thread      - grabs the newest frame (core/camera.py)
* tracking thread    - hand detection, gestures, steering (core/tracking_pipeline.py)
* UI thread (here)   - reads snapshots and events, never waits on hardware
"""
from __future__ import annotations

import logging
import time

import pygame

from config.settings import Settings, SettingsStore
from controllers.input_manager import EXTERNAL, InputManager
from core.calibration import CalibrationData, CalibrationStore
from core.pedal_calibration import PedalCalibration, PedalCalibrationStore
from core.diagnostic_export import DiagnosticRecorder
from core.camera import CameraCapture
from core.controls import ControlFrame, NEUTRAL
from core.hand_tracking import HandLandmarkDetector, HandModelError
from core.simulated_source import SimulatedCapture, SimulatedHandDetector
from core.tracking_pipeline import TrackingPipeline, TrackingSnapshot
from simulator.game import RacingGame
from ui import theme
from ui.animation import ease_out_cubic
from ui.components.widgets import Button, draw_pill, draw_text
from utils.paths import hand_model_path

log = logging.getLogger(__name__)

WINDOW_SIZE = (1280, 800)
FPS = 60
HEADER_H = 96
CONTENT = pygame.Rect(40, HEADER_H + 10, 1200, 680)
TRANSITION_S = 0.28             # cross-fade between screens
GESTURE_TEST = "gesture_test"   # screen where controls are never sent anywhere
PEDAL_CALIBRATION = "pedal_calibration"   # pedals are measured, never driven


class UnavailableDetector:
    """Stand-in used when the hand model cannot be loaded. The app keeps running
    (camera preview, settings, simulated mode) and explains what is missing."""

    def __init__(self, message: str) -> None:
        self.message = message

    def detect(self, frame, timestamp_s):
        return []

    def close(self):
        return None


class App:
    def __init__(self, force_simulated: bool = False) -> None:
        pygame.init()
        theme.font.cache_clear()
        pygame.display.set_caption("Camera Steering System")
        self.window = pygame.display.set_mode(WINDOW_SIZE)
        self.clock = pygame.time.Clock()
        self.running = True
        self.force_simulated = force_simulated

        self.settings_store = SettingsStore()
        self.settings: Settings = self.settings_store.load()
        self.calibration_store = CalibrationStore()
        self.calibration: CalibrationData | None = self.calibration_store.load()
        self.pedal_calibration_store = PedalCalibrationStore()
        self.pedal_calibration: PedalCalibration | None = self.pedal_calibration_store.load()
        self.diagnostics = DiagnosticRecorder()

        self.input = InputManager(self.settings.key_mapping, self.settings.steering_key_threshold)
        self.input.set_mode(self.settings.control_mode)
        self.game = RacingGame(seed=None)
        self.last_control: ControlFrame = NEUTRAL
        self.detector_error = ""
        self.pipeline: TrackingPipeline | None = None
        self._toast_text = ""
        self._toast_until = 0.0
        self._snapshot: TrackingSnapshot = TrackingSnapshot()
        self._events: list[str] = []
        self._transition_from: pygame.Surface | None = None
        self._transition_started = 0.0

        self.screens = self._create_screens()
        self.current = "home"
        self.screens[self.current].enter()
        self._home_button = Button(pygame.Rect(40, 30, 120, 36), "< Home",
                                   lambda: self.goto("home"), size=18)
        self.build_tracking()

    # -------------------------------------------------------------- lifecycle
    def _create_screens(self) -> dict:
        from ui.screens.calibration_screen import CalibrationScreen
        from ui.screens.camera_setup import CameraSetupScreen
        from ui.screens.driving_screen import DrivingScreen
        from ui.screens.external_screen import ExternalScreen
        from ui.screens.gesture_test_screen import GestureTestScreen
        from ui.screens.gestures_screen import GesturesScreen
        from ui.screens.home import HomeScreen
        from ui.screens.pedal_calibration_screen import PedalCalibrationScreen
        from ui.screens.settings_screen import SettingsScreen

        return {
            "home": HomeScreen(self),
            "camera": CameraSetupScreen(self),
            "calibration": CalibrationScreen(self),
            "gestures": GesturesScreen(self),
            "gesture_test": GestureTestScreen(self),
            PEDAL_CALIBRATION: PedalCalibrationScreen(self),
            "drive": DrivingScreen(self),
            "external": ExternalScreen(self),
            "settings": SettingsScreen(self),
        }

    @property
    def snapshot(self) -> TrackingSnapshot:
        return self._snapshot

    @property
    def frame_events(self) -> list[str]:
        """One-shot gesture events (pause, resume, recalibrate) of the current frame."""
        return list(self._events)

    def uses_simulated_camera(self) -> bool:
        return self.force_simulated or self.settings.camera_source == "simulated"

    def build_tracking(self) -> None:
        """(Re)create camera, detector and pipeline from the current settings."""
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None
        s = self.settings
        if self.uses_simulated_camera():
            capture = SimulatedCapture(width=s.camera_width, height=s.camera_height)
            detector = SimulatedHandDetector("demo")
            self.detector_error = ""
        else:
            capture = CameraCapture(index=s.camera_index, width=s.camera_width,
                                    height=s.camera_height)
            try:
                detector = HandLandmarkDetector(hand_model_path())
                self.detector_error = ""
            except HandModelError as exc:
                detector = UnavailableDetector(str(exc))
                self.detector_error = str(exc)
                log.error("Hand tracking unavailable: %s", exc)
        self.pipeline = TrackingPipeline(capture, detector, s, self.calibration,
                                         on_calibrated=self.save_calibration,
                                         pedal_calibration=self.pedal_calibration,
                                         on_pedal_calibrated=self.save_pedal_calibration)
        self.pipeline.start()

    def shutdown(self) -> None:
        """Release every control, stop threads and persist settings. Safe to call twice."""
        try:
            self.input.shutdown()
        except Exception:
            log.exception("Input shutdown failed")
        try:
            self.diagnostics.stop()
        except OSError:
            log.exception("Stopping the diagnostic export failed")
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                log.exception("Pipeline shutdown failed")
            self.pipeline = None
        try:
            self.settings_store.save(self.settings)
        except OSError:
            log.exception("Could not save settings")
        pygame.quit()
        theme.font.cache_clear()   # cached fonts belong to the pygame session that just ended

    # ------------------------------------------------------------- navigation
    def goto(self, name: str) -> None:
        if name == self.current:
            return
        # keep the last picture of the old screen to cross-fade from it
        self._transition_from = self.window.copy()
        self._transition_started = time.monotonic()
        self.screens[self.current].leave()
        self.current = name
        self.screens[name].enter()

    def transition_progress(self, now: float | None = None) -> float:
        """0..1 progress of the cross-fade; 1.0 when no transition is running."""
        if self._transition_from is None:
            return 1.0
        now = time.monotonic() if now is None else now
        return min(1.0, max(0.0, (now - self._transition_started) / TRANSITION_S))

    @property
    def transition_active(self) -> bool:
        return self.transition_progress() < 1.0

    def _end_transition_if_done(self) -> None:
        if self._transition_from is not None and not self.transition_active:
            self._transition_from = None

    def toast(self, text: str, seconds: float = 3.0) -> None:
        self._toast_text = text
        self._toast_until = time.monotonic() + seconds

    # --------------------------------------------------------- shared actions
    def save_settings(self) -> None:
        """Persist settings and push them to the live pipeline and input manager."""
        try:
            self.settings_store.save(self.settings)
        except OSError as exc:
            self.toast(f"Could not save settings: {exc}")
        if self.pipeline is not None:
            self.pipeline.apply_settings(self.settings)
        self.input.set_mode(self.settings.control_mode)
        self.input.configure(self.settings.key_mapping, self.settings.steering_key_threshold)

    def save_calibration(self, data: CalibrationData) -> None:
        self.calibration = data
        try:
            self.calibration_store.save(data)
            self.toast("Calibration saved")
        except OSError as exc:
            self.toast(f"Calibration not saved: {exc}")

    def toggle_diagnostic_recording(self) -> str:
        """Start or stop the local numerical export. Returns a short status message."""
        if self.diagnostics.recording:
            path = self.diagnostics.stop()
            message = f"Diagnostic export saved: {path.name} ({self.diagnostics.lines} frames)"
        else:
            try:
                path = self.diagnostics.start()
                message = f"Recording diagnostics to {path.name}"
            except OSError as exc:
                message = f"Could not start diagnostic export: {exc}"
        self.toast(message)
        return message

    def save_pedal_calibration(self, data: PedalCalibration) -> None:
        self.pedal_calibration = data
        try:
            self.pedal_calibration_store.save(data)
            self.toast("Pedal calibration saved")
        except OSError as exc:
            self.toast(f"Pedal calibration not saved: {exc}")

    def delete_pedal_calibration(self) -> None:
        self.pedal_calibration = None
        self.pedal_calibration_store.delete()
        if self.pipeline is not None:
            self.pipeline.set_pedal_calibration(None)
        self.toast("Pedal calibration deleted")

    def delete_calibration(self) -> None:
        self.calibration = None
        self.calibration_store.delete()
        if self.pipeline is not None:
            self.pipeline.set_calibration(None)
        self.toast("Calibration deleted")

    # ------------------------------------------------------------------ loop
    def run(self) -> None:
        try:
            while self.running:
                dt = self.clock.tick(FPS) / 1000.0
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                        continue
                    if self._home_button.handle(event) if self.current != "home" else False:
                        continue
                    if self.screens[self.current].handle_event(event):
                        continue
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE \
                            and self.current != "home":
                        self.goto("home")

                self._snapshot = self.pipeline.snapshot()
                self._events = self.pipeline.pop_events()
                self.diagnostics.record(self._snapshot, self._events)
                in_test = self.current in (GESTURE_TEST, PEDAL_CALIBRATION)
                if "recalibrate" in self._events and self.current not in (
                        "calibration", GESTURE_TEST, PEDAL_CALIBRATION):
                    self.goto("calibration")
                control = self._control_frame(self._snapshot, self._events)
                # the gesture test only observes: nothing reaches the game or the keyboard
                sent = NEUTRAL if in_test else control
                self.last_control = self.input.dispatch(sent)
                self.screens[self.current].update(dt, self._snapshot, control)

                self.draw()
                pygame.display.flip()
        except Exception:
            log.exception("Fatal error in the main loop")
            raise
        finally:
            self.shutdown()

    @staticmethod
    def _control_frame(snap: TrackingSnapshot, events: list[str]) -> ControlFrame:
        base = snap.controls
        return ControlFrame(steering=base.steering, throttle=base.throttle, brake=base.brake,
                            tracking_ok=base.tracking_ok,
                            pause="pause" in events, resume="resume" in events)

    # ------------------------------------------------------------------ drawing
    def draw(self) -> None:
        surface = self.window
        surface.fill(theme.BG)
        self._draw_header(surface)
        self.screens[self.current].draw(surface, self._snapshot)
        if self.current != "home":
            self._home_button.draw(surface)
        if self._transition_from is not None:
            fade = 1.0 - ease_out_cubic(self.transition_progress())
            if fade > 0.0:
                self._transition_from.set_alpha(int(255 * fade))
                surface.blit(self._transition_from, (0, 0), special_flags=0)
                self._transition_from.set_alpha(None)
            self._end_transition_if_done()
        if self._toast_text and time.monotonic() < self._toast_until:
            text = theme.font(20, bold=True).render(self._toast_text, True, theme.TEXT)
            box = text.get_rect(center=(WINDOW_SIZE[0] // 2, WINDOW_SIZE[1] - 30)).inflate(40, 18)
            pygame.draw.rect(surface, theme.PANEL_HI, box, border_radius=10)
            surface.blit(text, text.get_rect(center=box.center))

    def _draw_header(self, surface) -> None:
        pygame.draw.rect(surface, theme.BG_TOP, (0, 0, WINDOW_SIZE[0], HEADER_H))
        pygame.draw.line(surface, theme.BORDER, (0, HEADER_H - 1), (WINDOW_SIZE[0], HEADER_H - 1))
        pygame.draw.rect(surface, theme.ACCENT, (0, 0, WINDOW_SIZE[0], 3))
        screen_title = self.screens[self.current].title
        if self.current == "home":
            self._draw_logo(surface, (40, 48))
            draw_text(surface, screen_title, (96, 48), 26, theme.TEXT, bold=True, anchor="midleft")
        else:
            draw_text(surface, screen_title, (180, 48), 26, theme.TEXT, bold=True, anchor="midleft")

        snap = self._snapshot
        pills = [
            (self._camera_text(), self._camera_colour()),
            (self._tracking_text(), theme.status_colour(snap.status)),
            ("Calibrated" if self.calibration else "Not calibrated",
             theme.GOOD if self.calibration else theme.WARN),
            (self._mode_text(), theme.INFO if self.input.mode == EXTERNAL else theme.MUTED),
        ]
        x = WINDOW_SIZE[0] - 40
        for text, colour in reversed(pills):
            width = theme.font(15, bold=True).size(text)[0] + 40
            x -= width
            draw_pill(surface, pygame.Rect(x, 36, width, 30), text, colour)
            x -= 10

    @staticmethod
    def _draw_logo(surface, centre) -> None:
        """Brand mark: a steering-wheel ring with a red top marker."""
        cx, cy = centre
        pygame.draw.circle(surface, theme.ACCENT, (cx, cy), 22, 4)
        pygame.draw.circle(surface, theme.TEXT_DIM, (cx, cy), 22, 1)
        pygame.draw.line(surface, theme.ACCENT, (cx, cy - 20), (cx, cy - 9), 4)
        pygame.draw.line(surface, theme.TEXT_DIM, (cx - 16, cy + 10), (cx - 7, cy + 2), 3)
        pygame.draw.line(surface, theme.TEXT_DIM, (cx + 16, cy + 10), (cx + 7, cy + 2), 3)
        pygame.draw.circle(surface, theme.TEXT_DIM, (cx, cy), 4)

    def _camera_text(self) -> str:
        if self.uses_simulated_camera():
            return "Simulated camera"
        if self.pipeline is None:
            return "Camera off"
        return "Camera ready" if self.pipeline.camera_status == "connected" else "Camera issue"

    def _camera_colour(self):
        if self.uses_simulated_camera():
            return theme.INFO
        if self.pipeline is None:
            return theme.MUTED
        return theme.GOOD if self.pipeline.camera_status == "connected" else theme.BAD

    def _tracking_text(self) -> str:
        return {
            "tracking": "Tracking",
            "one_hand": "One hand",
            "no_hands": "No hands",
            "needs_calibration": "Needs calibration",
            "calibrating": "Calibrating",
            "camera_missing": "No camera",
            "error": "Error",
        }.get(self._snapshot.status, "Starting")

    def _mode_text(self) -> str:
        if self.input.mode == EXTERNAL:
            return "External ARMED" if self.input.armed else "External (disarmed)"
        return "Built-in simulator"
