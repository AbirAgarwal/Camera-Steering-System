"""Camera setup: source, webcam index, resolution, preview and camera scanning."""
from __future__ import annotations

import threading

import pygame

from core.camera import probe_cameras
from core.tracking_pipeline import TrackingSnapshot
from ui import theme
from ui.components.camera_preview import CameraPreview
from ui.components.widgets import Button, Choice, Toggle, draw_panel, draw_text
from ui.screens.base import Screen

RESOLUTIONS = [("640 x 360", (640, 360)), ("640 x 480", (640, 480)),
               ("960 x 540", (960, 540)), ("1280 x 720", (1280, 720))]
SOURCES = [("Webcam (MediaPipe)", "camera"), ("Simulated (no camera)", "simulated")]
INDICES = [(f"Camera {i}", i) for i in range(5)]


class CameraSetupScreen(Screen):
    name = "camera"
    title = "Camera Setup"

    def __init__(self, app) -> None:
        super().__init__(app)
        self._preview = CameraPreview()
        self._scan_state = "Not scanned yet"
        self._scanning = False
        self._pending: dict = {}

    def build(self) -> None:
        s = self.app.settings
        self._pending = {
            "camera_source": s.camera_source,
            "camera_index": s.camera_index,
            "camera_width": s.camera_width,
            "camera_height": s.camera_height,
        }
        left = pygame.Rect(40, 120, 520, 560)
        self.left = left
        y = left.y + 60
        self.widgets += [
            Choice(pygame.Rect(left.x + 20, y, 480, 44), "Source", SOURCES,
                   s.camera_source, self._set("camera_source")),
            Choice(pygame.Rect(left.x + 20, y + 56, 480, 44), "Webcam", INDICES,
                   s.camera_index, self._set("camera_index")),
            Choice(pygame.Rect(left.x + 20, y + 112, 480, 44), "Resolution", RESOLUTIONS,
                   (s.camera_width, s.camera_height), self._set_resolution),
            Toggle(pygame.Rect(left.x + 20, y + 168, 480, 40), "Show camera preview",
                   s.camera_preview, self._toggle_preview),
            Button(pygame.Rect(left.x + 20, y + 230, 230, 46), "Scan cameras",
                   self.scan, size=18),
            Button(pygame.Rect(left.x + 270, y + 230, 230, 46), "Apply & restart",
                   self.apply, primary=True, size=18),
        ]

    # ---------------------------------------------------------------- actions
    def _set(self, key: str):
        def handler(value):
            self._pending[key] = value
        return handler

    def _set_resolution(self, value):
        self._pending["camera_width"], self._pending["camera_height"] = value

    def _toggle_preview(self, value: bool) -> None:
        self.app.settings.camera_preview = value
        self.app.save_settings()

    def apply(self) -> None:
        s = self.app.settings
        s.camera_source = self._pending["camera_source"]
        s.camera_index = int(self._pending["camera_index"])
        s.camera_width = int(self._pending["camera_width"])
        s.camera_height = int(self._pending["camera_height"])
        self.app.save_settings()
        self.app.build_tracking()
        self.app.toast("Tracking restarted with the new camera settings")

    def scan(self) -> None:
        if self._scanning:
            return
        self._scanning = True
        self._scan_state = "Scanning cameras (this can take a few seconds)..."

        def worker():
            try:
                found = probe_cameras(4)
                self._scan_state = ("Cameras found: " + ", ".join(map(str, found))) if found \
                    else "No cameras found. Connect a webcam and check that no other app uses it."
            except Exception as exc:  # pragma: no cover - hardware specific
                self._scan_state = f"Scan failed: {exc}"
            finally:
                self._scanning = False

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------ drawing
    def draw(self, surface, snap: TrackingSnapshot) -> None:
        draw_panel(surface, self.left, "Source & camera")
        super().draw(surface, snap)
        y = self.left.bottom - 150
        draw_text(surface, self._scan_state, (self.left.x + 20, y), 17, theme.TEXT)
        draw_text(surface, "Changes take effect after 'Apply & restart'.",
                  (self.left.x + 20, y + 30), 16, theme.MUTED)

        info = pygame.Rect(600, 120, 640, 560)
        draw_panel(surface, info, "Live camera")
        frame, fid = (snap.preview, snap.frame_id)
        preview_rect = pygame.Rect(info.x + 20, info.y + 50, 600, 450)
        if self.app.settings.camera_preview or snap.preview is not None:
            self._preview.draw(surface, preview_rect, frame, fid, snap.hand_points,
                               self.app.pipeline.camera_message if self.app.pipeline else "")
        else:
            draw_text(surface, "Preview is off", preview_rect.center, 20, theme.MUTED,
                      anchor="center")
        pipeline = self.app.pipeline
        message = pipeline.camera_message if pipeline else "Not started"
        draw_text(surface, f"Camera: {message}", (info.x + 20, info.bottom - 56), 17, theme.TEXT)
        error = self.app.detector_error
        if error:
            draw_text(surface, error, (info.x + 20, info.bottom - 30), 15, theme.BAD)
        else:
            draw_text(surface, f"Tracking: {snap.status}   fps {snap.fps:.0f}",
                      (info.x + 20, info.bottom - 30), 15, theme.MUTED)
