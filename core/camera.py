"""Webcam capture on its own thread.

The capture thread always keeps only the newest frame, so processing never
builds up latency. Disconnects are detected from repeated read failures; the
thread then releases the device and retries opening it with a back-off.
"""
from __future__ import annotations

import logging
import os
import threading
import time

import numpy as np

log = logging.getLogger(__name__)

CONNECTED = "connected"
CONNECTING = "connecting"
DISCONNECTED = "disconnected"

READ_FAILURES_BEFORE_DISCONNECT = 15
RETRY_DELAY_S = 1.5


def _open_capture(index: int, width: int, height: int):
    import cv2

    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low where supported
    return cap


def probe_cameras(max_index: int = 4) -> list[int]:
    """Return indices of cameras that open successfully (may take a few seconds)."""
    found: list[int] = []
    for index in range(max_index + 1):
        cap = _open_capture(index, 640, 480)
        if cap is not None:
            found.append(index)
            cap.release()
    return found


class CameraCapture:
    """Background frame grabber. ``latest()`` returns (mirrored BGR frame, frame id)."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480) -> None:
        self.index = index
        self.width = width
        self.height = height
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._status = CONNECTING
        self._message = "Opening camera..."
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -------------------------------------------------------------- public API
    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def message(self) -> str:
        with self._lock:
            return self._message

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="camera-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def latest(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            return self._frame, self._frame_id

    # ---------------------------------------------------------------- internals
    def _set_status(self, status: str, message: str) -> None:
        with self._lock:
            self._status = status
            self._message = message

    def _run(self) -> None:
        cap = None
        failures = 0
        try:
            while not self._stop.is_set():
                if cap is None:
                    self._set_status(CONNECTING, f"Opening camera {self.index}...")
                    cap = _open_capture(self.index, self.width, self.height)
                    if cap is None:
                        self._set_status(DISCONNECTED,
                                         f"Camera {self.index} not available. Check the USB "
                                         "connection or choose another camera in Camera Setup.")
                        self._stop.wait(RETRY_DELAY_S)
                        continue
                    failures = 0
                    self._set_status(CONNECTED, f"Camera {self.index} connected")
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= READ_FAILURES_BEFORE_DISCONNECT:
                        log.warning("Camera %s stopped delivering frames; reconnecting", self.index)
                        cap.release()
                        cap = None
                        self._set_status(DISCONNECTED, "Camera disconnected - trying to reconnect...")
                        self._stop.wait(RETRY_DELAY_S)
                    else:
                        time.sleep(0.01)
                    continue
                failures = 0
                mirrored = np.ascontiguousarray(frame[:, ::-1])  # mirror: user sees themselves
                with self._lock:
                    self._frame = mirrored
                    self._frame_id += 1
        except Exception as exc:  # never let the thread die silently
            log.exception("Camera thread failed")
            self._set_status(DISCONNECTED, f"Camera error: {exc}")
        finally:
            if cap is not None:
                cap.release()
