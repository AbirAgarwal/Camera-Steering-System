"""MediaPipe hand landmark detection (Tasks API, VIDEO mode).

The model file (hand_landmarker.task) is not bundled. Run
``python tools/setup_model.py`` once to download it from Google's official
MediaPipe model storage into ``assets/models``.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from core.landmarks import Hand

log = logging.getLogger(__name__)


class HandModelError(RuntimeError):
    """Raised when the hand model is missing or cannot be loaded."""


class HandLandmarkDetector:
    def __init__(self, model_path: Path, max_hands: int = 2, min_detection: float = 0.6,
                 min_presence: float = 0.5, min_tracking: float = 0.5) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise HandModelError(
                f"Hand model not found at {model_path}. Run: python tools/setup_model.py")
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import (HandLandmarker,
                                                        HandLandmarkerOptions,
                                                        RunningMode)
        except ImportError as exc:
            raise HandModelError(f"MediaPipe is not installed correctly: {exc}") from exc

        self._mp = mp
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking,
        )
        try:
            self._landmarker = HandLandmarker.create_from_options(options)
        except Exception as exc:  # corrupt model file, incompatible runtime, ...
            raise HandModelError(f"Could not load the hand model: {exc}") from exc
        self._last_ts_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_s: float) -> list[Hand]:
        import cv2

        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode requires strictly increasing timestamps
        ts_ms = max(int(timestamp_s * 1000), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        result = self._landmarker.detect_for_video(image, ts_ms)

        hands: list[Hand] = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=float)
            label = handedness[0].category_name if handedness else ""
            score = float(handedness[0].score) if handedness else 0.0
            hands.append(Hand(points=points, score=score, label=label))
        return hands

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:  # pragma: no cover - best effort on shutdown
            log.debug("Hand landmarker close failed", exc_info=True)
