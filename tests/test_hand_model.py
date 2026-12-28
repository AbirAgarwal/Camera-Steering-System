"""Real MediaPipe hand landmarker checks. Skipped unless the model file exists
(run ``python tools/setup_model.py`` once).

These check that the model loads and runs in VIDEO mode on this machine. They
cannot prove detection accuracy, which needs real hand footage.
"""
from __future__ import annotations

import numpy as np
import pytest

from utils.paths import hand_model_path

pytestmark = pytest.mark.skipif(not hand_model_path().exists(),
                                reason="hand model not downloaded (tools/setup_model.py)")


def test_model_loads_and_runs_on_blank_frames():
    from core.hand_tracking import HandLandmarkDetector

    detector = HandLandmarkDetector(hand_model_path())
    try:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for i in range(5):
            assert detector.detect(frame, 1.0 + i / 30) == []
    finally:
        detector.close()


def test_timestamps_do_not_need_to_be_strictly_increasing():
    from core.hand_tracking import HandLandmarkDetector

    detector = HandLandmarkDetector(hand_model_path())
    try:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        detector.detect(frame, 5.0)
        assert detector.detect(frame, 5.0) == []   # same timestamp: bumped internally
    finally:
        detector.close()


def test_missing_model_raises_clear_error(tmp_path):
    from core.hand_tracking import HandLandmarkDetector, HandModelError

    with pytest.raises(HandModelError, match="setup_model"):
        HandLandmarkDetector(tmp_path / "nope.task")
