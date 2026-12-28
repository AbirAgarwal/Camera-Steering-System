"""Filesystem locations used by the application.

All user data (settings, calibration, logs) lives in a local folder. Nothing is
uploaded anywhere. The folder can be overridden with the CSS_DATA_DIR
environment variable.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

HAND_MODEL_FILENAME = "hand_landmarker.task"


def user_data_dir() -> Path:
    """Return (and create) the folder holding settings, calibration and logs."""
    override = os.environ.get("CSS_DATA_DIR")
    path = Path(override) if override else PROJECT_ROOT / "user_data"
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_path() -> Path:
    return user_data_dir() / "settings.json"


def calibration_path() -> Path:
    return user_data_dir() / "calibration.json"


def pedal_calibration_path() -> Path:
    """Per-pedal (accelerate / brake) calibration, saved locally only."""
    return user_data_dir() / "pedal_calibration.json"


def logs_dir() -> Path:
    path = user_data_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def hand_model_path() -> Path:
    """MediaPipe hand landmarker model (not bundled; see tools/setup_model.py)."""
    return PROJECT_ROOT / "assets" / "models" / HAND_MODEL_FILENAME


def diagnostics_dir() -> Path:
    """Numerical recognition exports from diagnostic sessions. Local only."""
    path = user_data_dir() / "diagnostics"
    path.mkdir(parents=True, exist_ok=True)
    return path
