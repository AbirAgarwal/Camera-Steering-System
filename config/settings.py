"""Application settings: defaults, validation and local JSON persistence.

Settings are validated on load. Out-of-range values are clamped, unknown keys
are ignored and a corrupt file falls back to defaults instead of crashing.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from utils.mathx import clamp
from utils.paths import settings_path

log = logging.getLogger(__name__)

GESTURE_DEFAULTS: dict[str, dict[str, Any]] = {
    "accelerate": {"enabled": True, "delay": 0.25},
    "brake": {"enabled": True, "delay": 0.25},
    "pause": {"enabled": True, "delay": 0.60},
    "resume": {"enabled": True, "delay": 0.50},
    "recalibrate": {"enabled": True, "delay": 2.00},
}

KEY_DEFAULTS: dict[str, str] = {
    "steer_left": "a",
    "steer_right": "d",
    "accelerate": "w",
    "brake": "s",
    "pause": "p",
}

# name -> (min, max) for numeric settings
RANGES: dict[str, tuple[float, float]] = {
    "camera_index": (0, 9),
    "camera_width": (160, 1920),
    "camera_height": (120, 1080),
    "steering_sensitivity": (0.2, 3.0),
    "steering_smoothing": (0.0, 0.95),
    "dead_zone": (0.0, 0.4),
    "gesture_sensitivity": (0.5, 2.0),
    "steering_key_threshold": (0.02, 0.9),
    "wheel_max_angle_deg": (90.0, 1080.0),
}
GESTURE_DELAY_RANGE = (0.05, 5.0)
CAMERA_SOURCES = ("camera", "simulated")
CONTROL_MODES = ("builtin", "external")


@dataclass
class Settings:
    camera_source: str = "camera"
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_preview: bool = True
    show_virtual_wheel: bool = True
    steering_sensitivity: float = 1.0
    steering_smoothing: float = 0.5
    dead_zone: float = 0.08
    gesture_sensitivity: float = 1.0
    gestures: dict = field(default_factory=lambda: copy.deepcopy(GESTURE_DEFAULTS))
    key_mapping: dict = field(default_factory=lambda: dict(KEY_DEFAULTS))
    control_mode: str = "builtin"
    steering_key_threshold: float = 0.15
    wheel_max_angle_deg: float = 540.0

    def copy(self) -> "Settings":
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: copy.deepcopy(getattr(self, f.name)) for f in fields(self)}


def _coerce_number(value: Any, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return clamp(number, low, high)


def _sanitize_gestures(raw: Any) -> dict[str, dict[str, Any]]:
    result = copy.deepcopy(GESTURE_DEFAULTS)
    if not isinstance(raw, dict):
        return result
    for name, defaults in GESTURE_DEFAULTS.items():
        entry = raw.get(name)
        if not isinstance(entry, dict):
            continue
        result[name]["enabled"] = bool(entry.get("enabled", defaults["enabled"]))
        result[name]["delay"] = _coerce_number(
            entry.get("delay", defaults["delay"]), defaults["delay"], *GESTURE_DELAY_RANGE
        )
    return result


def _sanitize_keys(raw: Any) -> dict[str, str]:
    result = dict(KEY_DEFAULTS)
    if not isinstance(raw, dict):
        return result
    for action in KEY_DEFAULTS:
        value = raw.get(action)
        if isinstance(value, str) and value.strip():
            result[action] = value.strip().lower()
    values = list(result.values())
    if len(set(values)) != len(values):
        log.warning("Duplicate key bindings found in settings; restoring defaults")
        return dict(KEY_DEFAULTS)
    return result


def sanitize_settings(data: dict[str, Any]) -> Settings:
    """Build a valid Settings object from arbitrary (possibly broken) data."""
    base = Settings()
    if not isinstance(data, dict):
        return base
    for name, (low, high) in RANGES.items():
        default = getattr(base, name)
        value = _coerce_number(data.get(name, default), default, low, high)
        setattr(base, name, int(round(value)) if isinstance(default, int) else value)
    base.camera_source = data.get("camera_source", base.camera_source)
    if base.camera_source not in CAMERA_SOURCES:
        base.camera_source = "camera"
    base.control_mode = data.get("control_mode", base.control_mode)
    if base.control_mode not in CONTROL_MODES:
        base.control_mode = "builtin"
    for flag in ("camera_preview", "show_virtual_wheel"):
        value = data.get(flag, getattr(base, flag))
        setattr(base, flag, bool(value))
    base.gestures = _sanitize_gestures(data.get("gestures"))
    base.key_mapping = _sanitize_keys(data.get("key_mapping"))
    return base


class SettingsStore:
    """Loads and saves Settings as JSON with atomic writes."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else settings_path()

    def load(self) -> Settings:
        if not self.path.exists():
            return Settings()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Could not read settings (%s); using defaults", exc)
            return Settings()
        return sanitize_settings(data)

    def save(self, settings: Settings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(sanitize_settings(settings.to_dict()).to_dict(), indent=2)
        fd, tmp_name = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, self.path)
        except OSError:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise
