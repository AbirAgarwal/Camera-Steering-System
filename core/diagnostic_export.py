"""Local numerical export of gesture recognition during a diagnostic session.

One JSON object per line, one line per camera frame. It records numbers, labels
and reasons only: wrist and palm coordinates, raises, thresholds, timers,
candidates, the winning pedal, throttle and brake. It never records camera
images, video or the full hand landmark arrays, and nothing leaves this machine.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import IO

from core.tracking_pipeline import TrackingSnapshot
from utils.paths import diagnostics_dir

FORMAT_VERSION = 1


def _hand_record(diag) -> dict:
    return {
        "side": diag.side,
        "source": diag.source,
        "wrist_xy": [round(v, 4) for v in diag.wrist_xy],
        "palm_xy": [round(v, 4) for v in diag.palm_xy],
        "pose": diag.pose,
        "raise": None if diag.raise_fraction is None else round(diag.raise_fraction, 4),
        "expected_y": None if diag.expected_y is None else round(diag.expected_y, 4),
        "detector_score": round(diag.detector_score, 4),
        "recognised": list(diag.recognised),
        "reason": diag.reason,
    }


class DiagnosticRecorder:
    """Writes one line per new camera frame while recording is on."""

    def __init__(self, folder: Path | None = None) -> None:
        self._folder = folder
        self._file: IO[str] | None = None
        self._path: Path | None = None
        self._last_frame = -1
        self.lines = 0

    @property
    def recording(self) -> bool:
        return self._file is not None

    @property
    def path(self) -> Path | None:
        return self._path

    def start(self) -> Path:
        if self._file is not None:
            return self._path
        folder = self._folder or diagnostics_dir()
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._path = folder / f"gesture_diagnostics_{stamp}.jsonl"
        self._file = self._path.open("w", encoding="utf-8")
        self._last_frame = -1
        self.lines = 0
        self._write({"type": "session_start", "format": FORMAT_VERSION,
                     "started": datetime.now().isoformat(timespec="seconds")})
        return self._path

    def stop(self) -> Path | None:
        if self._file is None:
            return None
        self._write({"type": "session_end", "lines": self.lines})
        self._file.close()
        self._file = None
        return self._path

    def record(self, snap: TrackingSnapshot, events: list[str] | None = None) -> bool:
        """Record one frame. Returns False when nothing was written (not recording,
        or the same camera frame as last time)."""
        if self._file is None or snap.frame_id == self._last_frame:
            return False
        self._last_frame = snap.frame_id
        self._write({
            "type": "frame",
            "t": round(time.monotonic(), 4),
            "frame_id": snap.frame_id,
            "status": snap.status,
            "fps": round(snap.fps, 1),
            "hands_visible": snap.hands_visible,
            "events": list(events or []),
            "hands": [_hand_record(d) for d in snap.hand_diag],
            "live": snap.live,
            "steering": round(snap.steering, 4),
            "throttle": round(snap.throttle, 4),
            "brake": round(snap.brake, 4),
        })
        self.lines += 1
        return True

    def _write(self, record: dict) -> None:
        self._file.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._file.flush()
