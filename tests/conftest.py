"""Test configuration: make the project packages importable and keep all
persistent files inside a temporary folder (never touch the real user data)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


@pytest.fixture(autouse=True)
def isolated_user_data(tmp_path, monkeypatch):
    data_dir = tmp_path / "user_data"
    monkeypatch.setenv("CSS_DATA_DIR", str(data_dir))
    return data_dir


class FakeClock:
    """Deterministic clock for time-dependent logic."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()
