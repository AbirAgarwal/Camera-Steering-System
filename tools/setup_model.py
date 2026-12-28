"""Download the MediaPipe hand landmark model into assets/models.

    python tools/setup_model.py

The model is fetched from Google's public MediaPipe model storage. It is not
bundled with this project. Nothing from your webcam is sent anywhere: the
download only pulls the model file down.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.paths import hand_model_path  # noqa: E402

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")


def main() -> int:
    target: Path = hand_model_path()
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"Model already present: {target}")
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand landmarker model from:\n  {MODEL_URL}\nto {target}")
    tmp = target.with_suffix(".part")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response, open(tmp, "wb") as out:
            while chunk := response.read(1 << 16):
                out.write(chunk)
    except OSError as exc:
        print(f"Download failed: {exc}")
        if tmp.exists():
            tmp.unlink()
        return 1
    if tmp.stat().st_size < 1_000_000:
        tmp.unlink()
        print("Downloaded file is unexpectedly small; not installed.")
        return 1
    tmp.replace(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"Installed. SHA-256: {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
