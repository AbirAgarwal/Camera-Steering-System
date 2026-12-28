"""Check that the dependencies import and the hand model is present.

    python main.py --check
"""
from __future__ import annotations

import importlib
import sys

from utils.paths import hand_model_path

REQUIRED = [
    ("numpy", "numpy"),
    ("cv2", "opencv-python"),
    ("mediapipe", "mediapipe"),
    ("pygame", "pygame"),
    ("pyautogui", "pyautogui"),
]


def run_checks() -> int:
    ok = True
    print(f"Python {sys.version.split()[0]}")
    for module, package in REQUIRED:
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, "__version__", None) or getattr(getattr(mod, "version", None), "ver", "")
            print(f"  [ok] {package} {version}")
        except Exception as exc:  # ImportError, or a broken native library
            ok = False
            print(f"  [missing] {package}: {exc}  -> pip install -r requirements.txt")
    model = hand_model_path()
    if not model.exists():
        ok = False
        print(f"  [missing] hand model: {model}  -> python tools/setup_model.py")
    else:
        # Loading the landmarker is the only real test: a file can exist and still
        # fail to load when the native MediaPipe runtime is broken.
        from core.hand_tracking import HandLandmarkDetector, HandModelError
        try:
            HandLandmarkDetector(model).close()
            print(f"  [ok] hand model loads: {model}")
        except HandModelError as exc:
            ok = False
            print(f"  [failed] hand model present but does not load: {exc}")
            print("           Hand tracking is unavailable; the simulated mode still works.")
    print("All checks passed." if ok else "Some checks failed (the simulated mode still works).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run_checks())
