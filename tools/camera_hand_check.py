"""Live webcam hand-detection check with a preview window.

    python tools/camera_hand_check.py [seconds] [camera_index]

Shows the mirrored webcam feed with the detected hand landmarks, the hand
count, FPS, detection latency, the two-hand steering angle and a wheel
indicator. Press Q or ESC (or close the window) to stop early. The run also
ends after ``seconds``.

Nothing is saved, recorded or transmitted. Frames exist only in memory while
they are processed and are discarded afterwards. On exit the webcam is released
and all OpenCV windows are closed. Summary statistics are printed to the
terminal.
"""
from __future__ import annotations

import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core.hand_tracking import HandLandmarkDetector  # noqa: E402
from core.landmarks import assign_sides  # noqa: E402
from core.steering import wheel_angle_deg  # noqa: E402
from utils.paths import hand_model_path  # noqa: E402

WINDOW = "Camera Steering - hand check (Q / ESC to close)"
ESC_KEY = 27

# MediaPipe hand skeleton: wrist-to-finger chains.
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # little
    (0, 17),                                 # palm base
]
HAND_COLOURS = [(80, 200, 255), (255, 160, 80)]  # BGR, one per hand slot


def _draw_hand(frame: np.ndarray, points_px: np.ndarray, colour: tuple[int, int, int]) -> None:
    for a, b in CONNECTIONS:
        cv2.line(frame, tuple(points_px[a]), tuple(points_px[b]), colour, 2, cv2.LINE_AA)
    for x, y in points_px:
        cv2.circle(frame, (int(x), int(y)), 4, colour, -1, cv2.LINE_AA)


def _draw_wheel(panel: np.ndarray, angle_deg: float | None, centre: tuple[int, int],
                radius: int) -> None:
    """Steering wheel indicator. Rotates clockwise for positive angles, like the app."""
    cv2.circle(panel, centre, radius, (200, 200, 200), 3, cv2.LINE_AA)
    cv2.circle(panel, centre, 6, (200, 200, 200), -1, cv2.LINE_AA)
    if angle_deg is None:
        cv2.putText(panel, "no two hands", (centre[0] - 70, centre[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1, cv2.LINE_AA)
        return
    shown = max(-90.0, min(90.0, angle_deg))
    rad = math.radians(shown)
    tip = (int(centre[0] + radius * math.sin(rad)), int(centre[1] - radius * math.cos(rad)))
    cv2.line(panel, centre, tip, (80, 220, 120), 5, cv2.LINE_AA)
    cv2.putText(panel, f"{shown:+.0f} deg", (centre[0] - 50, centre[1] + radius + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 220, 120), 2, cv2.LINE_AA)


def _window_closed() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def main(seconds: float = 10.0, index: int = 0) -> int:
    detector = HandLandmarkDetector(hand_model_path(), max_hands=2)
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print(f"Camera {index} could not be opened.")
        detector.close()
        return 1

    counts: Counter[int] = Counter()
    latencies: list[float] = []
    angles: list[float] = []
    bad_landmarks = 0
    frames = 0
    stopped_by = "duration"
    start = time.time()
    last_frame_time = start
    fps = 0.0
    window_open = False
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        window_open = True
        while time.time() - start < seconds:
            ok, raw = cap.read()
            if not ok:
                continue
            frames += 1
            frame = cv2.flip(raw, 1)  # mirror, as the app does; landmarks then line up

            t = time.perf_counter()
            hands = detector.detect(frame, time.time() - start)
            latency_ms = (time.perf_counter() - t) * 1000.0
            latencies.append(latency_ms / 1000.0)
            counts[len(hands)] += 1
            h, w = frame.shape[:2]

            for hand in hands:
                xy = hand.points[:, :2]
                if hand.points.shape != (21, 3) or not ((xy >= -0.2) & (xy <= 1.2)).all():
                    bad_landmarks += 1

            left, right = assign_sides(hands)
            angle = None
            if left is not None and right is not None:
                angle = wheel_angle_deg(left.palm_xy, right.palm_xy, aspect=w / h)
                angles.append(angle)

            for slot, hand in enumerate(hands):
                px = np.column_stack([hand.points[:, 0] * w, hand.points[:, 1] * h]).astype(int)
                _draw_hand(frame, px, HAND_COLOURS[slot % len(HAND_COLOURS)])
                label = hand.label or "hand"
                cv2.putText(frame, label, (int(px[0, 0]) - 20, int(px[0, 1]) + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, HAND_COLOURS[slot % 2], 2, cv2.LINE_AA)

            now = time.time()
            instant = 1.0 / max(now - last_frame_time, 1e-6)
            fps = instant if fps == 0.0 else 0.9 * fps + 0.1 * instant
            last_frame_time = now

            # Overlay panel with stats and steering indicator on the right.
            panel = np.full((h, 220, 3), 28, dtype=np.uint8)
            stats = [
                f"Hands: {len(hands)}",
                f"FPS: {fps:4.1f}",
                f"Latency: {latency_ms:5.1f} ms",
                f"Angle: {angle:+.1f} deg" if angle is not None else "Angle: --",
            ]
            for i, text in enumerate(stats):
                cv2.putText(panel, text, (12, 30 + i * 28), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (230, 230, 230), 1, cv2.LINE_AA)
            _draw_wheel(panel, angle, (110, 300), 80)
            cv2.putText(panel, "Q / ESC: close", (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (150, 150, 150), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, np.hstack([frame, panel]))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), ESC_KEY):
                stopped_by = "Q/ESC"
                break
            if _window_closed():
                stopped_by = "window closed"
                break
    finally:
        cap.release()
        detector.close()
        if window_open:
            cv2.destroyAllWindows()
            for _ in range(5):  # let the GUI process the close events
                cv2.waitKey(1)

    elapsed = max(time.time() - start, 1e-6)
    print(f"stopped by: {stopped_by}")
    print(f"frames: {frames}  (~{frames / elapsed:.1f} fps)")
    print(f"hands per frame: 0={counts[0]}  1={counts[1]}  2={counts[2]}")
    if latencies:
        latencies.sort()
        print(f"detection latency median: {latencies[len(latencies) // 2] * 1000:.1f} ms")
    print(f"implausible landmark sets: {bad_landmarks}")
    if angles:
        angles.sort()
        print(f"two-hand angle (deg): median {angles[len(angles) // 2]:.1f}, "
              f"min {angles[0]:.1f}, max {angles[-1]:.1f}")
    else:
        print("two-hand angle: no frames with two hands")
    return 0


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    sys.exit(main(secs, idx))
