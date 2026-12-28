"""Synthetic hand landmarks.

Used by the tests and by the "simulated camera" mode, so the whole application
(steering, gestures, calibration, simulator, key output) can run without a
webcam or a MediaPipe model. Geometry mirrors real hands closely enough for
the classifiers in gesture_engine to behave as they would on real data.
"""
from __future__ import annotations

import math

import numpy as np

from core.landmarks import Hand

# Finger pose presets (index, middle, ring, pinky extended?)
OPEN_PALM = (True, True, True, True)
FIST = (False, False, False, False)
WHEEL_GRIP = (True, True, False, False)   # fingers loosely curled on the rim

_FINGER_X = (-0.30, -0.10, 0.10, 0.30)  # knuckle spread across the palm, in hand sizes


def synth_hand(wrist_xy: tuple[float, float], fingers_extended=WHEEL_GRIP,
               thumb_extended: bool = False, thumb_up: bool = False,
               size: float = 0.12, score: float = 0.95, label: str = "") -> Hand:
    """Build a 21-point hand whose wrist sits at ``wrist_xy``.

    ``size`` is the hand length in normalised units (y). Fingers point upwards
    on screen (negative y), i.e. a hand held up in front of the camera.
    """
    if len(fingers_extended) != 4:
        raise ValueError("fingers_extended needs four booleans (index..pinky)")
    s = size
    wx, wy = wrist_xy
    pts = np.zeros((21, 3))
    pts[0] = (wx, wy, 0.0)

    # thumb: landmarks 1..4 (CMC, MCP, IP, TIP)
    if thumb_up:
        thumb = [(0.05, -0.10), (0.10, -0.25), (0.20, -0.55), (0.35, -1.20)]
    elif thumb_extended:
        thumb = [(0.05, -0.10), (0.12, -0.25), (0.22, -0.50), (0.38, -0.95)]
    else:
        thumb = [(0.05, -0.10), (0.10, -0.25), (0.15, -0.50), (0.05, -0.30)]
    for i, (dx, dy) in enumerate(thumb, start=1):
        pts[i] = (wx + dx * s, wy + dy * s, 0.0)

    # fingers: (mcp, pip, dip, tip) for index..pinky
    for f, (ox, extended) in enumerate(zip(_FINGER_X, fingers_extended)):
        base = 5 + 4 * f
        mcp = (wx + ox * s, wy - 0.90 * s)
        pip = (mcp[0], mcp[1] - 0.40 * s)
        dip = (mcp[0], pip[1] - 0.25 * s)
        if extended:
            tip = (mcp[0], dip[1] - 0.20 * s)
        else:
            tip = (mcp[0], mcp[1] + 0.10 * s)  # curled back towards the palm
        for k, (x, y) in enumerate((mcp, pip, dip, tip)):
            pts[base + k] = (x, y, 0.0)

    return Hand(points=pts, score=score, label=label)


def wheel_hands(wheel_angle_deg: float, centre: tuple[float, float] = (0.5, 0.5),
                half_span: float = 0.20, aspect: float = 1.6,
                left_fingers=WHEEL_GRIP, right_fingers=WHEEL_GRIP,
                size: float = 0.12) -> tuple[Hand, Hand]:
    """Both hands on a wheel turned by ``wheel_angle_deg``.

    The line between the hands makes exactly that angle when measured with
    ``steering.wheel_angle_deg(left, right, aspect)``.
    """
    theta = math.radians(wheel_angle_deg)
    dx = 2 * half_span * math.cos(theta) / aspect
    dy = 2 * half_span * math.sin(theta)
    cx, cy = centre
    left_xy = (cx - dx / 2, cy - dy / 2)
    right_xy = (cx + dx / 2, cy + dy / 2)
    left = synth_hand(left_xy, left_fingers, size=size, label="Left")
    right = synth_hand(right_xy, right_fingers, size=size, label="Right")
    return left, right


def wheel_reference_y(wheel_angle_deg: float, centre_y: float = 0.5,
                      half_span: float = 0.20) -> tuple[float, float]:
    """Wrist heights (left, right) that ``wheel_hands`` uses for an angle."""
    dy = half_span * math.sin(math.radians(wheel_angle_deg))
    return centre_y - dy, centre_y + dy


def raised_hand(xy: tuple[float, float], fingers_extended=OPEN_PALM,
                thumb_up: bool = False, size: float = 0.12, label: str = "") -> Hand:
    """A hand held up (used for pedal and pause gestures)."""
    return synth_hand(xy, fingers_extended, thumb_extended=thumb_up, thumb_up=thumb_up,
                      size=size, label=label)
