"""Hand landmark container and left/right assignment.

Coordinates: x and y are normalised to the (already mirrored) camera frame,
0..1, with y growing downwards. z is MediaPipe's relative depth and is unused.

The frame is mirrored before detection, so the user's right hand appears on
the right of the picture. Hands are therefore assigned to sides by their
horizontal position in that picture, which is more predictable than the
handedness label (which flips with mirroring and is unreliable when hands
cross).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NUM_LANDMARKS = 21

# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
# (mcp, pip, dip, tip) for index, middle, ring, pinky
FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
MIDDLE_MCP = 9
PALM_INDICES = (0, 5, 9, 13, 17)


@dataclass(frozen=True)
class Hand:
    points: np.ndarray  # shape (21, 3): x, y, z
    score: float = 1.0
    label: str = ""

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=float)
        if pts.shape != (NUM_LANDMARKS, 3):
            raise ValueError(f"Hand needs shape ({NUM_LANDMARKS}, 3), got {pts.shape}")
        object.__setattr__(self, "points", pts)

    @property
    def wrist_xy(self) -> tuple[float, float]:
        return float(self.points[WRIST, 0]), float(self.points[WRIST, 1])

    @property
    def palm_xy(self) -> tuple[float, float]:
        """Centre of the palm, used as the grip point for steering."""
        xy = self.points[list(PALM_INDICES), :2].mean(axis=0)
        return float(xy[0]), float(xy[1])


def assign_sides(hands: list[Hand]) -> tuple[Hand | None, Hand | None]:
    """Return (left, right) in the user's point of view.

    With two hands the one further left in the mirrored picture is the left
    hand. With one hand it is treated as left when it sits in the left half.
    """
    if not hands:
        return None, None
    if len(hands) == 1:
        hand = hands[0]
        return (hand, None) if hand.palm_xy[0] < 0.5 else (None, hand)
    ordered = sorted(hands[:2], key=lambda h: h.palm_xy[0])
    return ordered[0], ordered[1]
