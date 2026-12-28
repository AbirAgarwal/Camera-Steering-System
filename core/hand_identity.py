"""Anatomical hand identity across frames.

The camera picture is mirrored before detection (core/camera.py), so the user's
right hand appears on the right of the picture. That makes picture order a
valid guide when *both* hands are visible and nothing is known yet: the hand
further left is the user's left hand.

Picture position alone is not enough for one hand. A right hand held in the
left half of the picture (the user sits off-centre, or reaches across) would be
treated as the left hand, and a raised right hand would brake. So identity is
carried between frames:

* A track is *continuous* only when its hand was matched in the previous frame.
  A hand that has left the picture and come back is not continuous: its old
  identity is not trusted, because the returning hand could be the other one.
* Two hands, both continuous: each keeps its identity (nearest-neighbour
  matching). If picture order disagrees with tracking, tracking is followed
  only when the hands moved a small distance (a real crossing). Otherwise
  neither hand is identified for that frame, so the controls stay neutral.
* Two hands, not both continuous: picture order. With two hands visible the
  hand further left is the left hand (valid for the mirrored picture).
* One hand, one continuous track: the hand keeps that track's side if it is
  within the gate. The other hand, if it appears, takes the other side.
* One hand with no continuous track: unidentified. It gets no side, so the
  engine keeps the pedals neutral. Position alone is never used for one hand.
* A track not seen for ``TRACK_TIMEOUT_S`` is forgotten.

Coordinates are normalised to the frame (0..1); distances are measured in frame
heights, with x scaled by the frame aspect ratio.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from core.landmarks import Hand

LEFT = "left"
RIGHT = "right"

SOURCE_TRACKED = "tracked"
SOURCE_POSITION = "position"
SOURCE_UNIDENTIFIED = "unidentified"

TRACK_GATE = 0.20           # max movement (frame heights) between two frames
TRACK_TIMEOUT_S = 1.0       # forget a track after this long unseen
SEPARATION_MIN = 0.10       # hands closer than this (frame heights) overlap: no identity


@dataclass(frozen=True)
class Assignment:
    left: Hand | None
    right: Hand | None
    sources: dict = field(default_factory=dict)   # side -> source string


@dataclass
class _Track:
    palm: tuple[float, float]
    seen_at: float
    frame: int                  # frame index in which the track was last matched


def _distance(a: tuple[float, float], b: tuple[float, float], aspect: float) -> float:
    return math.hypot((a[0] - b[0]) * aspect, a[1] - b[1])


class HandIdentityTracker:
    def __init__(self, gate: float = TRACK_GATE, timeout_s: float = TRACK_TIMEOUT_S) -> None:
        self._gate = gate
        self._timeout = timeout_s
        self._frame = 0
        self._tracks: dict[str, _Track | None] = {LEFT: None, RIGHT: None}

    def reset(self) -> None:
        self._tracks = {LEFT: None, RIGHT: None}

    def track_palm(self, side: str) -> tuple[float, float] | None:
        track = self._tracks.get(side)
        return track.palm if track is not None else None

    def _expire(self, now: float) -> None:
        for side, track in self._tracks.items():
            if track is not None and now - track.seen_at > self._timeout:
                self._tracks[side] = None

    def _continuous(self, side: str) -> _Track | None:
        """The side's track, only if it was matched in the previous frame."""
        track = self._tracks[side]
        if track is not None and track.frame == self._frame - 1:
            return track
        return None

    def _store(self, side: str, hand: Hand, now: float) -> None:
        self._tracks[side] = _Track(palm=hand.palm_xy, seen_at=now, frame=self._frame)

    def assign(self, hands: list[Hand], now: float, aspect: float = 1.0) -> Assignment:
        self._expire(now)
        self._frame += 1
        hands = list(hands[:2])
        if not hands:
            return Assignment(None, None, {})

        if len(hands) == 1:
            hand = hands[0]
            side = self._nearest_continuous_side(hand, aspect)
            if side is None:
                return Assignment(None, None, {})     # no trusted identity: stay neutral
            self._store(side, hand, now)
            return self._result({side: hand}, {side: SOURCE_TRACKED})

        first, second = hands
        ordered = sorted((first, second), key=lambda h: h.palm_xy[0])
        if _distance(first.palm_xy, second.palm_xy, aspect) < SEPARATION_MIN:
            # hands overlapping or crossing: position cannot tell them apart, so
            # neither identity is trusted. Tracks are dropped so that the hands
            # are re-identified by position once they separate again.
            self._tracks = {LEFT: None, RIGHT: None}
            return Assignment(None, None, {LEFT: SOURCE_UNIDENTIFIED,
                                           RIGHT: SOURCE_UNIDENTIFIED})
        left_track = self._continuous(LEFT)
        right_track = self._continuous(RIGHT)

        if left_track is not None and right_track is not None:
            straight = (_distance(first.palm_xy, left_track.palm, aspect)
                        + _distance(second.palm_xy, right_track.palm, aspect))
            swapped = (_distance(second.palm_xy, left_track.palm, aspect)
                       + _distance(first.palm_xy, right_track.palm, aspect))
            best = (first, second) if straight <= swapped else (second, first)
            if best[0] is not ordered[0]:
                # tracks and picture order disagree without the hands overlapping:
                # the identities cannot be trusted, so drop them
                self._tracks = {LEFT: None, RIGHT: None}
                return Assignment(None, None, {LEFT: SOURCE_UNIDENTIFIED,
                                               RIGHT: SOURCE_UNIDENTIFIED})
            left_hand, right_hand = best
            sources = {LEFT: SOURCE_TRACKED, RIGHT: SOURCE_TRACKED}
        elif left_track is not None or right_track is not None:
            # one continuous track: that hand keeps its side; the other is the other side
            known_side, track = (LEFT, left_track) if left_track is not None else (RIGHT, right_track)
            match = min(hands, key=lambda h: _distance(h.palm_xy, track.palm, aspect))
            if _distance(match.palm_xy, track.palm, aspect) > self._gate:
                return Assignment(None, None, {})
            other = next(h for h in hands if h is not match)
            if known_side == LEFT:
                left_hand, right_hand = match, other
            else:
                left_hand, right_hand = other, match
            sources = {known_side: SOURCE_TRACKED,
                       (RIGHT if known_side == LEFT else LEFT): SOURCE_POSITION}
        else:
            left_hand, right_hand = ordered          # no continuous track: picture order
            sources = {LEFT: SOURCE_POSITION, RIGHT: SOURCE_POSITION}

        self._store(LEFT, left_hand, now)
        self._store(RIGHT, right_hand, now)
        return self._result({LEFT: left_hand, RIGHT: right_hand}, sources)

    def _nearest_continuous_side(self, hand: Hand, aspect: float) -> str | None:
        best_side, best_dist = None, self._gate
        for side in (LEFT, RIGHT):
            track = self._continuous(side)
            if track is None:
                continue
            dist = _distance(hand.palm_xy, track.palm, aspect)
            if dist <= best_dist:
                best_side, best_dist = side, dist
        return best_side

    @staticmethod
    def _result(hands_by_side: dict, sources: dict) -> Assignment:
        return Assignment(left=hands_by_side.get(LEFT), right=hands_by_side.get(RIGHT),
                          sources=dict(sources))
