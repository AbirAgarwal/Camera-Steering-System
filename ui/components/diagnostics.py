"""Live diagnostic overlay for gesture testing and pedal calibration.

Shows, for each visible hand, the values the recognition used this frame: its
anatomical side and how that side was decided, wrist and palm coordinates, the
height the wheel angle expects, the raise, the pedal threshold, the candidate and
activation timer, and the reason when a pedal is rejected. The pedal totals and
the threshold source (saved calibration or defaults) are shown at the top.

Coordinates are normalised (0,0 top-left .. 1,1 bottom-right) in the mirrored
picture. Hand-detection confidence is labelled as detection confidence and is
never presented as gesture confidence.
"""
from __future__ import annotations

import pygame

from core.gesture_engine import ACCELERATE, BRAKE
from core.hand_identity import LEFT, RIGHT, SOURCE_POSITION, SOURCE_TRACKED, SOURCE_UNIDENTIFIED
from core.tracking_pipeline import TrackingSnapshot
from ui import theme

SIDE_TEXT = {LEFT: "LEFT hand", RIGHT: "RIGHT hand", SOURCE_UNIDENTIFIED: "UNIDENTIFIED hand"}
SOURCE_TEXT = {
    SOURCE_TRACKED: "tracked (continuous)",
    SOURCE_POSITION: "position (no track)",
    SOURCE_UNIDENTIFIED: "unknown",
}
PEDAL_FOR_SIDE = {RIGHT: ACCELERATE, LEFT: BRAKE}


def _fmt_xy(xy) -> str:
    return f"({xy[0]:.3f}, {xy[1]:.3f})"


def _fmt(value, spec: str = "+.3f") -> str:
    return "n/a" if value is None else format(value, spec)


def overlay_lines(snap: TrackingSnapshot, failure: str = "") -> list[tuple[str, tuple]]:
    """(text, colour) lines for the overlay. A pure function, so it can be tested."""
    live = snap.live or {}
    lines: list[tuple[str, tuple]] = []
    if failure:
        lines.append((failure, theme.BAD))

    source = live.get("threshold_source", "n/a")
    engage = live.get("engage", {})
    lines.append((f"LIVE DIAGNOSTIC   thresholds: {source}   "
                  f"accelerate {_fmt(engage.get(ACCELERATE), '.3f')}   "
                  f"brake {_fmt(engage.get(BRAKE), '.3f')}", theme.ACCENT_2))
    ref_angle = live.get("reference_angle_deg")
    lines.append((f"reference angle {_fmt(ref_angle, '+.1f')} deg   "
                  f"expected height L {_fmt(live.get('expected_left_y'), '.3f')}  "
                  f"R {_fmt(live.get('expected_right_y'), '.3f')}   "
                  f"reference {'updated' if live.get('reference_updated') else 'frozen'}",
                  theme.TEXT_DIM))
    winner = live.get("winner") or "none"
    action = (f"Throttle {snap.throttle * 100:.0f}%   Brake {snap.brake * 100:.0f}%   "
              f"winner: {winner}")
    if live.get("ambiguous"):
        action += "   AMBIGUOUS - pedals neutral"
    lines.append((action, theme.WARN if live.get("ambiguous") else theme.TEXT))

    reasons = live.get("reasons", {})
    for pedal, label in ((ACCELERATE, "accelerate"), (BRAKE, "brake")):
        reason = reasons.get(pedal, "")
        if reason:
            lines.append((f"{label} rejected: {reason}", theme.MUTED))
        else:
            lines.append((f"{label} running", theme.GOOD))

    if not snap.hand_diag:
        lines.append(("No hand visible", theme.MUTED))
    raises = {d.side: d for d in snap.hand_diag}
    for diag in snap.hand_diag:
        pedal = PEDAL_FOR_SIDE.get(diag.side)
        side = SIDE_TEXT.get(diag.side, "UNIDENTIFIED hand")
        colour = theme.TEXT if diag.side in (LEFT, RIGHT) else theme.WARN
        lines.append((f"{side} - identity source: {SOURCE_TEXT.get(diag.source, diag.source)}", colour))
        lines.append((f"  wrist {_fmt_xy(diag.wrist_xy)}  palm {_fmt_xy(diag.palm_xy)}  "
                      f"expected y {_fmt(diag.expected_y, '.3f')}", theme.TEXT_DIM))
        threshold = engage.get(pedal) if pedal else None
        candidate = live.get("candidate", {}).get(pedal) if pedal else None
        elapsed = live.get("hold_elapsed", {}).get(pedal) if pedal else None
        delay = live.get("delay", {}).get(pedal) if pedal else None
        timer = ("n/a" if elapsed is None or delay is None
                 else f"{elapsed:.2f}/{delay:.2f} s")
        lines.append((f"  raise {_fmt(diag.raise_fraction)}  threshold {_fmt(threshold, '.3f')}  "
                      f"candidate {_fmt_bool(candidate)}  timer {timer}", theme.TEXT_DIM))
        lines.append((f"  pose {diag.pose}   recognised: "
                      f"{', '.join(diag.recognised) if diag.recognised else 'none'}",
                      theme.GOOD if diag.recognised else theme.MUTED))
        lines.append((f"  detector confidence {diag.detector_score * 100:.0f}% (hand detection, "
                      f"not gesture)", theme.MUTED))
    return lines


def _fmt_bool(value) -> str:
    return "n/a" if value is None else ("yes" if value else "no")


def draw_overlay(surface: pygame.Surface, rect: pygame.Rect, snap: TrackingSnapshot,
                 failure: str = "") -> None:
    lines = overlay_lines(snap, failure)
    font = theme.font(14, bold=False)
    line_h = font.get_linesize()
    height = min(rect.height - 16, line_h * len(lines) + 16)
    panel = pygame.Surface((rect.width - 16, height), pygame.SRCALPHA)
    panel.fill((9, 11, 15, 210))
    surface.blit(panel, (rect.x + 8, rect.y + 8))
    y = rect.y + 14
    for text, colour in lines:
        if y + line_h > rect.y + 8 + height:
            break
        surface.blit(font.render(text, True, colour), (rect.x + 16, y))
        y += line_h
