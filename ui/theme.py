"""Visual language: obsidian dashboard palette, type scale and cached fonts.

Colours are deliberately muted. The racing red is used for the single primary
action and for active/danger states; everything else sits on charcoal.
"""
from __future__ import annotations

from functools import lru_cache

import pygame

BG = (9, 11, 15)               # obsidian background
BG_TOP = (14, 17, 23)          # header band
PANEL = (17, 20, 27)           # card surface
PANEL_HI = (24, 28, 37)        # raised / hovered surface
PANEL_LO = (13, 15, 21)        # recessed wells (bars, previews)
BORDER = (38, 44, 56)          # subtle hairline
BORDER_HI = (62, 70, 86)
TEXT = (228, 232, 238)
TEXT_DIM = (176, 184, 198)
MUTED = (118, 127, 142)
ACCENT = (214, 48, 58)         # racing red - primary action, active states
ACCENT_DIM = (120, 30, 36)
ACCENT_2 = (226, 172, 64)      # amber - calibration, attention
GOOD = (72, 190, 128)
WARN = (226, 160, 58)
BAD = (222, 80, 80)
INFO = (92, 146, 222)
WHITE = (255, 255, 255)

RADIUS = 10                    # card corner radius
RADIUS_SMALL = 6

FONT_FAMILIES = ("segoeui", "arial", "helvetica")


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False) -> pygame.font.Font:
    for family in FONT_FAMILIES:
        path = pygame.font.match_font(family, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, int(size * 1.35))


def status_colour(status: str) -> tuple[int, int, int]:
    return {
        "tracking": GOOD,
        "one_hand": WARN,
        "no_hands": WARN,
        "needs_calibration": WARN,
        "calibrating": INFO,
        "camera_missing": BAD,
        "error": BAD,
        "idle": MUTED,
    }.get(status, MUTED)


def draw_card(surface: pygame.Surface, rect: pygame.Rect, *, fill=PANEL, radius=RADIUS) -> None:
    """Card with a hairline border and a faint top highlight."""
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    pygame.draw.rect(surface, BORDER, rect, 1, border_radius=radius)
    if rect.height > 2 * radius and rect.width > 2 * radius:
        highlight = pygame.Surface((rect.width - 2 * radius, 1), pygame.SRCALPHA)
        highlight.fill((255, 255, 255, 18))
        surface.blit(highlight, (rect.x + radius, rect.y + 1))
