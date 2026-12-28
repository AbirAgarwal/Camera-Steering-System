"""Camera preview with hand landmark overlay.

The frame keeps its aspect ratio (letterboxed inside the given rectangle), and
the landmarks are drawn in the same fitted area, so they always line up with
the image. Each frame is converted once and reused until a new one arrives.
"""
from __future__ import annotations

import numpy as np
import pygame

from core.landmarks import FINGERS, WRIST
from ui import theme


def fitted_rect(outer: pygame.Rect, aspect: float) -> pygame.Rect:
    """Largest rectangle with ``aspect`` (width / height) that fits in ``outer``, centred."""
    if aspect <= 0:
        return pygame.Rect(outer)
    width = outer.width
    height = int(round(width / aspect))
    if height > outer.height:
        height = outer.height
        width = int(round(height * aspect))
    return pygame.Rect(0, 0, width, height).move(outer.x + (outer.width - width) // 2,
                                                 outer.y + (outer.height - height) // 2)


class CameraPreview:
    def __init__(self) -> None:
        self._frame_key: int | None = None
        self._surface: pygame.Surface | None = None

    def _surface_for(self, frame: np.ndarray, frame_id: int) -> pygame.Surface:
        if frame_id != self._frame_key or self._surface is None:
            rgb = np.ascontiguousarray(frame[:, :, ::-1])
            h, w = frame.shape[:2]
            self._surface = pygame.image.frombuffer(rgb.tobytes(), (w, h), "RGB")
            self._frame_key = frame_id
        return self._surface

    def draw(self, surface: pygame.Surface, rect: pygame.Rect, frame: np.ndarray | None,
             frame_id: int, hand_points: tuple, message: str) -> None:
        pygame.draw.rect(surface, (0, 0, 0), rect, border_radius=theme.RADIUS_SMALL)
        if frame is None:
            text = theme.font(16).render(message or "No camera image", True, theme.MUTED)
            surface.blit(text, text.get_rect(center=rect.center))
            pygame.draw.rect(surface, theme.BORDER, rect, 1, border_radius=theme.RADIUS_SMALL)
            return
        image = self._surface_for(frame, frame_id)
        fitted = fitted_rect(rect, image.get_width() / image.get_height())
        scaled = pygame.transform.smoothscale(image, fitted.size)
        surface.blit(scaled, fitted.topleft)
        for points in hand_points:
            for finger in FINGERS:
                chain = [WRIST, *finger]
                coords = [(fitted.x + points[i, 0] * fitted.width,
                           fitted.y + points[i, 1] * fitted.height) for i in chain]
                pygame.draw.lines(surface, theme.GOOD, False, coords, 2)
            for x, y in points[:, :2]:
                pygame.draw.circle(surface, theme.ACCENT_2,
                                   (int(fitted.x + x * fitted.width),
                                    int(fitted.y + y * fitted.height)), 3)
        pygame.draw.rect(surface, theme.BORDER, rect, 1, border_radius=theme.RADIUS_SMALL)
