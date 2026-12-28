"""Base class for application screens."""
from __future__ import annotations

from typing import TYPE_CHECKING

import pygame

from core.controls import ControlFrame
from core.tracking_pipeline import TrackingSnapshot
from ui import theme
from ui.components.widgets import Widget, draw_panel, draw_text

if TYPE_CHECKING:  # pragma: no cover
    from ui.app import App


class Tile(Widget):
    """Large navigation tile on the home screen."""

    def __init__(self, rect, title: str, description: str, accent, on_click) -> None:
        super().__init__(rect)
        self.title = title
        self.description = description
        self.accent = accent
        self.on_click = on_click
        self.hover = False

    def draw(self, surface):
        fill = theme.PANEL_HI if self.hover else theme.PANEL
        pygame.draw.rect(surface, fill, self.rect, border_radius=12)
        pygame.draw.rect(surface, self.accent, (self.rect.x, self.rect.y, 6, self.rect.height),
                         border_top_left_radius=12, border_bottom_left_radius=12)
        pygame.draw.rect(surface, theme.BORDER, self.rect, 1, border_radius=12)
        draw_text(surface, self.title, (self.rect.x + 24, self.rect.y + 22), 24, theme.TEXT, bold=True)
        lines = _wrap(self.description, 27)
        y = self.rect.y + 62
        for line in lines:
            draw_text(surface, line, (self.rect.x + 24, y), 16, theme.MUTED)
            y += 23

    def handle(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(event.pos)
            return False
        if self._clicked(event):
            self.on_click()
            return True
        return False


def _wrap(text: str, width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


class Screen:
    name = ""
    title = ""

    def __init__(self, app: "App") -> None:
        self.app = app
        self.widgets: list[Widget] = []

    # lifecycle ---------------------------------------------------------------
    def enter(self) -> None:
        self.widgets = []
        self.build()

    def leave(self) -> None:
        pass

    def build(self) -> None:
        """Create widgets. Called on every entry so values reflect current settings."""

    # events / update / draw ----------------------------------------------------
    def handle_event(self, event: pygame.event.Event) -> bool:
        for widget in self.widgets:
            if widget.handle(event):
                return True
        return False

    def update(self, dt: float, snap: TrackingSnapshot, control: ControlFrame) -> None:
        pass

    def draw(self, surface: pygame.Surface, snap: TrackingSnapshot) -> None:
        for widget in self.widgets:
            widget.draw(surface)

    # helpers -------------------------------------------------------------------
    @staticmethod
    def panel(surface, rect, title=None):
        draw_panel(surface, rect, title)

    def status_line(self, surface, snap: TrackingSnapshot, pos) -> None:
        colour = theme.status_colour(snap.status)
        draw_text(surface, snap.message, pos, 18, colour, bold=True)
