"""Reusable pygame widgets: buttons, toggles, sliders, choices, key binders, bars.

Every widget exposes ``draw(surface)`` and ``handle(event) -> bool``. Handling
returns True when the event was consumed. Constructor signatures are stable:
screens depend on them.

Buttons ease their hover colour with time-based easing, so the motion is the
same at any frame rate.
"""
from __future__ import annotations

from typing import Callable, Sequence

import pygame

from ui import theme
from ui.animation import approach, lerp_colour


def draw_card(surface: pygame.Surface, rect: pygame.Rect, **kwargs) -> None:
    """Card background (see ui.theme.draw_card)."""
    theme.draw_card(surface, rect, **kwargs)


def draw_panel(surface: pygame.Surface, rect: pygame.Rect, title: str | None = None) -> None:
    theme.draw_card(surface, rect)
    if title:
        label = theme.font(14, bold=True).render(title.upper(), True, theme.MUTED)
        surface.blit(label, (rect.x + 18, rect.y + 14))


def draw_text(surface, text, pos, size=20, colour=theme.TEXT, bold=False, anchor="topleft"):
    rendered = theme.font(size, bold=bold).render(str(text), True, colour)
    rect = rendered.get_rect(**{anchor: pos})
    surface.blit(rendered, rect)
    return rect


def draw_pill(surface, rect: pygame.Rect, text: str, colour) -> None:
    pygame.draw.rect(surface, theme.PANEL_HI, rect, border_radius=rect.height // 2)
    pygame.draw.rect(surface, theme.BORDER, rect, 1, border_radius=rect.height // 2)
    pygame.draw.circle(surface, colour, (rect.x + 14, rect.centery), 5)
    label = theme.font(15, bold=True).render(text, True, theme.TEXT_DIM)
    surface.blit(label, label.get_rect(midleft=(rect.x + 26, rect.centery)))


def draw_bar(surface, rect: pygame.Rect, fraction: float, colour=theme.ACCENT,
             background=theme.PANEL_LO) -> None:
    pygame.draw.rect(surface, background, rect, border_radius=rect.height // 2)
    fraction = max(0.0, min(1.0, fraction))
    if fraction > 0:
        filled = pygame.Rect(rect.x, rect.y, max(rect.height, int(rect.width * fraction)), rect.height)
        pygame.draw.rect(surface, colour, filled, border_radius=rect.height // 2)


def draw_centre_bar(surface, rect: pygame.Rect, value: float, colour=theme.ACCENT_2) -> None:
    """Bar that grows from the centre: used for steering (-1..1)."""
    pygame.draw.rect(surface, theme.PANEL_LO, rect, border_radius=rect.height // 2)
    centre = rect.centerx
    value = max(-1.0, min(1.0, value))
    width = int(abs(value) * rect.width / 2)
    if width:
        x = centre if value >= 0 else centre - width
        pygame.draw.rect(surface, colour, pygame.Rect(x, rect.y, width, rect.height),
                         border_radius=rect.height // 2)
    pygame.draw.line(surface, theme.BORDER_HI, (centre, rect.top), (centre, rect.bottom), 2)


class Widget:
    enabled = True

    def __init__(self, rect: pygame.Rect) -> None:
        self.rect = pygame.Rect(rect)

    def draw(self, surface: pygame.Surface) -> None:  # pragma: no cover - overridden
        pass

    def handle(self, event: pygame.event.Event) -> bool:
        return False

    def _clicked(self, event) -> bool:
        return (self.enabled and event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and self.rect.collidepoint(event.pos))


class Button(Widget):
    """Button with an eased hover colour.

    ``hover_t`` eases towards 1 while the pointer is over the button and back
    to 0 when it leaves. ``primary`` uses the accent colour, ``danger`` a red
    warning style, and the default is a quiet charcoal button.
    """

    def __init__(self, rect, label: str, on_click: Callable[[], None], *, primary=False,
                 danger=False, enabled=True, size=20) -> None:
        super().__init__(rect)
        self.label = label
        self.on_click = on_click
        self.primary = primary
        self.danger = danger
        self.enabled = enabled
        self.size = size
        self.hover = False
        self.hover_t = 0.0
        self._last_ticks: int | None = None

    def _animate(self) -> None:
        now = pygame.time.get_ticks()
        dt = 0.0 if self._last_ticks is None else (now - self._last_ticks) / 1000.0
        self._last_ticks = now
        target = 1.0 if (self.hover and self.enabled) else 0.0
        self.hover_t = approach(self.hover_t, target, 16.0, min(dt, 0.1))

    def _colours(self):
        if not self.enabled:
            return theme.PANEL, theme.BORDER, theme.MUTED
        if self.danger:
            base, edge = (110, 34, 40), (176, 60, 66)
            hover = (150, 44, 52)
        elif self.primary:
            base, edge = theme.ACCENT_DIM, theme.ACCENT
            hover = theme.ACCENT
        else:
            base, edge = theme.PANEL, theme.BORDER
            hover = theme.PANEL_HI
        fill = lerp_colour(base, hover, self.hover_t)
        return fill, edge, theme.WHITE if (self.primary or self.danger) else theme.TEXT

    def draw(self, surface):
        self._animate()
        fill, edge, text = self._colours()
        rect = self.rect
        pygame.draw.rect(surface, fill, rect, border_radius=theme.RADIUS_SMALL + 2)
        pygame.draw.rect(surface, edge, rect, 1, border_radius=theme.RADIUS_SMALL + 2)
        draw_text(surface, self.label, rect.center, self.size, text, bold=True, anchor="center")

    def handle(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(event.pos) and self.enabled
            return False
        if self._clicked(event):
            self.on_click()
            return True
        return False


class Toggle(Widget):
    def __init__(self, rect, label: str, value: bool, on_change: Callable[[bool], None],
                 enabled=True) -> None:
        super().__init__(rect)
        self.label = label
        self.value = bool(value)
        self.on_change = on_change
        self.enabled = enabled

    def draw(self, surface):
        draw_text(surface, self.label, (self.rect.x, self.rect.centery), 19,
                  theme.TEXT if self.enabled else theme.MUTED, anchor="midleft")
        track = pygame.Rect(self.rect.right - 70, self.rect.centery - 13, 62, 26)
        colour = theme.GOOD if self.value else theme.PANEL_HI
        pygame.draw.rect(surface, colour, track, border_radius=13)
        pygame.draw.rect(surface, theme.BORDER, track, 1, border_radius=13)
        knob_x = track.right - 14 if self.value else track.x + 14
        pygame.draw.circle(surface, theme.WHITE, (knob_x, track.centery), 10)

    def handle(self, event):
        if self._clicked(event):
            self.value = not self.value
            self.on_change(self.value)
            return True
        return False


class Slider(Widget):
    """Horizontal slider with -/+ buttons. ``fmt`` formats the displayed value."""

    def __init__(self, rect, label: str, value: float, low: float, high: float,
                 step: float, on_change: Callable[[float], None], fmt="{:.2f}") -> None:
        super().__init__(rect)
        self.label = label
        self.low, self.high, self.step = low, high, step
        self.value = max(low, min(high, value))
        self.on_change = on_change
        self.fmt = fmt
        self._dragging = False
        # layout: bar on the left, value and -/+ buttons on the right, one row
        self._minus = pygame.Rect(rect.right - 92, rect.y + 26, 34, 30)
        self._plus = pygame.Rect(rect.right - 52, rect.y + 26, 34, 30)
        self._bar = pygame.Rect(rect.x, rect.y + 38, rect.width - 236, 8)

    def _set(self, value: float) -> None:
        steps = round((value - self.low) / self.step)
        value = max(self.low, min(self.high, self.low + steps * self.step))
        if abs(value - self.value) > 1e-9:
            self.value = value
            self.on_change(value)

    def draw(self, surface):
        if self.label:
            draw_text(surface, self.label, (self.rect.x, self.rect.y + 2), 17, theme.TEXT_DIM)
        draw_text(surface, self.fmt.format(self.value), (self._minus.x - 14, self._minus.centery),
                  17, theme.ACCENT_2, bold=True, anchor="midright")
        fraction = (self.value - self.low) / (self.high - self.low)
        draw_bar(surface, self._bar, fraction)
        knob = (self._bar.x + int(fraction * self._bar.width), self._bar.centery)
        pygame.draw.circle(surface, theme.WHITE, knob, 8)
        for btn, text in ((self._minus, "-"), (self._plus, "+")):
            pygame.draw.rect(surface, theme.PANEL_HI, btn, border_radius=6)
            pygame.draw.rect(surface, theme.BORDER, btn, 1, border_radius=6)
            draw_text(surface, text, btn.center, 20, theme.TEXT, bold=True, anchor="center")

    def _value_from_x(self, x: int) -> float:
        fraction = (x - self._bar.x) / max(1, self._bar.width)
        return self.low + max(0.0, min(1.0, fraction)) * (self.high - self.low)

    def handle(self, event):
        if not self.enabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self._minus.collidepoint(event.pos):
                self._set(self.value - self.step)
                return True
            if self._plus.collidepoint(event.pos):
                self._set(self.value + self.step)
                return True
            if self._bar.inflate(0, 24).collidepoint(event.pos):
                self._dragging = True
                self._set(self._value_from_x(event.pos[0]))
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._dragging = False
        elif event.type == pygame.MOUSEMOTION and self._dragging:
            self._set(self._value_from_x(event.pos[0]))
            return True
        return False


class Choice(Widget):
    """Click to cycle through options."""

    def __init__(self, rect, label: str, options: Sequence[tuple[str, object]], value,
                 on_change: Callable[[object], None], enabled=True) -> None:
        super().__init__(rect)
        self.label = label
        self.options = list(options)
        self.values = [v for _, v in self.options]
        self.index = self.values.index(value) if value in self.values else 0
        self.on_change = on_change
        self.enabled = enabled

    @property
    def value(self):
        return self.values[self.index]

    def draw(self, surface):
        draw_text(surface, self.label, (self.rect.x, self.rect.centery), 19, theme.TEXT,
                  anchor="midleft")
        box = pygame.Rect(self.rect.right - 260, self.rect.y + 4, 260, self.rect.height - 8)
        pygame.draw.rect(surface, theme.PANEL_HI, box, border_radius=8)
        pygame.draw.rect(surface, theme.BORDER, box, 1, border_radius=8)
        draw_text(surface, self.options[self.index][0], box.center, 17, theme.TEXT,
                  bold=True, anchor="center")

    def handle(self, event):
        if self._clicked(event):
            self.index = (self.index + 1) % len(self.values)
            self.on_change(self.values[self.index])
            return True
        return False


class KeyBinder(Widget):
    """Click, then press the key to bind. Escape cancels."""

    def __init__(self, rect, label: str, key: str, on_change: Callable[[str], None]) -> None:
        super().__init__(rect)
        self.label = label
        self.key = key
        self.on_change = on_change
        self.waiting = False

    def draw(self, surface):
        draw_text(surface, self.label, (self.rect.x, self.rect.centery), 19, theme.TEXT,
                  anchor="midleft")
        box = pygame.Rect(self.rect.right - 260, self.rect.y + 4, 260, self.rect.height - 8)
        colour = theme.ACCENT_DIM if self.waiting else theme.PANEL_HI
        pygame.draw.rect(surface, colour, box, border_radius=8)
        pygame.draw.rect(surface, theme.ACCENT if self.waiting else theme.BORDER, box, 1,
                         border_radius=8)
        text = "Press a key..." if self.waiting else self.key.upper()
        draw_text(surface, text, box.center, 17, theme.WHITE if self.waiting else theme.ACCENT_2,
                  bold=True, anchor="center")

    def handle(self, event):
        if self.waiting and event.type == pygame.KEYDOWN:
            self.waiting = False
            if event.key != pygame.K_ESCAPE:
                from controllers.keyboard_controller import normalise_key_name
                name = normalise_key_name(pygame.key.name(event.key))
                if name:
                    self.key = name
                    self.on_change(name)
            return True
        if self._clicked(event):
            self.waiting = True
            return True
        return False
