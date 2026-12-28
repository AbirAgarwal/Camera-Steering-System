"""Virtual steering wheel. Purely visual: it reads the steering value and never
feeds anything back into the calculations.

The rim is a thick leather-look ring with a highlight, the spokes are tapered
polygons, and a red marker at the top shows the wheel's rotation. Pass a
smoothed steering value from the screen to get a jitter-free rotation.
"""
from __future__ import annotations

import math

import pygame

from ui import theme

RIM = (34, 37, 46)
RIM_EDGE = (58, 63, 76)
RIM_HILITE = (92, 100, 118)
SPOKE = (46, 50, 62)
HUB = (30, 33, 42)


def _rotate(point, centre, angle):
    dx, dy = point
    c, s = math.cos(angle), math.sin(angle)
    return (centre[0] + dx * c - dy * s, centre[1] + dx * s + dy * c)


def draw_virtual_wheel(surface: pygame.Surface, centre: tuple[int, int], radius: int,
                       steering: float, max_angle_deg: float) -> None:
    """Draw a wheel rotated by ``steering`` (-1..1) times half the wheel's lock."""
    angle = math.radians(max(-1.0, min(1.0, steering)) * max_angle_deg / 2.0)
    cx, cy = centre
    rim_w = max(10, radius // 4)

    # rim: thick ring, a thin outer edge and a highlight on the upper-left arc
    pygame.draw.circle(surface, RIM_EDGE, centre, radius + 2)
    pygame.draw.circle(surface, RIM, centre, radius, width=rim_w)
    highlight = pygame.Rect(cx - radius + 4, cy - radius + 4, 2 * radius - 8, 2 * radius - 8)
    pygame.draw.arc(surface, RIM_HILITE, highlight, math.radians(120 + math.degrees(angle)),
                    math.radians(200 + math.degrees(angle)), 2)

    # three tapered spokes plus the hub
    spoke_len = radius * 0.72
    for spoke in (-90, 30, 150):
        a = math.radians(spoke)
        tip = (math.cos(a) * spoke_len, math.sin(a) * spoke_len)
        perp = (-math.sin(a) * radius * 0.07, math.cos(a) * radius * 0.07)
        base_w = (-math.sin(a) * radius * 0.11, math.cos(a) * radius * 0.11)
        poly = [
            _rotate((-base_w[0], -base_w[1]), centre, angle),
            _rotate((tip[0] - perp[0], tip[1] - perp[1]), centre, angle),
            _rotate((tip[0] + perp[0], tip[1] + perp[1]), centre, angle),
            _rotate((base_w[0], base_w[1]), centre, angle),
        ]
        pygame.draw.polygon(surface, SPOKE, poly)
    hub_r = int(radius * 0.30)
    pygame.draw.circle(surface, HUB, centre, hub_r)
    pygame.draw.circle(surface, RIM_EDGE, centre, hub_r, 2)

    # top marker: a red stripe on the rim that rotates with the wheel
    outer = _rotate((0, -radius + rim_w * 0.1), centre, angle)
    inner = _rotate((0, -radius + rim_w * 0.95), centre, angle)
    pygame.draw.line(surface, theme.ACCENT, inner, outer, max(3, rim_w // 3))
    pygame.draw.circle(surface, theme.ACCENT, (int(cx), int(cy)), max(3, hub_r // 4))

    label = theme.font(max(15, radius // 4), bold=True).render(
        f"{steering * max_angle_deg / 2:+.0f}\u00b0", True, theme.TEXT)
    surface.blit(label, label.get_rect(center=(cx, cy + radius + 26)))
