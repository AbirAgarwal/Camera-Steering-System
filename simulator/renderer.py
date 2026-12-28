"""Pygame rendering for the racing simulator: a chase camera with true perspective.

Only reads the game state; it never changes physics. Projection, road bands,
fog, cars, cockpit gauges and motion streaks are all computed here. Road and
roadside bands are tied to world distance, so they scroll with the car.

Cost: a few dozen polygons for the road, one short line per roadside post and a
simple car silhouette per visible vehicle. Static backgrounds (sky, hills,
vignette) are cached per window size.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pygame

from simulator.environment import LANE_WIDTH, TRAFFIC_LENGTH, TRAFFIC_WIDTH
from simulator.game import RacingGame
from simulator.vehicle import (GRASS_LIMIT_M, IDLE_RPM, LANE_LIMIT_M, MAX_SPEED, REDLINE_RPM,
                               engine_rpm, gear_for_speed)
from ui import theme
from ui.animation import lerp_colour

HORIZON_FRAC = 0.34        # horizon position inside the view (fraction of height)
CAM_HEIGHT = 1.5           # metres above the road
CAM_BEHIND = 9.0           # metres the camera sits behind the car's centre
NEAR_Z = 1.0
FAR_Z = 170.0
SEGMENTS = 46
BAND_LENGTH_M = 6.0        # asphalt and kerb banding, tied to world distance
DASH_PERIOD_M = 12.0
DASH_LENGTH_M = 4.0
POST_SPACING_M = 30.0
POST_X_M = LANE_LIMIT_M + 2.0
PLAYER_LENGTH_M = 4.4
PLAYER_WIDTH_M = 1.9
PLAYER_HEIGHT_M = 1.35
CAR_HEIGHT_M = 1.4

SKY_TOP = (7, 9, 15)
SKY_HORIZON = (46, 54, 70)
HILL = (19, 24, 32)
GRASS_A = (23, 45, 31)
GRASS_B = (20, 39, 27)
ASPHALT_A = (54, 57, 64)
ASPHALT_B = (48, 51, 58)
KERB_RED = (182, 44, 50)
KERB_WHITE = (222, 224, 228)
PAINT = (222, 224, 228)
POST = (110, 116, 128)
GLASS = (20, 24, 32)
TAIL_IDLE = (120, 28, 32)
TAIL_BRAKE = (255, 72, 62)
TRAFFIC_COLOURS = ((186, 190, 198), (58, 80, 120), (214, 214, 210), (120, 52, 56),
                   (60, 104, 88), (84, 86, 96), (176, 150, 92))
FOG_COLOUR = SKY_HORIZON


@dataclass
class CockpitReadout:
    """What the cockpit shows. Values may be smoothed by the screen."""
    speed_kmh: float = 0.0
    rpm: float = IDLE_RPM
    gear: int = 1
    throttle: float = 0.0
    brake: float = 0.0
    tracking_ok: bool = False
    paused: bool = False


def readout_from_game(game: RacingGame) -> CockpitReadout:
    speed = game.vehicle.speed
    return CockpitReadout(
        speed_kmh=speed * 3.6,
        rpm=engine_rpm(speed, game.last_control.throttle),
        gear=gear_for_speed(speed),
        throttle=game.last_control.throttle if game.last_control.tracking_ok else 0.0,
        brake=game.last_control.brake if game.last_control.tracking_ok else 0.0,
        tracking_ok=game.last_control.tracking_ok,
        paused=game.paused,
    )


class Projection:
    """Maps road coordinates (x metres from centre, z metres ahead of the camera)
    to pixels inside a view rectangle."""

    def __init__(self, rect: pygame.Rect) -> None:
        self.rect = rect
        self.focal = rect.height * 0.9
        self.horizon = rect.top + rect.height * HORIZON_FRAC
        self.cx = rect.centerx

    def point(self, x: float, z: float, h: float = 0.0) -> tuple[float, float]:
        k = self.focal / z
        return (self.cx + x * k, self.horizon + (CAM_HEIGHT - h) * k)

    def width_px(self, metres: float, z: float) -> float:
        return metres * self.focal / z


def _fog(colour, z: float) -> tuple[int, int, int]:
    amount = min(1.0, (z / FAR_Z) ** 1.3)
    return lerp_colour(colour, FOG_COLOUR, amount * 0.92)


class RoadRenderer:
    def __init__(self) -> None:
        self._font_big = theme.font(56, bold=True)
        self._font_mid = theme.font(30, bold=True)
        self._font = theme.font(18, bold=True)
        self._font_small = theme.font(15)
        self._depths = [NEAR_Z * (FAR_Z / NEAR_Z) ** (i / SEGMENTS) for i in range(SEGMENTS + 1)]
        self._static: dict[tuple[int, int], pygame.Surface] = {}
        self._vignette: dict[tuple[int, int], pygame.Surface] = {}
        self._flash = pygame.Surface((8, 8))
        self._flash.fill((160, 24, 24))

    # ------------------------------------------------------------- background
    def _background(self, rect: pygame.Rect, proj: Projection) -> pygame.Surface:
        key = (rect.width, rect.height)
        cached = self._static.get(key)
        if cached is not None:
            return cached
        surf = pygame.Surface(rect.size)
        horizon = int(proj.horizon - rect.top)
        for y in range(max(1, horizon)):
            t = y / max(1, horizon)
            pygame.draw.line(surf, lerp_colour(SKY_TOP, SKY_HORIZON, t ** 1.6), (0, y),
                             (rect.width, y))
        rng = random.Random(11)
        points = [(0, horizon)]
        x = 0
        while x <= rect.width + 40:
            h = 14 + 26 * abs(math.sin(x / 150.0)) + 12 * rng.random()
            points.append((x, horizon - h))
            x += 40
        points.append((rect.width, horizon))
        pygame.draw.polygon(surf, HILL, points)
        pygame.draw.rect(surf, GRASS_B, (0, horizon, rect.width, rect.height - horizon))
        self._static[key] = surf
        return surf

    def _vignette_for(self, rect: pygame.Rect) -> pygame.Surface:
        key = (rect.width, rect.height)
        cached = self._vignette.get(key)
        if cached is not None:
            return cached
        surf = pygame.Surface(rect.size, pygame.SRCALPHA)
        steps = 36
        for i in range(steps):
            alpha = int(120 * (1 - i / steps) ** 2)
            pygame.draw.rect(surf, (0, 0, 0, alpha), (i, i, rect.width - 2 * i, rect.height - 2 * i),
                             1)
        self._vignette[key] = surf
        return surf

    # ----------------------------------------------------------------- scene
    def draw(self, surface: pygame.Surface, rect: pygame.Rect, game: RacingGame,
             readout: CockpitReadout | None = None) -> None:
        if readout is None:
            readout = readout_from_game(game)
        clip = surface.get_clip()
        surface.set_clip(rect)
        proj = Projection(rect)
        surface.blit(self._background(rect, proj), rect.topleft)

        player_y = game.vehicle.distance
        player_x = game.vehicle.x
        base_z = CAM_BEHIND      # depth of the car centre from the camera

        def depth(world_y: float) -> float:
            return world_y - player_y + base_z

        self._draw_ground(surface, proj, player_y)
        self._draw_posts(surface, proj, player_y)
        self._draw_paint(surface, proj, player_y)
        self._draw_traffic(surface, proj, game, player_y, depth)
        self._draw_player(surface, proj, game, player_x, readout)
        self._draw_speed_streaks(surface, rect, game)
        surface.blit(self._vignette_for(rect), rect.topleft)
        if game.collision_flash > 0:
            self._flash.set_alpha(int(110 * min(1.0, game.collision_flash / 0.6)))
            surface.blit(pygame.transform.scale(self._flash, rect.size), rect.topleft)
        surface.set_clip(clip)
        pygame.draw.rect(surface, theme.BORDER, rect, 1, border_radius=theme.RADIUS)

    def _draw_ground(self, surface, proj: Projection, player_y: float) -> None:
        zs = self._depths
        for i in range(SEGMENTS):
            z0, z1 = zs[i], zs[i + 1]
            world_mid = player_y - CAM_BEHIND + (z0 + z1) / 2
            band = int(math.floor(world_mid / BAND_LENGTH_M)) % 2
            grass = _fog(GRASS_A if band else GRASS_B, z0)
            road_band = band == 0
            asphalt = _fog(ASPHALT_A if road_band else ASPHALT_B, z0)
            kerb_colour = KERB_RED if int(math.floor(world_mid / 1.5)) % 2 == 0 else KERB_WHITE

            # grass (wide, then road on top)
            wide = 25.0
            pygame.draw.polygon(surface, grass, [
                proj.point(-wide, z0), proj.point(wide, z0),
                proj.point(wide, z1), proj.point(-wide, z1)])
            # kerbs on both sides
            for side in (-1, 1):
                inner = side * LANE_LIMIT_M
                outer = side * (LANE_LIMIT_M + 0.7)
                pygame.draw.polygon(surface, _fog(kerb_colour, z0), [
                    proj.point(inner, z0), proj.point(outer, z0),
                    proj.point(outer, z1), proj.point(inner, z1)])
            # tarmac
            pygame.draw.polygon(surface, asphalt, [
                proj.point(-LANE_LIMIT_M, z0), proj.point(LANE_LIMIT_M, z0),
                proj.point(LANE_LIMIT_M, z1), proj.point(-LANE_LIMIT_M, z1)])

    def _draw_paint(self, surface, proj: Projection, player_y: float) -> None:
        first = math.floor((player_y - CAM_BEHIND) / DASH_PERIOD_M) * DASH_PERIOD_M
        last = player_y - CAM_BEHIND + FAR_Z
        for lane_x in (-LANE_WIDTH / 2, LANE_WIDTH / 2):
            y = first
            while y < last:
                z0 = y - player_y + CAM_BEHIND
                z1 = z0 + DASH_LENGTH_M
                if z1 > NEAR_Z:
                    half = 0.09
                    pygame.draw.polygon(surface, _fog(PAINT, max(z0, NEAR_Z)), [
                        proj.point(lane_x - half, max(z0, NEAR_Z)), proj.point(lane_x + half, max(z0, NEAR_Z)),
                        proj.point(lane_x + half, z1), proj.point(lane_x - half, z1)])
                y += DASH_PERIOD_M

    def _draw_posts(self, surface, proj: Projection, player_y: float) -> None:
        first = math.floor((player_y - CAM_BEHIND) / POST_SPACING_M) * POST_SPACING_M
        last = player_y - CAM_BEHIND + FAR_Z
        y = first
        while y < last:
            z = y - player_y + CAM_BEHIND
            if z > NEAR_Z + 2:
                for side in (-1, 1):
                    x = side * POST_X_M
                    base = proj.point(x, z)
                    top = proj.point(x, z, h=3.0)
                    w = max(1.0, proj.width_px(0.18, z))
                    pygame.draw.line(surface, _fog(POST, z), base, top, max(1, int(w)))
            y += POST_SPACING_M

    def _draw_traffic(self, surface, proj, game, player_y, depth) -> None:
        cars = []
        for car in game.environment.traffic:
            z = depth(car.world_y)
            if NEAR_Z < z < FAR_Z:
                cars.append((z, car))
        for z, car in sorted(cars, key=lambda item: -item[0]):
            self._car(surface, proj, car.x, z, TRAFFIC_WIDTH, CAR_HEIGHT_M, car.colour,
                      braking=False)

    def _draw_player(self, surface, proj, game, player_x, readout) -> None:
        braking = readout.brake > 0.05
        flash = game.collision_flash > 0 and int(game.time_s * 10) % 2 == 0
        colour = (235, 235, 235) if flash else theme.ACCENT
        self._car(surface, proj, player_x, CAM_BEHIND, PLAYER_WIDTH_M, PLAYER_HEIGHT_M,
                  colour, braking=braking, player=True)

    def _car(self, surface, proj: Projection, x: float, z: float, width_m: float, height_m: float,
             colour, *, braking: bool, player: bool = False) -> None:
        w = proj.width_px(width_m, z)
        h = proj.width_px(height_m, z)
        cx, base_y = proj.point(x, z)
        # shadow
        shadow = pygame.Rect(0, 0, w * 1.12, max(4, w * 0.22))
        shadow.midtop = (cx, base_y - shadow.height * 0.35)
        pygame.draw.ellipse(surface, _fog((8, 9, 12), z), shadow)
        # body with a darker lower skirt
        body = pygame.Rect(0, 0, w, h * 0.78)
        body.midbottom = (cx, base_y)
        pygame.draw.rect(surface, _fog(colour, z), body, border_radius=max(2, int(w * 0.08)))
        skirt = pygame.Rect(body.x, body.bottom - body.height * 0.22, body.width, body.height * 0.22)
        pygame.draw.rect(surface, _fog(tuple(int(c * 0.55) for c in colour), z), skirt,
                         border_radius=max(2, int(w * 0.06)))
        # cabin and rear window
        cabin = pygame.Rect(0, 0, w * 0.74, h * 0.34)
        cabin.midbottom = (cx, body.top + 2)
        pygame.draw.rect(surface, _fog(GLASS, z), cabin, border_radius=max(2, int(w * 0.07)))
        pygame.draw.line(surface, _fog((70, 80, 96), z), (cabin.x + 3, cabin.y + 3),
                         (cabin.right - 3, cabin.y + 3), 1)
        # wheels peeking out below the body
        for side in (-1, 1):
            wheel = pygame.Rect(0, 0, w * 0.1, h * 0.12)
            wheel.midbottom = (cx + side * w * 0.44, base_y)
            pygame.draw.rect(surface, _fog((14, 14, 16), z), wheel, border_radius=2)
        # tail lights
        light_colour = TAIL_BRAKE if braking else TAIL_IDLE
        light_h = max(2, int(h * 0.09))
        for side in (-1, 1):
            light = pygame.Rect(0, 0, max(2, int(w * 0.2)), light_h)
            light.center = (cx + side * w * 0.36, body.top + body.height * 0.26)
            pygame.draw.rect(surface, light_colour, light, border_radius=2)
        if braking and w > 30:
            bar = pygame.Rect(0, 0, w * 0.5, max(2, int(h * 0.04)))
            bar.center = (cx, body.top + body.height * 0.26)
            pygame.draw.rect(surface, TAIL_BRAKE, bar, border_radius=2)

    def _draw_speed_streaks(self, surface, rect: pygame.Rect, game: RacingGame) -> None:
        speed_fraction = game.vehicle.speed / MAX_SPEED
        if speed_fraction < 0.35:
            return
        offset = (game.vehicle.distance * 90.0) % rect.height
        colour = lerp_colour(SKY_HORIZON, (120, 130, 150), speed_fraction)
        for i in range(10):
            y = (offset + i * rect.height / 10) % rect.height
            length = 26 + 40 * speed_fraction
            for x0 in (rect.left + 14 + (i % 3) * 8, rect.right - 14 - (i % 3) * 8):
                pygame.draw.line(surface, colour, (x0, rect.top + y), (x0, rect.top + y + length), 1)

    # --------------------------------------------------------------- cockpit
    def draw_hud(self, surface: pygame.Surface, rect: pygame.Rect, game: RacingGame,
                 readout: CockpitReadout | None = None) -> None:
        if readout is None:
            readout = readout_from_game(game)
        hud = game.hud()

        # top-left stats card
        stats = pygame.Rect(rect.x + 16, rect.y + 16, 230, 104)
        self._card(surface, stats)
        lines = [
            ("DISTANCE", f"{hud.distance_m / 1000:.2f} km"),
            ("TIME", f"{int(hud.time_s // 60):02d}:{int(hud.time_s % 60):02d}"),
            ("CRASHES", f"{hud.crashes}"),
        ]
        y = stats.y + 12
        for label, value in lines:
            surface.blit(self._font_small.render(label, True, theme.MUTED), (stats.x + 16, y + 2))
            value_surf = self._font.render(value, True, theme.TEXT)
            surface.blit(value_surf, value_surf.get_rect(topright=(stats.right - 16, y)))
            y += 28

        # top-right driving mode and tracking pills
        pills = [
            ("Built-in simulator", theme.INFO),
            ("Tracking OK" if readout.tracking_ok else "Tracking lost",
             theme.GOOD if readout.tracking_ok else theme.BAD),
        ]
        x = rect.right - 16
        for text, colour in reversed(pills):
            label = self._font_small.render(text, True, theme.TEXT_DIM)
            width = label.get_width() + 38
            x -= width
            pill = pygame.Rect(x, rect.y + 18, width, 30)
            pygame.draw.rect(surface, theme.PANEL, pill, border_radius=15)
            pygame.draw.rect(surface, theme.BORDER, pill, 1, border_radius=15)
            pygame.draw.circle(surface, colour, (pill.x + 14, pill.centery), 5)
            surface.blit(label, label.get_rect(midleft=(pill.x + 26, pill.centery)))
            x -= 8

        self._draw_cluster(surface, rect, readout)

        if not readout.tracking_ok:
            banner = self._font.render("TRACKING LOST - CONTROLS RELEASED", True, theme.WHITE)
            box = banner.get_rect(center=(rect.centerx, rect.y + 150)).inflate(30, 12)
            pygame.draw.rect(surface, theme.BAD, box, border_radius=8)
            surface.blit(banner, banner.get_rect(center=box.center))

        if readout.paused:
            overlay = pygame.Surface(rect.size, pygame.SRCALPHA)
            overlay.fill((4, 6, 10, 170))
            surface.blit(overlay, rect.topleft)
            title = self._font_big.render("PAUSED", True, theme.TEXT)
            surface.blit(title, title.get_rect(center=(rect.centerx, rect.centery - 20)))
            hint = self._font_small.render(
                "Thumbs-up or P to resume   R restart   Esc to leave", True, theme.TEXT_DIM)
            surface.blit(hint, hint.get_rect(center=(rect.centerx, rect.centery + 30)))

    def _card(self, surface, rect: pygame.Rect) -> None:
        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        panel.fill((17, 20, 27, 214))
        surface.blit(panel, rect.topleft)
        pygame.draw.rect(surface, theme.BORDER, rect, 1, border_radius=theme.RADIUS)

    def _draw_cluster(self, surface, rect: pygame.Rect, readout: CockpitReadout) -> None:
        """Speedometer (large), tachometer, and gear selector along the bottom of the view."""
        band = pygame.Rect(rect.x + 16, rect.bottom - 200, rect.width - 32, 184)
        self._card(surface, band)

        # speedometer: 270 degree sweep, 0..200 km/h
        speed_c = (band.x + 124, band.y + 98)
        self._gauge(surface, speed_c, 80, 0.0, 200.0, readout.speed_kmh, step=20,
                    danger_from=160.0, value_colour=theme.TEXT)
        speed_text = self._font_big.render(f"{readout.speed_kmh:3.0f}", True, theme.TEXT)
        surface.blit(speed_text, speed_text.get_rect(center=(speed_c[0], speed_c[1] + 2)))
        unit = self._font_small.render("km/h", True, theme.MUTED)
        surface.blit(unit, unit.get_rect(center=(speed_c[0], speed_c[1] + 42)))

        # tachometer: 0..8000 rpm, redline zone from 7000
        rpm_c = (band.x + 290, band.y + 98)
        self._gauge(surface, rpm_c, 56, 0.0, 8000.0, readout.rpm, step=1000,
                    danger_from=7000.0, value_colour=theme.TEXT_DIM, scale=1000.0)
        rpm_label = self._font_small.render("RPM x1000", True, theme.MUTED)
        surface.blit(rpm_label, rpm_label.get_rect(center=(rpm_c[0], rpm_c[1] + 42)))

        # pedals and gear
        bars_x = band.x + 380
        bars_w = band.width - 380 - 200
        self._pedal_bar(surface, pygame.Rect(bars_x, band.y + 30, bars_w, 14), "Throttle",
                        readout.throttle, theme.GOOD)
        self._pedal_bar(surface, pygame.Rect(bars_x, band.y + 80, bars_w, 14), "Brake",
                        readout.brake, theme.BAD)

        gear_box = pygame.Rect(band.right - 150, band.y + 18, 120, 134)
        pygame.draw.rect(surface, theme.PANEL_LO, gear_box, border_radius=theme.RADIUS)
        pygame.draw.rect(surface, theme.BORDER, gear_box, 1, border_radius=theme.RADIUS)
        gl = self._font_small.render("GEAR", True, theme.MUTED)
        surface.blit(gl, gl.get_rect(center=(gear_box.centerx, gear_box.y + 22)))
        gv = self._font_big.render(str(readout.gear), True, theme.TEXT)
        surface.blit(gv, gv.get_rect(center=(gear_box.centerx, gear_box.centery + 14)))

    def _pedal_bar(self, surface, rect: pygame.Rect, label: str, value: float, colour) -> None:
        text = self._font_small.render(label, True, theme.TEXT_DIM)
        surface.blit(text, (rect.x, rect.y - 20))
        pygame.draw.rect(surface, theme.PANEL_LO, rect, border_radius=rect.height // 2)
        fill = max(0.0, min(1.0, value))
        if fill > 0.01:
            pygame.draw.rect(surface, colour, (rect.x, rect.y, max(rect.height, int(rect.width * fill)),
                                               rect.height), border_radius=rect.height // 2)

    def _gauge(self, surface, centre, radius: int, low: float, high: float, value: float, *,
               step: float, danger_from: float, value_colour, scale: float = 1.0) -> None:
        start_deg, sweep = 135.0, 270.0     # screen angles, clockwise from the bottom-left
        def angle_for(v: float) -> float:
            frac = (v - low) / (high - low)
            return math.radians(start_deg + sweep * max(0.0, min(1.0, frac)))

        def polar(v: float, r: float) -> tuple[float, float]:
            a = angle_for(v)
            return (centre[0] + r * math.cos(a), centre[1] + r * math.sin(a))

        # track and danger zone
        arc_rect = pygame.Rect(centre[0] - radius, centre[1] - radius, 2 * radius, 2 * radius)
        pygame.draw.arc(surface, theme.PANEL_HI, arc_rect, math.radians(start_deg),
                        math.radians(start_deg + sweep), max(6, radius // 9))
        self._arc(surface, centre, radius, danger_from, high, theme.ACCENT_DIM, low, high)
        # value
        self._arc(surface, centre, radius, low, value, value_colour, low, high,
                  width=max(6, radius // 9))
        # ticks
        v = low
        while v <= high + 1e-6:
            major = abs((v / step) % 2) < 1e-6 or v in (low, high)
            inner = radius - (radius * 0.22 if major else radius * 0.12)
            pygame.draw.line(surface, theme.MUTED if major else theme.BORDER,
                             polar(v, inner), polar(v, radius - 4), 2 if major else 1)
            v += step
        # needle
        pygame.draw.line(surface, theme.ACCENT, centre, polar(value, radius * 0.78), 3)
        pygame.draw.circle(surface, theme.PANEL_HI, centre, 9)
        pygame.draw.circle(surface, theme.ACCENT, centre, 4)

    def _arc(self, surface, centre, radius, v0, v1, colour, low, high, width=None) -> None:
        if v1 <= v0:
            return
        start = math.radians(135.0 + 270.0 * (v0 - low) / (high - low))
        end = math.radians(135.0 + 270.0 * (min(v1, high) - low) / (high - low))
        rect = pygame.Rect(centre[0] - radius, centre[1] - radius, 2 * radius, 2 * radius)
        pygame.draw.arc(surface, colour, rect, start, end, width or max(6, radius // 9))
