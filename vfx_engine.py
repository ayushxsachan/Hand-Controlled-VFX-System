from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np


Point = Tuple[int, int]


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    color: Tuple[int, int, int]
    radius: float
    drag: float = 0.94
    gravity: float = 0.0

    def update(self) -> bool:
        self.x += self.vx
        self.y += self.vy
        self.vx *= self.drag
        self.vy = self.vy * self.drag + self.gravity
        self.life -= 1.0
        return self.life > 0

    @property
    def alpha(self) -> float:
        return max(self.life / max(self.max_life, 1e-5), 0.0)


@dataclass
class Shockwave:
    x: float
    y: float
    radius: float
    speed: float
    life: float
    max_life: float
    color: Tuple[int, int, int]
    thickness: int

    def update(self) -> bool:
        self.radius += self.speed
        self.life -= 1.0
        return self.life > 0

    @property
    def alpha(self) -> float:
        return max(self.life / max(self.max_life, 1e-5), 0.0)


class VFXEngine:
    """Layered real-time visual effects driven by gesture and audio energy."""

    def __init__(self) -> None:
        self.particles: List[Particle] = []
        self.shockwaves: List[Shockwave] = []
        self.trail: Deque[Tuple[Point, float]] = deque(maxlen=52)
        self.last_index_tip: Optional[Point] = None
        self.last_mode = "aura"
        self.rotation = 0.0
        self.last_time = time.perf_counter()
        self.last_beat_time = 0.0

    def update(
        self,
        hand: Optional[object],
        audio_state: Dict[str, float | bool | str],
        active_mode: str,
        frame_shape: Tuple[int, int, int],
    ) -> None:
        del frame_shape
        now = time.perf_counter()
        delta = min(now - self.last_time, 0.05)
        self.last_time = now
        self.rotation += 1.4 * delta + float(audio_state["intensity"]) * 0.18

        if hand is not None:
            index_tip = hand.index_tip
            palm = hand.palm_center
            movement = self._distance(index_tip, self.last_index_tip) if self.last_index_tip else 0.0
            self.trail.append((index_tip, float(audio_state["intensity"])))

            self._spawn_follow_particles(index_tip, movement, active_mode, audio_state)
            self._spawn_floating_particles(hand, active_mode, audio_state)

            if bool(audio_state["beat_pulse"]) and now - self.last_beat_time > 0.12:
                self.trigger_beat_burst(palm, audio_state, active_mode)
                self.last_beat_time = now

            self.last_index_tip = index_tip
        else:
            self.last_index_tip = None

        alive_particles: List[Particle] = []
        for particle in self.particles:
            if particle.update():
                alive_particles.append(particle)
        self.particles = alive_particles

        alive_waves: List[Shockwave] = []
        for wave in self.shockwaves:
            if wave.update():
                alive_waves.append(wave)
        self.shockwaves = alive_waves
        self.last_mode = active_mode

    def render(
        self,
        frame: np.ndarray,
        hand: Optional[object],
        audio_state: Dict[str, float | bool | str],
        active_mode: str,
    ) -> np.ndarray:
        effect_layer = np.zeros_like(frame)
        additive_layer = np.zeros_like(frame)

        self._draw_particles(effect_layer)
        self._draw_shockwaves(effect_layer)
        self._draw_neon_trail(effect_layer, audio_state)

        if hand is not None:
            self._draw_pulse_circle(effect_layer, hand.palm_center, audio_state)
            self._draw_floating_orbit(additive_layer, hand.palm_center, audio_state)

            if active_mode == "fireball":
                self._draw_fireball(effect_layer, hand, audio_state)
            elif active_mode == "lightning":
                self._draw_lightning(effect_layer, hand, audio_state)
            elif active_mode == "neon":
                self._draw_neon_hand(additive_layer, hand, audio_state)
            elif active_mode == "explosion":
                self._draw_explosion_charge(effect_layer, hand, audio_state)
            elif active_mode == "spell":
                self._draw_magic_spell(effect_layer, hand, audio_state)
            else:
                self._draw_aura(effect_layer, hand, audio_state)

        glow_blend = cv2.addWeighted(frame, 1.0, effect_layer, 0.92, 0.0)
        return cv2.addWeighted(glow_blend, 1.0, additive_layer, 0.65, 0.0)

    def trigger_explosion(
        self,
        point: Point,
        power: float = 1.0,
        color: Tuple[int, int, int] = (60, 180, 255),
    ) -> None:
        particle_count = int(26 + power * 24)
        for _ in range(particle_count):
            angle = random.uniform(0, math.tau)
            speed = random.uniform(3.2, 8.8) * (0.9 + power * 0.45)
            self.particles.append(
                Particle(
                    x=point[0],
                    y=point[1],
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed,
                    life=random.uniform(16, 30),
                    max_life=30,
                    color=color,
                    radius=random.uniform(2.0, 5.6),
                    drag=0.92,
                    gravity=0.08,
                )
            )

        for scale, tone in ((22, color), (38, (255, 255, 255)), (56, (0, 190, 255))):
            self.shockwaves.append(
                Shockwave(
                    x=point[0],
                    y=point[1],
                    radius=scale * 0.3,
                    speed=scale * 0.18,
                    life=18 + power * 8,
                    max_life=18 + power * 8,
                    color=tone,
                    thickness=max(1, int(2 + power * 2)),
                )
            )

    def trigger_beat_burst(
        self,
        point: Point,
        audio_state: Dict[str, float | bool | str],
        active_mode: str,
    ) -> None:
        palette = {
            "fireball": (40, 150, 255),
            "lightning": (255, 245, 120),
            "neon": (255, 90, 220),
            "spell": (120, 255, 220),
            "explosion": (80, 200, 255),
            "aura": (120, 255, 180),
        }
        self.trigger_explosion(
            point=point,
            power=0.45 + float(audio_state["beat_strength"]) * 0.85,
            color=palette.get(active_mode, (90, 220, 255)),
        )

    def _spawn_follow_particles(
        self,
        index_tip: Point,
        movement: float,
        active_mode: str,
        audio_state: Dict[str, float | bool | str],
    ) -> None:
        if movement < 1.5:
            return

        color_map = {
            "fireball": (70, 180, 255),
            "lightning": (255, 255, 150),
            "neon": (255, 120, 240),
            "spell": (170, 255, 220),
            "explosion": (120, 220, 255),
            "aura": (160, 255, 170),
        }
        color = color_map.get(active_mode, (180, 255, 255))
        density = min(int(movement / 5) + 1, 5)
        power = 0.5 + float(audio_state["intensity"]) * 0.8

        for _ in range(density):
            self.particles.append(
                Particle(
                    x=index_tip[0] + random.uniform(-7, 7),
                    y=index_tip[1] + random.uniform(-7, 7),
                    vx=random.uniform(-1.8, 1.8) * power,
                    vy=random.uniform(-2.6, 0.8) * power,
                    life=random.uniform(10, 20),
                    max_life=20,
                    color=color,
                    radius=random.uniform(1.8, 3.4),
                    drag=0.9,
                    gravity=0.01,
                )
            )

    def _spawn_floating_particles(
        self,
        hand: object,
        active_mode: str,
        audio_state: Dict[str, float | bool | str],
    ) -> None:
        if random.random() > 0.55:
            return

        fingertips = [hand.landmarks_px[idx] for idx in (4, 8, 12, 16, 20)]
        anchor = random.choice(fingertips + [hand.palm_center, hand.index_tip])
        palette = {
            "fireball": (40, 130, 255),
            "lightning": (255, 240, 140),
            "neon": (255, 110, 220),
            "spell": (140, 255, 220),
            "explosion": (80, 200, 255),
            "aura": (150, 255, 170),
        }
        color = palette.get(active_mode, (180, 255, 255))
        lift = 0.5 + float(audio_state["bass"]) * 1.4

        self.particles.append(
            Particle(
                x=anchor[0] + random.uniform(-18, 18),
                y=anchor[1] + random.uniform(-18, 18),
                vx=random.uniform(-0.8, 0.8),
                vy=random.uniform(-1.6, -0.3) * lift,
                life=random.uniform(18, 34),
                max_life=34,
                color=color,
                radius=random.uniform(1.4, 3.2),
                drag=0.97,
                gravity=-0.005,
            )
        )

    def _draw_particles(self, layer: np.ndarray) -> None:
        for particle in self.particles:
            alpha = particle.alpha
            radius = max(1, int(particle.radius * (0.6 + alpha * 0.9)))
            color = tuple(int(channel * alpha) for channel in particle.color)
            cv2.circle(layer, (int(particle.x), int(particle.y)), radius * 3, color, -1, cv2.LINE_AA)
            cv2.circle(layer, (int(particle.x), int(particle.y)), radius, (255, 255, 255), -1, cv2.LINE_AA)

    def _draw_shockwaves(self, layer: np.ndarray) -> None:
        for wave in self.shockwaves:
            alpha = wave.alpha
            color = tuple(int(channel * alpha) for channel in wave.color)
            cv2.circle(
                layer,
                (int(wave.x), int(wave.y)),
                int(wave.radius),
                color,
                max(1, int(wave.thickness * alpha + 1)),
                cv2.LINE_AA,
            )

    def _draw_pulse_circle(
        self,
        layer: np.ndarray,
        center: Point,
        audio_state: Dict[str, float | bool | str],
    ) -> None:
        energy = float(audio_state["intensity"])
        beat = float(audio_state["beat_strength"])
        radius = int(42 + energy * 54 + beat * 22)
        color = (
            int(80 + beat * 100),
            int(160 + energy * 70),
            int(255),
        )
        for offset in (0, 10, 20):
            cv2.circle(layer, center, radius + offset, color, 1, cv2.LINE_AA)

    def _draw_fireball(
        self,
        layer: np.ndarray,
        hand: object,
        audio_state: Dict[str, float | bool | str],
    ) -> None:
        center = hand.index_tip
        palm = hand.palm_center
        energy = float(audio_state["intensity"])
        beat = float(audio_state["beat_strength"])
        radius = int(18 + energy * 24 + beat * 14)

        cv2.line(layer, palm, center, (30, 120, 255), 2, cv2.LINE_AA)
        for glow_scale, color in (
            (3.2, (20, 90, 255)),
            (2.3, (30, 150, 255)),
            (1.4, (80, 220, 255)),
        ):
            cv2.circle(layer, center, int(radius * glow_scale), color, -1, cv2.LINE_AA)
        cv2.circle(layer, center, radius, (255, 255, 255), -1, cv2.LINE_AA)

        for idx in range(6):
            angle = self.rotation * 2.1 + idx * (math.tau / 6)
            orbit = int(radius * 1.8)
            ember = (
                int(center[0] + math.cos(angle) * orbit),
                int(center[1] + math.sin(angle) * orbit),
            )
            cv2.circle(layer, ember, 4, (90, 210, 255), -1, cv2.LINE_AA)

    def _draw_aura(
        self,
        layer: np.ndarray,
        hand: object,
        audio_state: Dict[str, float | bool | str],
    ) -> None:
        bass = float(audio_state["bass"])
        palm = hand.palm_center
        fingertips = [hand.landmarks_px[idx] for idx in (4, 8, 12, 16, 20)]
        ring_size = int(12 + bass * 10)
        for tip in fingertips:
            cv2.circle(layer, tip, ring_size * 2, (70, 220, 120), -1, cv2.LINE_AA)
            cv2.circle(layer, tip, ring_size, (170, 255, 210), -1, cv2.LINE_AA)
            cv2.line(layer, palm, tip, (50, 170, 100), 1, cv2.LINE_AA)
        cv2.circle(layer, palm, 42 + int(bass * 20), (80, 240, 150), 2, cv2.LINE_AA)

    def _draw_lightning(
        self,
        layer: np.ndarray,
        hand: object,
        audio_state: Dict[str, float | bool | str],
    ) -> None:
        palm = hand.palm_center
        fingertips = [hand.index_tip]
        if hand.finger_states["middle"]:
            fingertips.append(hand.landmarks_px[12])
        energy = 0.6 + float(audio_state["beat_strength"]) * 0.9

        for target in fingertips:
            arc_points = self._build_arc_points(palm, target, jitter=12 + int(energy * 10))
            cv2.polylines(layer, [np.array(arc_points, dtype=np.int32)], False, (255, 220, 120), 6, cv2.LINE_AA)
            cv2.polylines(layer, [np.array(arc_points, dtype=np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)

    def _draw_neon_trail(
        self,
        layer: np.ndarray,
        audio_state: Dict[str, float | bool | str],
    ) -> None:
        if len(self.trail) < 2:
            return

        beat = float(audio_state["beat_strength"])
        points = list(self.trail)
        for idx in range(1, len(points)):
            start, start_energy = points[idx - 1]
            end, end_energy = points[idx]
            alpha = idx / len(points)
            color = (
                int(80 + 150 * alpha),
                int(255 * (1.0 - alpha * 0.45)),
                int(
                    np.clip(
                        180 + 75 * math.sin(self.rotation + alpha * 4.0) + beat * 50,
                        0,
                        255,
                    )
                ),
            )
            thickness = max(1, int(2 + alpha * 9))
            cv2.line(layer, start, end, color, thickness, cv2.LINE_AA)
            if end_energy > 0.45:
                cv2.circle(layer, end, max(2, thickness // 2), (255, 255, 255), -1, cv2.LINE_AA)

    def _draw_neon_hand(
        self,
        layer: np.ndarray,
        hand: object,
        audio_state: Dict[str, float | bool | str],
    ) -> None:
        color = (255, 120, 240)
        beat = float(audio_state["beat_strength"])
        for idx in (8, 12, 16):
            tip = hand.landmarks_px[idx]
            cv2.circle(layer, tip, 20 + int(beat * 10), color, 2, cv2.LINE_AA)
        cv2.circle(layer, hand.palm_center, 32 + int(beat * 20), (150, 255, 255), 1, cv2.LINE_AA)

    def _draw_magic_spell(
        self,
        layer: np.ndarray,
        hand: object,
        audio_state: Dict[str, float | bool | str],
    ) -> None:
        center = hand.palm_center
        beat = float(audio_state["beat_strength"])
        outer_radius = 54 + int(beat * 16)
        inner_radius = 28 + int(beat * 8)

        cv2.circle(layer, center, outer_radius, (110, 255, 230), 2, cv2.LINE_AA)
        cv2.circle(layer, center, inner_radius, (255, 220, 140), 2, cv2.LINE_AA)
        for idx in range(10):
            angle = self.rotation + idx * (math.tau / 10)
            p1 = (
                int(center[0] + math.cos(angle) * inner_radius),
                int(center[1] + math.sin(angle) * inner_radius),
            )
            p2 = (
                int(center[0] + math.cos(angle) * outer_radius),
                int(center[1] + math.sin(angle) * outer_radius),
            )
            cv2.line(layer, p1, p2, (150, 255, 200), 1, cv2.LINE_AA)
            cv2.circle(layer, p2, 4, (255, 255, 255), -1, cv2.LINE_AA)

    def _draw_explosion_charge(
        self,
        layer: np.ndarray,
        hand: object,
        audio_state: Dict[str, float | bool | str],
    ) -> None:
        center = hand.palm_center
        intensity = float(audio_state["intensity"])
        beat = float(audio_state["beat_strength"])
        radius = int(26 + intensity * 18 + beat * 16)
        cv2.circle(layer, center, radius * 2, (30, 140, 255), -1, cv2.LINE_AA)
        cv2.circle(layer, center, radius, (255, 255, 255), -1, cv2.LINE_AA)
        for idx in range(8):
            angle = self.rotation * 1.8 + idx * (math.tau / 8)
            end = (
                int(center[0] + math.cos(angle) * (radius * 2.3)),
                int(center[1] + math.sin(angle) * (radius * 2.3)),
            )
            cv2.line(layer, center, end, (80, 220, 255), 2, cv2.LINE_AA)

    def _draw_floating_orbit(
        self,
        layer: np.ndarray,
        center: Point,
        audio_state: Dict[str, float | bool | str],
    ) -> None:
        orbit = 70 + int(float(audio_state["intensity"]) * 18)
        for idx in range(6):
            angle = self.rotation + idx * (math.tau / 6)
            dot = (
                int(center[0] + math.cos(angle) * orbit),
                int(center[1] + math.sin(angle) * (orbit * 0.55)),
            )
            cv2.circle(layer, dot, 3, (255, 255, 255), -1, cv2.LINE_AA)

    @staticmethod
    def _build_arc_points(start: Point, end: Point, jitter: int) -> List[Point]:
        points = [start]
        steps = 6
        for step in range(1, steps):
            t = step / steps
            x = int(start[0] + (end[0] - start[0]) * t + random.randint(-jitter, jitter))
            y = int(start[1] + (end[1] - start[1]) * t + random.randint(-jitter, jitter))
            points.append((x, y))
        points.append(end)
        return points

    @staticmethod
    def _distance(point_a: Point, point_b: Optional[Point]) -> float:
        if point_b is None:
            return 0.0
        return float(np.linalg.norm(np.subtract(point_a, point_b)))
