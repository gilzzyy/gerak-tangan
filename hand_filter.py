"""
Hand Tracking Filter - Flying Love & High-FPS Async
Aplikasi filter webcam real-time berbasis gestur tangan (Python, OpenCV, MediaPipe, NumPy).

Kontrol Keyboard:
    [1] Filter Extreme Thunderstorm (langsung nyala)
    [2] Filter Flying Love Stream (langsung nyala)
    [3] Filter Cyberpunk Laser Club (langsung nyala)
    [0] Mode Gestur Otomatis (filter mati saat tidak ada pose)
    [M] Mirror ON/OFF
    [F] Fullscreen ON/OFF
    [C] Ganti Kamera
    [D] Mode Debug Gestur (untuk kalibrasi ambang)
    [S] Simpan Tangkapan Layar (PNG ke folder output/)
    [Q] / [Esc] Keluar
"""

from __future__ import annotations

import ctypes
import io
import math
import os
import random
import sys
import tempfile
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# =============================================================================
# 1. KONSTANTA, KONFIGURASI & PALET WARNA
# =============================================================================

WINDOW_NAME = "Hand Tracking Filter - Flying Love & High-FPS Async"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# Resolusi kamera (render) & inferensi (MediaPipe)
CAM_WIDTH = 1280
CAM_HEIGHT = 720
INFER_WIDTH = 640
INFER_HEIGHT = 480

# Palet warna skeleton (format BGR OpenCV — sesuai spesifikasi BRD)
COLOR_SKELETON_NORMAL = (0, 255, 170)      # Hijau neon
COLOR_SKELETON_RAIN = (255, 210, 120)      # Biru muda
COLOR_SKELETON_LOVE = (210, 110, 255)      # Pink/ungu

DISCO_COLORS: List[Tuple[int, int, int]] = [
    (255, 0, 255),    # Magenta
    (255, 255, 0),    # Cyan neon
    (180, 0, 255),    # Pink elektrik
    (0, 255, 255),    # Kuning neon
    (0, 255, 140),    # Hijau cyber
    (255, 110, 0),    # Biru elektrik
    (0, 140, 255),    # Oranye neon
    (255, 50, 180),   # Ungu neon
]

LOVE_COLORS: List[Tuple[int, int, int]] = [
    (210, 110, 255),
    (180, 60, 255),
    (230, 150, 255),
    (145, 70, 255),
    (255, 130, 230),
]

# Koneksi standar 21 landmark tangan MediaPipe
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # Ibu jari
    (0, 5), (5, 6), (6, 7), (7, 8),          # Telunjuk
    (0, 9), (9, 10), (10, 11), (11, 12),     # Tengah
    (0, 13), (13, 14), (14, 15), (15, 16),   # Manis
    (0, 17), (17, 18), (18, 19), (19, 20),   # Kelingking
    (5, 9), (9, 13), (13, 17),               # Telapak
)
FINGERTIP_IDS: Tuple[int, ...] = (4, 8, 12, 16, 20)

# Ambang gestur (koordinat ternormalisasi 0..1 — bisa dikalibrasi dengan mode Debug [D])
RAIN_WRIST_Y_MAX = 0.58         # Pergelangan/telapak di atas garis bahu (dilonggarkan)
RAIN_MCP_Y_MAX = 0.50
LOVE_INDEX_DIST_MAX = 0.14      # Jarak ujung telunjuk kiri-kanan (dilonggarkan)
LOVE_THUMB_DIST_MAX = 0.16      # Jarak ujung ibu jari kiri-kanan (dilonggarkan)
DISCO_PINCH_DIST_MAX = 0.085    # Jarak ujung ibu jari-telunjuk per tangan (dilonggarkan)
DISCO_WRIST_Y_MAX = 0.88        # Posisi tangan di atas garis dada

# Debounce & hysteresis (detik) — debounce singkat agar filter cepat muncul,
# hysteresis cukup panjang agar tidak berkedip saat 1-2 frame tracking terlewat
GESTURE_DEBOUNCE: Dict[str, float] = {
    "RAIN": 0.06,
    "LOVE": 0.05,
    "DISCO": 0.05,
}
GESTURE_RELEASE_HYSTERESIS = 0.40

# Batas maksimum partikel (NFR-04: stabilitas memori & performa ≥ 60 FPS)
MAX_RAIN_DROPS = 150
MAX_SPLASHES = 85
MAX_FLYING_HEARTS = 100
MAX_SPARKLES = 85
MAX_LOVE_RINGS = 14
MAX_TRAIL_LEN = 10

# Label filter di kiri atas layar (FR-05, FR-06, FR-07)
FILTER_LABELS: Dict[str, str] = {
    "RAIN": "FILTER: EXTREME THUNDERSTORM",
    "LOVE": "FILTER: FLYING LOVE STREAM",
    "DISCO": "FILTER: CYBERPUNK LASER CLUB",
}


# =============================================================================
# 2. KELAS & DAFTAR PARTIKEL
# =============================================================================

@dataclass
class RainDrop:
    x: float
    y: float
    vx: float
    vy: float
    length: float
    thickness: int
    brightness: int


@dataclass
class SplashParticle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    radius: int


@dataclass
class FlyingHeart:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    max_size: float
    phase: float
    sway_amp: float
    sway_freq: float
    life: float
    max_life: float
    color: Tuple[int, int, int]


@dataclass
class SparkleParticle:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    life: float
    max_life: float
    color: Tuple[int, int, int]


@dataclass
class LoveRing:
    x: float
    y: float
    radius: float
    max_radius: float
    speed: float
    life: float
    max_life: float
    color: Tuple[int, int, int]


@dataclass
class LightningBolt:
    segments: List[Tuple[Tuple[int, int], Tuple[int, int], int]]
    life: float
    max_life: float


# Daftar partikel global (dibersihkan bersamaan saat tidak ada gestur — FR-08)
rain_drops: List[RainDrop] = []
splashes: List[SplashParticle] = []
lightning_bolts: List[LightningBolt] = []
flying_hearts: List[FlyingHeart] = []
sparkle_particles: List[SparkleParticle] = []
love_rings: List[LoveRing] = []
finger_trails: Dict[int, deque] = {i: deque(maxlen=MAX_TRAIL_LEN) for i in range(10)}


class EffectState:
    """Menyimpan state animasi & cache buffer agar render tetap ringan."""

    def __init__(self) -> None:
        self.flash_alpha: float = 0.0
        self.next_lightning_time: float = 0.0
        self.last_heart_spawn: float = 0.0
        self.last_ring_spawn: float = 0.0
        self.eq_levels: np.ndarray = np.zeros(24, dtype=np.float32)
        self.eq_peaks: np.ndarray = np.zeros(24, dtype=np.float32)
        self.smoothed_love_center: Optional[Tuple[float, float]] = None

        # Cache vignette pink & layer tint per (h, w) agar nol alokasi per frame
        self._vignette_shape: Tuple[int, int] = (0, 0)
        self._pink_vig_mul_u8: Optional[np.ndarray] = None
        self._pink_vig_add_u8: Optional[np.ndarray] = None
        self._pink_tint_layer: Optional[np.ndarray] = None
        self._blue_tint_layer: Optional[np.ndarray] = None
        self._disco_tint_layers: List[np.ndarray] = []
        self._heart_unit_pts: np.ndarray = self._build_unit_heart_polygon(24)

    @staticmethod
    def _build_unit_heart_polygon(num_points: int = 24) -> np.ndarray:
        t = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=False)
        x = 16.0 * (np.sin(t) ** 3)
        y = -(13.0 * np.cos(t) - 5.0 * np.cos(2.0 * t) - 2.0 * np.cos(3.0 * t) - np.cos(4.0 * t))
        pts = np.stack([x, y], axis=1) / 17.0
        return pts.astype(np.float32)

    def ensure_cached_buffers(self, h: int, w: int) -> None:
        if self._vignette_shape == (h, w):
            return
        self._vignette_shape = (h, w)
        yy, xx = np.ogrid[:h, :w]
        nx = (xx - w * 0.5) / (w * 0.5)
        ny = (yy - h * 0.5) / (h * 0.5)
        dist = np.sqrt(nx * nx + ny * ny)
        vignette = (np.clip((dist - 0.52) / 0.85, 0.0, 1.0) ** 1.7) * 0.52

        inv_u8 = np.clip((1.0 - vignette) * 255.0, 0, 255).astype(np.uint8)
        self._pink_vig_mul_u8 = np.repeat(inv_u8[:, :, None], 3, axis=2)

        pink_edge = np.array([210.0, 50.0, 255.0], dtype=np.float32)
        self._pink_vig_add_u8 = np.clip(vignette[:, :, None] * pink_edge, 0, 255).astype(np.uint8)

        self._pink_tint_layer = np.full((h, w, 3), (185, 70, 245), dtype=np.uint8)
        self._blue_tint_layer = np.full((h, w, 3), (110, 48, 12), dtype=np.uint8)
        self._disco_tint_layers = [
            np.full((h, w, 3), col, dtype=np.uint8) for col in DISCO_COLORS
        ]


def clear_all_particles(effect_state: EffectState) -> None:
    """Membersihkan seluruh partikel saat filter mati (FR-08)."""
    rain_drops.clear()
    splashes.clear()
    lightning_bolts.clear()
    flying_hearts.clear()
    sparkle_particles.clear()
    love_rings.clear()
    for k in finger_trails:
        finger_trails[k].clear()
    effect_state.flash_alpha = 0.0
    effect_state.smoothed_love_center = None


# =============================================================================
# 3. FUNGSI GAMBAR SKELETON NEON
# =============================================================================

def get_skeleton_color(active_filter: Optional[str], now: float) -> Tuple[int, int, int]:
    """Mengembalikan warna skeleton sesuai mode aktif (BGR OpenCV)."""
    if active_filter == "DISCO":
        return DISCO_COLORS[int(now * 12.0) % len(DISCO_COLORS)]
    if active_filter == "LOVE":
        return COLOR_SKELETON_LOVE
    if active_filter == "RAIN":
        return COLOR_SKELETON_RAIN
    return COLOR_SKELETON_NORMAL


def draw_hand_skeleton(
    frame: np.ndarray,
    hand_lms: List[Tuple[float, float, float]],
    w: int,
    h: int,
    color: Tuple[int, int, int],
) -> None:
    """Menggambar skeleton tangan 21 landmark dengan efek garis neon."""
    pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in hand_lms]
    glow_color = (
        max(0, int(color[0] * 0.45)),
        max(0, int(color[1] * 0.45)),
        max(0, int(color[2] * 0.45)),
    )

    # Lapisan glow luar
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], glow_color, 6, cv2.LINE_AA)
    # Garis inti neon
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)

    # Titik sendi & ujung jari
    for idx, pt in enumerate(pts):
        if idx in FINGERTIP_IDS:
            cv2.circle(frame, pt, 7, glow_color, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 4, color, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 2, (255, 255, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, pt, 4, color, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 2, (245, 245, 245), -1, cv2.LINE_AA)


# =============================================================================
# 4. FUNGSI STATUS JARI & MESIN KLASIFIKASI GESTUR
# =============================================================================

def _dist2d(p1: Tuple[float, float, float], p2: Tuple[float, float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def analyze_hand_fingers(hand_lms: List[Tuple[float, float, float]]) -> Dict[str, object]:
    """Menghitung status 5 jari (terentang/menekuk) dan metrik geometri satu tangan."""
    wrist = hand_lms[0]
    middle_mcp = hand_lms[9]
    hand_size = max(_dist2d(wrist, middle_mcp), 1e-4)

    # Ibu jari: bandingkan jarak ujung (4) vs sendi (3) terhadap pangkal kelingking (17) & telunjuk (5)
    thumb_to_pinky = _dist2d(hand_lms[4], hand_lms[17])
    thumb_ip_to_pinky = _dist2d(hand_lms[3], hand_lms[17])
    thumb_to_index_mcp = _dist2d(hand_lms[4], hand_lms[5])
    thumb_extended = (
        thumb_to_pinky > thumb_ip_to_pinky * 1.07
        and thumb_to_index_mcp > hand_size * 0.42
    )
    thumb_up = thumb_extended and (hand_lms[4][1] < hand_lms[3][1] < hand_lms[2][1])

    # 4 jari lainnya: jarak ujung (tip) vs sendi tengah (pip) terhadap pergelangan (0)
    finger_specs = (
        ("index", 5, 6, 8),
        ("middle", 9, 10, 12),
        ("ring", 13, 14, 16),
        ("pinky", 17, 18, 20),
    )
    extended: Dict[str, bool] = {"thumb": thumb_extended}
    curled_non_thumb = 0
    for name, mcp_i, pip_i, tip_i in finger_specs:
        d_tip = _dist2d(wrist, hand_lms[tip_i])
        d_pip = _dist2d(wrist, hand_lms[pip_i])
        d_mcp_tip = _dist2d(hand_lms[mcp_i], hand_lms[tip_i])
        is_ext = (d_tip > d_pip * 1.12) and (d_mcp_tip > hand_size * 0.55)
        extended[name] = is_ext
        if not is_ext:
            curled_non_thumb += 1

    pinch_dist = _dist2d(hand_lms[4], hand_lms[8])

    return {
        "extended": extended,
        "thumb_up": thumb_up,
        "curled_non_thumb": curled_non_thumb,
        "pinch_dist": pinch_dist,
        "wrist_y": wrist[1],
        "mcp_y": middle_mcp[1],
        "hand_size": hand_size,
    }


def classify_raw_gesture(
    hands_lms: List[List[Tuple[float, float, float]]],
) -> Tuple[str, Optional[Tuple[float, float]], Dict[str, object]]:
    """
    Klasifikasi gestur mentah per frame:
    NONE, THUMBS_UP, RAIN, LOVE, DISCO.
    """
    debug: Dict[str, object] = {
        "hands_count": len(hands_lms),
        "per_hand": [],
        "index_pair_dist": None,
        "thumb_pair_dist": None,
    }

    if not hands_lms:
        return "NONE", None, debug

    infos = [analyze_hand_fingers(h) for h in hands_lms]
    debug["per_hand"] = infos

    if len(hands_lms) < 2:
        return "NONE", None, debug

    h0, h1 = hands_lms[0], hands_lms[1]
    i0, i1 = infos[0], infos[1]

    # Jarak antar kedua tangan untuk deteksi LOVE
    idx_pair_dist = _dist2d(h0[8], h1[8])
    thm_pair_dist = _dist2d(h0[4], h1[4])
    wrist_pair_dist = _dist2d(h0[0], h1[0])
    debug["index_pair_dist"] = idx_pair_dist
    debug["thumb_pair_dist"] = thm_pair_dist

    # 1. LOVE: kedua tangan menyatu membentuk hati (ujung telunjuk & ibu jari bertemu)
    if (
        idx_pair_dist < LOVE_INDEX_DIST_MAX
        and thm_pair_dist < LOVE_THUMB_DIST_MAX
        and wrist_pair_dist > 0.04
    ):
        cx = (h0[8][0] + h1[8][0] + h0[4][0] + h1[4][0]) * 0.25
        cy = (h0[8][1] + h1[8][1] + h0[4][1] + h1[4][1]) * 0.25
        return "LOVE", (cx, cy), debug

    # 2. DISCO: kedua tangan pose cubit (finger-heart) & terangkat di atas dada
    both_pinch = (
        i0["pinch_dist"] < min(DISCO_PINCH_DIST_MAX, 0.45 * i0["hand_size"])
        and i1["pinch_dist"] < min(DISCO_PINCH_DIST_MAX, 0.45 * i1["hand_size"])
    )
    both_above_chest = (
        i0["wrist_y"] < DISCO_WRIST_Y_MAX
        and i1["wrist_y"] < DISCO_WRIST_Y_MAX
    )
    if both_pinch and both_above_chest:
        return "DISCO", None, debug

    # 3. RAIN: kedua tangan diangkat tinggi (di atas bahu/kepala), jari menekuk (cakar) — ibu jari bebas
    both_raised_high = (
        (i0["wrist_y"] < RAIN_WRIST_Y_MAX or i0["mcp_y"] < RAIN_MCP_Y_MAX)
        and (i1["wrist_y"] < RAIN_WRIST_Y_MAX or i1["mcp_y"] < RAIN_MCP_Y_MAX)
    )
    both_claw = i0["curled_non_thumb"] >= 2 and i1["curled_non_thumb"] >= 2
    if both_raised_high and both_claw:
        return "RAIN", None, debug

    # 4. THUMBS_UP: kedua tangan jempol ke atas, jari lain menekuk (tidak menyalakan filter)
    both_thumbs_up = (
        i0["thumb_up"]
        and i1["thumb_up"]
        and i0["curled_non_thumb"] >= 3
        and i1["curled_non_thumb"] >= 3
    )
    if both_thumbs_up:
        return "THUMBS_UP", None, debug

    return "NONE", None, debug


class GestureStabilizer:
    """Mengelola debounce aktivasi & hysteresis pelepasan agar filter tidak berkedip."""

    def __init__(self) -> None:
        self.active_filter: Optional[str] = None
        self.candidate_filter: Optional[str] = None
        self.candidate_since: float = 0.0
        self.last_active_seen: float = 0.0
        self.raw_gesture: str = "NONE"

    def update(self, raw_gesture: str, now: float) -> Tuple[Optional[str], bool]:
        """
        Memperbarui state filter aktif.
        Mengembalikan (active_filter, just_deactivated_or_changed).
        """
        self.raw_gesture = raw_gesture
        prev_filter = self.active_filter
        target_filter = raw_gesture if raw_gesture in GESTURE_DEBOUNCE else None

        if target_filter is not None:
            if target_filter == self.active_filter:
                self.last_active_seen = now
                self.candidate_filter = None
            else:
                if self.candidate_filter != target_filter:
                    self.candidate_filter = target_filter
                    self.candidate_since = now
                elif (now - self.candidate_since) >= GESTURE_DEBOUNCE[target_filter]:
                    self.active_filter = target_filter
                    self.last_active_seen = now
                    self.candidate_filter = None
        else:
            self.candidate_filter = None
            if self.active_filter is not None:
                if (now - self.last_active_seen) >= GESTURE_RELEASE_HYSTERESIS:
                    self.active_filter = None

        changed = prev_filter != self.active_filter
        return self.active_filter, changed


# =============================================================================
# 5. TIGA FUNGSI EFEK FILTER VISUAL
# =============================================================================

def _generate_lightning_bolt(w: int, h: int) -> LightningBolt:
    """Membuat petir polyline bercabang dari atas layar."""
    segments: List[Tuple[Tuple[int, int], Tuple[int, int], int]] = []
    x = random.randint(int(w * 0.12), int(w * 0.88))
    y = 0
    max_y = int(h * random.uniform(0.62, 0.92))
    steps = random.randint(10, 16)
    dy = max(18, max_y // steps)

    for step in range(steps):
        nx = int(np.clip(x + random.randint(-55, 55), 10, w - 10))
        ny = min(h - 10, y + dy + random.randint(-8, 12))
        thickness = max(2, 5 - step // 4)
        segments.append(((x, y), (nx, ny), thickness))

        # Cabang samping acak
        if random.random() < 0.38 and step < steps - 2:
            bx, by = nx, ny
            branch_dir = random.choice((-1, 1))
            for _ in range(random.randint(2, 4)):
                bnx = int(np.clip(bx + branch_dir * random.randint(18, 46), 10, w - 10))
                bny = min(h - 10, by + random.randint(18, 40))
                segments.append(((bx, by), (bnx, bny), 1))
                bx, by = bnx, bny

        x, y = nx, ny
        if y >= max_y:
            break

    max_life = random.uniform(0.14, 0.24)
    return LightningBolt(segments=segments, life=max_life, max_life=max_life)


def apply_rain_effect(
    frame: np.ndarray,
    dt: float,
    now: float,
    state: EffectState,
) -> None:
    """FILTER 1: EXTREME THUNDERSTORM — tint biru dingin, hujan miring, petir, percikan."""
    h, w = frame.shape[:2]
    state.ensure_cached_buffers(h, w)

    # 1. Grade warna biru dingin
    cv2.addWeighted(frame, 0.74, state._blue_tint_layer, 0.26, -8, dst=frame)

    # 2. Spawn tetesan hujan sampai MAX_RAIN_DROPS
    while len(rain_drops) < MAX_RAIN_DROPS:
        depth = random.uniform(0.45, 1.0)
        vy = 720.0 * depth + random.uniform(120.0, 260.0)
        vx = -vy * random.uniform(0.16, 0.24)
        rain_drops.append(
            RainDrop(
                x=random.uniform(-w * 0.1, w * 1.15),
                y=random.uniform(-h * 0.5, h),
                vx=vx,
                vy=vy,
                length=14.0 + 22.0 * depth,
                thickness=2 if depth > 0.82 else 1,
                brightness=int(155 + 100 * depth),
            )
        )

    # 3. Update & gambar garis hujan miring + spawn percikan di tepi bawah
    bottom_y = h - 46
    for drop in rain_drops:
        drop.x += drop.vx * dt
        drop.y += drop.vy * dt
        if drop.y >= bottom_y:
            if len(splashes) < MAX_SPLASHES and random.random() < 0.35:
                for _ in range(2):
                    splashes.append(
                        SplashParticle(
                            x=drop.x,
                            y=float(bottom_y),
                            vx=random.uniform(-85.0, 85.0),
                            vy=random.uniform(-160.0, -55.0),
                            life=0.28,
                            max_life=0.28,
                            radius=random.choice((1, 2)),
                        )
                    )
            drop.x = random.uniform(0.0, w * 1.18)
            drop.y = random.uniform(-60.0, -10.0)

        x1, y1 = int(drop.x), int(drop.y)
        x2 = int(drop.x - drop.vx * (drop.length / max(drop.vy, 1.0)))
        y2 = int(drop.y - drop.length)
        b = drop.brightness
        cv2.line(frame, (x1, y1), (x2, y2), (min(255, b + 30), b, int(b * 0.72)), drop.thickness, cv2.LINE_AA)

    # 4. Update & gambar percikan (splashes)
    alive_splashes: List[SplashParticle] = []
    for sp in splashes:
        sp.life -= dt
        if sp.life <= 0.0:
            continue
        sp.vy += 480.0 * dt
        sp.x += sp.vx * dt
        sp.y += sp.vy * dt
        ratio = sp.life / sp.max_life
        c = int(240 * ratio)
        cv2.circle(frame, (int(sp.x), int(sp.y)), sp.radius, (min(255, c + 15), c, int(c * 0.8)), -1)
        alive_splashes.append(sp)
    splashes[:] = alive_splashes

    # 5. Kilatan petir berkala
    if now >= state.next_lightning_time:
        lightning_bolts.append(_generate_lightning_bolt(w, h))
        if random.random() < 0.35:
            lightning_bolts.append(_generate_lightning_bolt(w, h))
        state.flash_alpha = random.uniform(0.32, 0.52)
        state.next_lightning_time = now + random.uniform(0.65, 1.75)

    # Gambar petir aktif
    alive_bolts: List[LightningBolt] = []
    for bolt in lightning_bolts:
        bolt.life -= dt
        if bolt.life <= 0.0:
            continue
        alpha = bolt.life / bolt.max_life
        glow_col = (int(255 * alpha), int(210 * alpha), int(110 * alpha))
        core_col = (255, int(245 * alpha + 10), int(235 * alpha + 20))
        for p1, p2, thick in bolt.segments:
            cv2.line(frame, p1, p2, glow_col, thick + 5, cv2.LINE_AA)
        for p1, p2, thick in bolt.segments:
            cv2.line(frame, p1, p2, core_col, max(1, thick), cv2.LINE_AA)
        alive_bolts.append(bolt)
    lightning_bolts[:] = alive_bolts

    # Flash layar singkat saat petir menyambar
    if state.flash_alpha > 0.01:
        flash_val = int(255 * state.flash_alpha)
        cv2.add(frame, (flash_val, int(flash_val * 0.96), int(flash_val * 0.88), 0), dst=frame)
        state.flash_alpha = max(0.0, state.flash_alpha - dt * 2.6)


def _draw_heart_polygon(
    frame: np.ndarray,
    unit_pts: np.ndarray,
    cx: float,
    cy: float,
    size: float,
    color: Tuple[int, int, int],
    alpha: float,
) -> None:
    """Menggambar satu poligon hati neon dengan highlight ringan."""
    if size < 2.5 or alpha <= 0.05:
        return
    pts = (unit_pts * size + np.array([cx, cy], dtype=np.float32)).astype(np.int32)
    fill_col = (
        int(color[0] * alpha),
        int(color[1] * alpha),
        int(color[2] * alpha),
    )
    edge_col = (
        min(255, int(color[0] * alpha + 55 * alpha)),
        min(255, int(color[1] * alpha + 55 * alpha)),
        min(255, int(color[2] * alpha + 55 * alpha)),
    )
    cv2.fillPoly(frame, [pts], fill_col, cv2.LINE_AA)
    cv2.polylines(frame, [pts], True, edge_col, 2, cv2.LINE_AA)

    # Kilau putih kecil di lobus kiri atas hati
    if size >= 11.0:
        hx = int(cx - size * 0.32)
        hy = int(cy - size * 0.25)
        cv2.circle(frame, (hx, hy), max(1, int(size * 0.11)), (255, 240, 255), -1, cv2.LINE_AA)


def apply_love_effect(
    frame: np.ndarray,
    love_center: Optional[Tuple[float, float]],
    dt: float,
    now: float,
    state: EffectState,
) -> None:
    """FILTER 2: FLYING LOVE STREAM — tint pink + vignette, hati menyembur, sparkle, ring."""
    h, w = frame.shape[:2]
    state.ensure_cached_buffers(h, w)

    # 1. Grade warna pink/magenta + vignette pink di tepi (SIMD OpenCV, nol alokasi float)
    cv2.addWeighted(frame, 0.86, state._pink_tint_layer, 0.14, 0, dst=frame)
    cv2.multiply(frame, state._pink_vig_mul_u8, scale=1.0 / 255.0, dst=frame)
    cv2.add(frame, state._pink_vig_add_u8, dst=frame)

    # Tentukan titik sumber hati (love_center) dengan smoothing
    if love_center is not None:
        tx, ty = love_center[0] * w, love_center[1] * h
        if state.smoothed_love_center is None:
            state.smoothed_love_center = (tx, ty)
        else:
            sx, sy = state.smoothed_love_center
            state.smoothed_love_center = (sx * 0.72 + tx * 0.28, sy * 0.72 + ty * 0.28)
    elif state.smoothed_love_center is None:
        state.smoothed_love_center = (w * 0.5, h * 0.55)

    ox, oy = state.smoothed_love_center

    # Cahaya lembut di pusat hati
    cv2.circle(frame, (int(ox), int(oy)), 24, (220, 110, 255), 2, cv2.LINE_AA)

    # 2. Spawn aliran partikel hati & sparkle dari love_center
    if now - state.last_heart_spawn >= 0.028:
        state.last_heart_spawn = now
        for _ in range(2):
            if len(flying_hearts) < MAX_FLYING_HEARTS:
                max_life = random.uniform(1.5, 2.7)
                flying_hearts.append(
                    FlyingHeart(
                        x=ox + random.uniform(-28.0, 28.0),
                        y=oy + random.uniform(-16.0, 16.0),
                        vx=random.uniform(-175.0, 175.0),
                        vy=random.uniform(-310.0, -135.0),
                        size=random.uniform(7.0, 12.0),
                        max_size=random.uniform(16.0, 34.0),
                        phase=random.uniform(0.0, 2.0 * math.pi),
                        sway_amp=random.uniform(28.0, 75.0),
                        sway_freq=random.uniform(2.6, 5.2),
                        life=max_life,
                        max_life=max_life,
                        color=random.choice(LOVE_COLORS),
                    )
                )
        if len(sparkle_particles) < MAX_SPARKLES:
            sp_life = random.uniform(0.65, 1.35)
            sparkle_particles.append(
                SparkleParticle(
                    x=ox + random.uniform(-90.0, 90.0),
                    y=oy + random.uniform(-50.0, 50.0),
                    vx=random.uniform(-140.0, 140.0),
                    vy=random.uniform(-240.0, -50.0),
                    size=random.uniform(4.5, 10.5),
                    life=sp_life,
                    max_life=sp_life,
                    color=random.choice(((255, 255, 255), (255, 190, 255), (210, 140, 255))),
                )
            )

    # 3. Spawn ring mengembang dari pusat
    if now - state.last_ring_spawn >= 0.32 and len(love_rings) < MAX_LOVE_RINGS:
        state.last_ring_spawn = now
        love_rings.append(
            LoveRing(
                x=ox,
                y=oy,
                radius=12.0,
                max_radius=random.uniform(140.0, 230.0),
                speed=random.uniform(140.0, 210.0),
                life=1.1,
                max_life=1.1,
                color=random.choice(LOVE_COLORS),
            )
        )

    # 4. Update & gambar love_rings
    alive_rings: List[LoveRing] = []
    for ring in love_rings:
        ring.life -= dt
        ring.radius += ring.speed * dt
        if ring.life <= 0.0 or ring.radius >= ring.max_radius:
            continue
        alpha = max(0.0, min(1.0, ring.life / ring.max_life))
        col = (int(ring.color[0] * alpha), int(ring.color[1] * alpha), int(ring.color[2] * alpha))
        cv2.circle(frame, (int(ring.x), int(ring.y)), int(ring.radius), col, 2, cv2.LINE_AA)
        alive_rings.append(ring)
    love_rings[:] = alive_rings

    # 5. Update & gambar flying_hearts (goyangan sinus, membesar lalu memudar)
    alive_hearts: List[FlyingHeart] = []
    for heart in flying_hearts:
        heart.life -= dt
        if heart.life <= 0.0:
            continue
        age = heart.max_life - heart.life
        progress = age / heart.max_life
        heart.y += heart.vy * dt
        heart.x += (heart.vx + math.sin(age * heart.sway_freq + heart.phase) * heart.sway_amp) * dt
        heart.vx *= 0.99

        if progress < 0.25:
            cur_size = heart.size + (heart.max_size - heart.size) * (progress / 0.25)
            alpha = min(1.0, 0.4 + progress * 2.4)
        elif progress > 0.72:
            cur_size = heart.max_size * (1.0 - 0.15 * ((progress - 0.72) / 0.28))
            alpha = max(0.0, (1.0 - progress) / 0.28)
        else:
            cur_size = heart.max_size
            alpha = 1.0

        _draw_heart_polygon(frame, state._heart_unit_pts, heart.x, heart.y, cur_size, heart.color, alpha)
        alive_hearts.append(heart)
    flying_hearts[:] = alive_hearts

    # 6. Update & gambar sparkle berbentuk plus
    alive_sparkles: List[SparkleParticle] = []
    for sp in sparkle_particles:
        sp.life -= dt
        if sp.life <= 0.0:
            continue
        sp.x += sp.vx * dt
        sp.y += sp.vy * dt
        alpha = sp.life / sp.max_life
        twinkle = 0.65 + 0.35 * math.sin(now * 24.0 + sp.x)
        r = max(2, int(sp.size * alpha * twinkle))
        cx_i, cy_i = int(sp.x), int(sp.y)
        col = (int(sp.color[0] * alpha), int(sp.color[1] * alpha), int(sp.color[2] * alpha))
        cv2.line(frame, (cx_i - r, cy_i), (cx_i + r, cy_i), col, 2, cv2.LINE_AA)
        cv2.line(frame, (cx_i, cy_i - r), (cx_i, cy_i + r), col, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx_i, cy_i), 2, (255, 255, 255), -1)
        alive_sparkles.append(sp)
    sparkle_particles[:] = alive_sparkles


def _draw_disco_ball(frame: np.ndarray, cx: int, cy: int, radius: int, now: float) -> None:
    """Menggambar bola disco berisi grid kotak warna-warni berputar di tengah atas."""
    # Tali penggantung
    cv2.line(frame, (cx, 0), (cx, cy - radius), (210, 210, 220), 2, cv2.LINE_AA)

    # Glow belakang bola
    beat_col = DISCO_COLORS[int(now * 10.0) % len(DISCO_COLORS)]
    cv2.circle(frame, (cx, cy), radius + 12, (beat_col[0] // 2, beat_col[1] // 2, beat_col[2] // 2), 4, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), radius, (35, 35, 45), -1, cv2.LINE_AA)

    # Grid kotak warna-warni di dalam lingkaran
    tile = max(8, radius // 4)
    rot_offset = int(now * 36.0) % tile
    for gy in range(cy - radius, cy + radius, tile):
        for gx in range(cx - radius - tile, cx + radius + tile, tile):
            tx = gx + rot_offset
            mx = tx + tile // 2
            my = gy + tile // 2
            dx = mx - cx
            dy = my - cy
            if dx * dx + dy * dy <= (radius - 2) * (radius - 2):
                cell_idx = ((gx // tile) * 3 + (gy // tile) * 5 + int(now * 8.0)) % len(DISCO_COLORS)
                c = DISCO_COLORS[cell_idx]
                # Efek kilau cermin
                if (gx + gy + int(now * 14.0)) % 7 == 0:
                    c = (255, 255, 255)
                cv2.rectangle(frame, (tx + 1, gy + 1), (tx + tile - 2, gy + tile - 2), c, -1)

    cv2.circle(frame, (cx, cy), radius, (240, 240, 255), 2, cv2.LINE_AA)


def apply_disco_effect(
    frame: np.ndarray,
    current_landmarks: List[List[Tuple[float, float, float]]],
    dt: float,
    now: float,
    state: EffectState,
) -> None:
    """FILTER 3: CYBERPUNK LASER CLUB — bola disco, laser ujung jari, orb, bar EQ, border berkedip."""
    h, w = frame.shape[:2]
    state.ensure_cached_buffers(h, w)
    beat_idx = int(now * 12.0) % len(DISCO_COLORS)
    beat_color = DISCO_COLORS[beat_idx]
    alt_color = DISCO_COLORS[(beat_idx + 3) % len(DISCO_COLORS)]

    # 1. Tint klub berkedip ringan (nol alokasi)
    pulse = 0.08 + 0.06 * abs(math.sin(now * 14.0))
    cv2.addWeighted(frame, 1.0 - pulse, state._disco_tint_layers[beat_idx], pulse, 0, dst=frame)

    # 2. Bola disco di tengah atas
    ball_cx = w // 2
    ball_cy = max(62, int(h * 0.13))
    ball_r = max(36, int(min(w, h) * 0.07))

    # Sinar latar dari bola disco ke dinding frame
    for i in range(8):
        angle = (now * 1.4) + i * (math.pi / 4.0)
        ex = int(ball_cx + math.cos(angle) * w)
        ey = int(ball_cy + math.sin(angle) * h)
        ray_col = DISCO_COLORS[(beat_idx + i) % len(DISCO_COLORS)]
        dim_col = (ray_col[0] // 2, ray_col[1] // 2, ray_col[2] // 2)
        cv2.line(frame, (ball_cx, ball_cy), (ex, ey), dim_col, 2, cv2.LINE_AA)

    # 3. Laser warna-warni dari setiap ujung jari + orb cahaya + finger_trails
    trail_slot = 0
    for h_idx, hand_lms in enumerate(current_landmarks):
        for f_idx, tip_id in enumerate(FINGERTIP_IDS):
            fx = int(hand_lms[tip_id][0] * w)
            fy = int(hand_lms[tip_id][1] * h)
            laser_col = DISCO_COLORS[(beat_idx + h_idx * 3 + f_idx) % len(DISCO_COLORS)]
            glow_col = (laser_col[0] // 2, laser_col[1] // 2, laser_col[2] // 2)

            # Simpan & gambar jejak ujung jari
            if trail_slot < 10:
                tr = finger_trails[trail_slot]
                tr.append((fx, fy))
                pts_tr = list(tr)
                for k in range(1, len(pts_tr)):
                    thick = max(1, int(4 * (k / len(pts_tr))))
                    cv2.line(frame, pts_tr[k - 1], pts_tr[k], laser_col, thick, cv2.LINE_AA)
                trail_slot += 1

            # Sinar laser ke bola disco (untuk ujung ibu jari & telunjuk) dan menyapu ke pinggir layar
            if tip_id in (4, 8):
                cv2.line(frame, (fx, fy), (ball_cx, ball_cy), glow_col, 7, cv2.LINE_AA)
                cv2.line(frame, (fx, fy), (ball_cx, ball_cy), laser_col, 3, cv2.LINE_AA)
                cv2.line(frame, (fx, fy), (ball_cx, ball_cy), (255, 255, 255), 1, cv2.LINE_AA)

            sweep_angle = -math.pi * 0.5 + math.sin(now * 5.2 + h_idx * 2.1 + f_idx * 0.9) * 1.15
            tx = int(fx + math.cos(sweep_angle) * w * 0.9)
            ty = int(fy + math.sin(sweep_angle) * h * 0.9)
            cv2.line(frame, (fx, fy), (tx, ty), glow_col, 6, cv2.LINE_AA)
            cv2.line(frame, (fx, fy), (tx, ty), laser_col, 2, cv2.LINE_AA)
            cv2.line(frame, (fx, fy), (tx, ty), (255, 255, 255), 1, cv2.LINE_AA)

            # Orb bercahaya di ujung jari
            orb_r = 10 + int(3 * math.sin(now * 18.0 + f_idx))
            cv2.circle(frame, (fx, fy), orb_r + 5, glow_col, -1, cv2.LINE_AA)
            cv2.circle(frame, (fx, fy), orb_r, laser_col, -1, cv2.LINE_AA)
            cv2.circle(frame, (fx, fy), max(3, orb_r // 2), (255, 255, 255), -1, cv2.LINE_AA)

    _draw_disco_ball(frame, ball_cx, ball_cy, ball_r, now)

    # 4. Bar Equalizer ±24 bar warna-warni beranimasi di bagian bawah (di atas HUD)
    num_bars = len(state.eq_levels)
    hud_h = 44
    eq_base_y = h - hud_h - 6
    eq_max_h = int(h * 0.19)
    margin_x = 24
    usable_w = max(100, w - margin_x * 2)
    step_w = usable_w / num_bars
    bar_w = max(6, int(step_w * 0.68))

    for i in range(num_bars):
        wave = (
            0.42
            + 0.30 * math.sin(now * 10.5 + i * 0.55)
            + 0.22 * math.cos(now * 17.0 - i * 0.85)
            + 0.14 * random.random()
        )
        target_lvl = float(np.clip(wave, 0.10, 1.0))
        state.eq_levels[i] = state.eq_levels[i] * 0.58 + target_lvl * 0.42
        if state.eq_levels[i] > state.eq_peaks[i]:
            state.eq_peaks[i] = state.eq_levels[i]
        else:
            state.eq_peaks[i] = max(state.eq_levels[i], state.eq_peaks[i] - dt * 0.85)

        bx = int(margin_x + i * step_w)
        bar_h = int(state.eq_levels[i] * eq_max_h)
        bar_col = DISCO_COLORS[(beat_idx + i) % len(DISCO_COLORS)]

        # Segmen bar neon agar terasa cyberpunk
        seg_h = 8
        seg_gap = 3
        drawn = 0
        while drawn < bar_h:
            y_bot = eq_base_y - drawn
            y_top = max(eq_base_y - bar_h, y_bot - seg_h)
            cv2.rectangle(frame, (bx, y_top), (bx + bar_w, y_bot), bar_col, -1)
            drawn += seg_h + seg_gap

        # Peak cap putih neon
        peak_y = eq_base_y - int(state.eq_peaks[i] * eq_max_h)
        cv2.rectangle(frame, (bx, peak_y - 3), (bx + bar_w, peak_y), (255, 255, 255), -1)

    # 5. Border frame neon berkedip mengikuti DISCO_COLORS
    border_thick = 8 if int(now * 12.0) % 2 == 0 else 5
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), beat_color, border_thick)
    cv2.rectangle(frame, (10, 10), (w - 11, h - 11), alt_color, 2)


# =============================================================================
# 6. THREAD KAMERA & HAND TRACKER ASYNCHRONOUS
# =============================================================================

class AsyncHandTracker:
    """
    Membaca webcam & menjalankan inferensi MediaPipe HandLandmarker di thread terpisah.
    Loop render utama mengambil frame terbaru + landmark terakhir tanpa pernah menunggu inferensi.
    """

    def __init__(self, camera_index: int = 0, mirror: bool = True) -> None:
        self.camera_index = camera_index
        self.mirror = mirror
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._cap_lock = threading.Lock()

        self._cap: Optional[cv2.VideoCapture] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self._latest_landmarks: List[List[Tuple[float, float, float]]] = []
        self._track_fps: float = 0.0
        self._last_error: Optional[str] = None

        self._detector: Optional[mp_vision.HandLandmarker] = None
        self._cap_thread: Optional[threading.Thread] = None
        self._track_thread: Optional[threading.Thread] = None

    def _open_capture(self, index: int) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # frame kamera lebih cepat
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Verifikasi kamera benar-benar menghasilkan frame
        ok, _ = cap.read()
        if not ok:
            cap.release()
            return None
        return cap

    def start(self) -> None:
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(
                f"File model MediaPipe tidak ditemukan di:\n  {MODEL_PATH}\n"
                "Pastikan 'models/hand_landmarker.task' tersedia sebelum menjalankan aplikasi."
            )

        cap = self._open_capture(self.camera_index)
        if cap is None:
            raise RuntimeError(
                f"Gagal membuka kamera indeks {self.camera_index}.\n"
                "Pastikan webcam terhubung, izin kamera Windows aktif, dan tidak dipakai aplikasi lain."
            )
        self._cap = cap

        with open(MODEL_PATH, "rb") as f:
            model_bytes = f.read()

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.40,
            min_hand_presence_confidence=0.40,
            min_tracking_confidence=0.40,
        )
        self._detector = mp_vision.HandLandmarker.create_from_options(options)

        self._stop_event.clear()
        self._cap_thread = threading.Thread(target=self._capture_loop, name="CameraCapture", daemon=True)
        self._track_thread = threading.Thread(target=self._track_loop, name="HandTracker", daemon=True)
        self._cap_thread.start()
        self._track_thread.start()

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._cap_lock:
                cap = self._cap
                if cap is None:
                    time.sleep(0.02)
                    continue
                ok, frame = cap.read()

            if not ok or frame is None:
                time.sleep(0.01)
                continue

            if self.mirror:
                frame = cv2.flip(frame, 1)

            with self._lock:
                self._latest_frame = frame
                self._frame_seq += 1

    def _track_loop(self) -> None:
        last_seq = -1
        last_ts_ms = 0
        t_prev = time.perf_counter()

        while not self._stop_event.is_set():
            with self._lock:
                seq = self._frame_seq
                frame = self._latest_frame

            if frame is None or seq == last_seq:
                time.sleep(0.002)
                continue
            last_seq = seq

            # Inferensi di resolusi 640x480 untuk latensi rendah & FPS tinggi
            small_bgr = cv2.resize(frame, (INFER_WIDTH, INFER_HEIGHT), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            now_ms = int(time.perf_counter() * 1000)
            if now_ms <= last_ts_ms:
                now_ms = last_ts_ms + 1
            last_ts_ms = now_ms

            try:
                result = self._detector.detect_for_video(mp_img, now_ms)
                parsed: List[List[Tuple[float, float, float]]] = []
                if result and result.hand_landmarks:
                    for hand in result.hand_landmarks:
                        parsed.append([(lm.x, lm.y, lm.z) for lm in hand])
            except Exception as exc:
                self._last_error = str(exc)
                parsed = []

            t_now = time.perf_counter()
            inst_fps = 1.0 / max(t_now - t_prev, 1e-5)
            t_prev = t_now

            with self._lock:
                self._latest_landmarks = parsed
                self._track_fps = self._track_fps * 0.85 + inst_fps * 0.15

    def get_latest(self) -> Tuple[Optional[np.ndarray], List[List[Tuple[float, float, float]]], float]:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            landmarks = list(self._latest_landmarks)
            track_fps = self._track_fps
        return frame, landmarks, track_fps

    def switch_camera(self, max_probe: int = 5) -> Tuple[bool, int]:
        """Berpindah ke indeks kamera berikutnya yang tersedia."""
        current = self.camera_index
        for offset in range(1, max_probe + 1):
            candidate = (current + offset) % max_probe
            if candidate == current:
                continue
            new_cap = self._open_capture(candidate)
            if new_cap is not None:
                with self._cap_lock:
                    old_cap = self._cap
                    self._cap = new_cap
                    self.camera_index = candidate
                if old_cap is not None:
                    old_cap.release()
                return True, candidate
        return False, current

    def stop(self) -> None:
        self._stop_event.set()
        if self._cap_thread is not None:
            self._cap_thread.join(timeout=1.5)
        if self._track_thread is not None:
            self._track_thread.join(timeout=1.5)
        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
        if self._detector is not None:
            self._detector.close()
            self._detector = None


# =============================================================================
# 7. HUD, DEBUG OVERLAY & LOOP UTAMA
# =============================================================================

def draw_filter_label(frame: np.ndarray, active_filter: Optional[str], accent_color: Tuple[int, int, int]) -> None:
    """Menggambar label filter aktif di kiri atas layar."""
    if active_filter not in FILTER_LABELS:
        return
    text = FILTER_LABELS[active_filter]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.78
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    x1, y1 = 16, 16
    x2, y2 = x1 + tw + 28, y1 + th + baseline + 18

    roi = frame[y1:y2, x1:x2]
    dark = np.full_like(roi, (18, 18, 24))
    cv2.addWeighted(roi, 0.35, dark, 0.65, 0, dst=roi)

    cv2.rectangle(frame, (x1, y1), (x2, y2), accent_color, 2, cv2.LINE_AA)
    cv2.putText(frame, text, (x1 + 14, y1 + th + 9), font, scale, accent_color, thickness, cv2.LINE_AA)


def draw_hud_panel(
    frame: np.ndarray,
    fps_display: int,
    mirror: bool,
    debug_mode: bool,
    toast_msg: str,
) -> None:
    """Menggambar panel info semi-transparan di bawah frame (FR-09)."""
    h, w = frame.shape[:2]
    panel_h = 40
    y1 = h - panel_h

    roi = frame[y1:h, 0:w]
    dark = np.full_like(roi, (14, 14, 18))
    cv2.addWeighted(roi, 0.32, dark, 0.68, 0, dst=roi)
    cv2.line(frame, (0, y1), (w, y1), (70, 80, 90), 1)

    mirror_txt = "ON" if mirror else "OFF"
    hud_text = (
        f"FPS: {fps_display} (Async) | [1-3] Filter [0] Auto | [M] Mirror: {mirror_txt} "
        "| [F] Fullscreen | [C] Kamera | [Q] Keluar"
    )
    if debug_mode:
        hud_text += " | [D] Debug: ON"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52 if w >= 960 else 0.40
    cv2.putText(frame, hud_text, (16, h - 13), font, scale, (235, 245, 245), 1, cv2.LINE_AA)

    if toast_msg:
        (tw, th), _ = cv2.getTextSize(toast_msg, font, 0.56, 2)
        tx = max(16, w - tw - 24)
        ty = y1 - 14
        cv2.rectangle(frame, (tx - 10, ty - th - 8), (tx + tw + 10, ty + 8), (20, 20, 26), -1)
        cv2.rectangle(frame, (tx - 10, ty - th - 8), (tx + tw + 10, ty + 8), (0, 255, 170), 1)
        cv2.putText(frame, toast_msg, (tx, ty), font, 0.56, (0, 255, 170), 2, cv2.LINE_AA)


def draw_debug_overlay(
    frame: np.ndarray,
    raw_gesture: str,
    active_filter: Optional[str],
    track_fps: float,
    debug_info: Dict[str, object],
) -> None:
    """Mode debug gestur (FR-14) untuk membantu kalibrasi ambang landmark."""
    h, w = frame.shape[:2]
    lines = [
        f"DEBUG MODE [D] | Track FPS: {int(track_fps)} | Hands: {debug_info['hands_count']}",
        f"Raw Gesture: {raw_gesture}  -->  Active Filter: {active_filter or 'NONE'}",
    ]
    if debug_info["index_pair_dist"] is not None:
        lines.append(
            f"LOVE dist -> idx: {debug_info['index_pair_dist']:.3f} (<{LOVE_INDEX_DIST_MAX}) "
            f"| thm: {debug_info['thumb_pair_dist']:.3f} (<{LOVE_THUMB_DIST_MAX})"
        )
    for idx, info in enumerate(debug_info["per_hand"]):
        ext = info["extended"]
        bits = (
            f"T:{int(ext['thumb'])} I:{int(ext['index'])} M:{int(ext['middle'])} "
            f"R:{int(ext['ring'])} P:{int(ext['pinky'])}"
        )
        lines.append(
            f"Hand {idx + 1}: [{bits}] wristY={info['wrist_y']:.2f} "
            f"mcpY={info['mcp_y']:.2f} pinch={info['pinch_dist']:.3f}"
        )

    box_w = min(560, w - 32)
    box_h = 22 * len(lines) + 18
    x1, y1 = 16, 72
    x2, y2 = x1 + box_w, min(h - 52, y1 + box_h)

    roi = frame[y1:y2, x1:x2]
    dark = np.full_like(roi, (12, 16, 22))
    cv2.addWeighted(roi, 0.30, dark, 0.70, 0, dst=roi)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 1)

    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x1 + 10, y1 + 22 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (180, 255, 220),
            1,
            cv2.LINE_AA,
        )


class DJMusic:
    """
    Musik DJ (EDM 128 BPM) untuk filter CYBERPUNK LASER CLUB.
    - Jika ada file 'music/dj.wav', file itu yang dimainkan (loop).
    - Jika tidak ada, loop EDM (kick, clap, hi-hat, bass, arp) dibuat otomatis oleh NumPy.
    Pemutaran memakai winsound (asinkron), jadi tidak mengganggu FPS.
    """

    SAMPLE_RATE = 22050
    BPM = 128

    def __init__(self) -> None:
        self.enabled: bool = os.name == "nt"
        self.playing: bool = False
        self._path: Optional[str] = None
        self._opened: bool = False
        self._ready = threading.Event()
        if self.enabled:
            threading.Thread(target=self._prepare, name="DJMusicBuilder", daemon=True).start()

    @staticmethod
    def _mci(command: str) -> int:
        """Kirim perintah ke Windows MCI (mendukung mp3, wav, m4a)."""
        return ctypes.windll.winmm.mciSendStringW(command, None, 0, None)

    def _prepare(self) -> None:
        music_dir = os.path.join(BASE_DIR, "music")
        try:
            for name in ("dj.mp3", "dj.wav", "dj.m4a", "dj.wma"):
                candidate = os.path.join(music_dir, name)
                if os.path.isfile(candidate):
                    self._path = candidate
                    break
            if self._path is None:
                wav_bytes = self._build_edm_loop()
                self._path = os.path.join(tempfile.gettempdir(), "hand_filter_dj_loop.wav")
                with open(self._path, "wb") as f:
                    f.write(wav_bytes)
        except Exception as exc:  # musik bersifat opsional
            print(f"[WARN] Musik DJ tidak dapat disiapkan: {exc}")
            self.enabled = False
        finally:
            self._ready.set()

    @classmethod
    def _build_edm_loop(cls) -> bytes:
        sr = cls.SAMPLE_RATE
        beat = 60.0 / cls.BPM
        beats = 16  # 4 bar
        n = int(sr * beat * beats)
        mix = np.zeros(n, dtype=np.float32)
        rng = np.random.default_rng(7)

        def add(start_s: float, snd: np.ndarray, gain: float) -> None:
            i = int(start_s * sr) % n
            end = i + len(snd)
            if end <= n:
                mix[i:end] += snd * gain
            else:  # sambung ke awal agar loop mulus
                cut = n - i
                mix[i:] += snd[:cut] * gain
                mix[: end - n] += snd[cut:] * gain

        def env(length: float, decay: float) -> Tuple[np.ndarray, np.ndarray]:
            t = np.arange(int(sr * length), dtype=np.float32) / sr
            return t, np.exp(-t * decay).astype(np.float32)

        # Kick: sine turun frekuensi
        t, e = env(0.30, 11.0)
        kick = np.sin(2 * np.pi * (48.0 * t + 110.0 * (1 - np.exp(-t * 28.0)) / 28.0 * 1.0)) * e
        kick += 0.35 * np.sin(2 * np.pi * 52.0 * t) * e
        # Clap: noise pendek
        t, e = env(0.16, 24.0)
        clap = rng.standard_normal(len(t)).astype(np.float32) * e
        clap = np.diff(clap, prepend=0.0)  # highpass kasar
        # Hi-hat: noise sangat pendek
        t, e = env(0.06, 70.0)
        hat = np.diff(rng.standard_normal(len(t)).astype(np.float32), prepend=0.0) * e
        # Bass: Am - F - C - G (1 bar tiap akor), nada 8th off-beat
        roots = [55.0, 43.65, 65.41, 49.0]
        for bar in range(4):
            f0 = roots[bar]
            for step in range(8):
                if step % 2 == 1:
                    st = (bar * 4 + step * 0.5) * beat
                    t, e = env(beat * 0.45, 7.0)
                    saw = 2.0 * ((f0 * t) % 1.0) - 1.0
                    add(st, (0.6 * saw + 0.4 * np.sin(2 * np.pi * f0 * t)) * e, 0.30)
        # Arp synth 16th
        scale = [220.0, 261.63, 329.63, 392.0, 440.0, 523.25, 659.25]
        pattern = [0, 2, 4, 2, 5, 4, 2, 3, 0, 2, 4, 6, 5, 4, 2, 1]
        for i in range(beats * 4):
            st = i * beat / 4.0
            f = scale[pattern[i % 16]]
            t, e = env(beat * 0.22, 14.0)
            sq = np.sign(np.sin(2 * np.pi * f * t)).astype(np.float32)
            add(st, sq * e, 0.045)

        for b in range(beats):
            add(b * beat, kick, 0.95)  # four-on-the-floor
            add(b * beat + beat * 0.5, hat, 0.22)  # open hat off-beat
            if b % 2 == 1:
                add(b * beat, clap, 0.28)

        peak = float(np.max(np.abs(mix))) or 1.0
        pcm = (np.clip(mix / peak * 0.92, -1.0, 1.0) * 32767).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return buf.getvalue()

    def play(self) -> None:
        if not self.enabled or self.playing or not self._ready.is_set() or self._path is None:
            return
        try:
            if not self._opened:
                self._mci("close dj")
                if self._mci(f'open "{self._path}" alias dj') != 0:
                    raise RuntimeError("MCI gagal membuka file musik")
                self._opened = True
            self._mci("seek dj to start")
            self._mci("play dj repeat")
            self.playing = True
        except Exception as exc:
            print(f"[WARN] Musik DJ gagal diputar: {exc}")
            self.enabled = False

    def stop(self) -> None:
        if self.enabled and self.playing:
            self._mci("stop dj")
        self.playing = False

    def close(self) -> None:
        if self._opened:
            self._mci("stop dj")
            self._mci("close dj")
            self._opened = False
        self.playing = False


def save_screenshot(frame: np.ndarray) -> str:
    """Menyimpan tangkapan layar PNG ke folder output/ (FR-13)."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    filename = f"hand_filter_{ts}.png"
    full_path = os.path.join(OUTPUT_DIR, filename)
    cv2.imwrite(full_path, frame)
    return filename


def main() -> int:
    cam_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    tracker = AsyncHandTracker(camera_index=cam_index, mirror=True)

    try:
        tracker.start()
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, CAM_WIDTH, CAM_HEIGHT)

    stabilizer = GestureStabilizer()
    effect_state = EffectState()
    dj_music = DJMusic()
    music_muted = False

    # Filter langsung menyala saat kamera aktif; bisa diganti via [1]/[2]/[3], [0] untuk mode gestur murni
    locked_filter: Optional[str] = None  # None = murni mengikuti gestur tangan (sesuai BRD)
    prev_active_filter: Optional[str] = None

    fullscreen = False
    debug_mode = False
    fps_smooth = 0.0
    toast_msg = "Gerakkan tangan untuk memunculkan filter"
    toast_until = time.perf_counter() + 4.0

    # Tunggu frame pertama dari kamera (maks 4 detik)
    t_wait = time.perf_counter()
    while time.perf_counter() - t_wait < 4.0:
        f_test, _, _ = tracker.get_latest()
        if f_test is not None:
            break
        time.sleep(0.01)

    t_prev = time.perf_counter()
    print(
        "[OK] Aplikasi berjalan. Filter muncul sesuai gestur tangan. "
        "(Opsional tes manual: [1] Rain, [2] Love, [3] Disco, [0] kembali ke gestur, [Q] Keluar.)"
    )

    try:
        while True:
            now = time.perf_counter()
            dt = min(0.05, max(1e-4, now - t_prev))
            t_prev = now

            frame, current_landmarks, track_fps = tracker.get_latest()
            if frame is None:
                time.sleep(0.005)
                continue

            h, w = frame.shape[:2]

            # Klasifikasi gestur & stabilisasi (debounce + hysteresis)
            raw_gesture, love_center, debug_info = classify_raw_gesture(current_landmarks)
            gesture_filter, _ = stabilizer.update(raw_gesture, now)

            # Gestur tangan langsung mengambil alih; jika tidak ada gestur aktif, pakai locked_filter
            active_filter = gesture_filter if gesture_filter is not None else locked_filter
            filter_changed = active_filter != prev_active_filter
            prev_active_filter = active_filter

            # Jika LOVE menyala otomatis tapi belum membentuk hati 2 tangan, ikuti posisi tangan yang terlihat
            if active_filter == "LOVE" and love_center is None and current_landmarks:
                if len(current_landmarks) >= 2:
                    cx = (current_landmarks[0][9][0] + current_landmarks[1][9][0]) * 0.5
                    cy = (current_landmarks[0][9][1] + current_landmarks[1][9][1]) * 0.5
                else:
                    cx, cy = current_landmarks[0][9][0], current_landmarks[0][9][1]
                love_center = (cx, cy)

            # Musik DJ hanya menyala saat filter CYBERPUNK LASER CLUB aktif
            if active_filter == "DISCO" and not music_muted:
                dj_music.play()
            else:
                dj_music.stop()

            # Bersihkan partikel saat berganti filter atau saat tidak ada filter aktif (FR-08)
            if filter_changed or active_filter is None:
                clear_all_particles(effect_state)

            # Render Filter Sesuai Gestur / Pilihan Aktif
            if active_filter == "RAIN":
                apply_rain_effect(frame, dt, now, effect_state)
            elif active_filter == "LOVE":
                apply_love_effect(frame, love_center, dt, now, effect_state)
            elif active_filter == "DISCO":
                apply_disco_effect(frame, current_landmarks, dt, now, effect_state)

            # Gambar skeleton tangan neon di atas efek agar tetap tajam & terbaca
            skeleton_color = get_skeleton_color(active_filter, now)
            for hand_lms in current_landmarks:
                draw_hand_skeleton(frame, hand_lms, w, h, skeleton_color)

            # Label filter & Debug overlay
            draw_filter_label(frame, active_filter, skeleton_color)
            if debug_mode:
                draw_debug_overlay(frame, raw_gesture, active_filter, track_fps, debug_info)

            # Hitung & haluskan FPS (FR-12: 0.88 * prev + 0.12 * inst)
            inst_fps = 1.0 / dt
            fps_smooth = inst_fps if fps_smooth == 0.0 else (fps_smooth * 0.88 + inst_fps * 0.12)
            fps_display = int(fps_smooth)

            active_toast = toast_msg if now < toast_until else ""
            draw_hud_panel(frame, fps_display, tracker.mirror, debug_mode, active_toast)

            cv2.imshow(WINDOW_NAME, frame)

            # Penanganan tombol keyboard (FR-10, FR-13, FR-14 + tombol pilih filter langsung)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord("1"):
                locked_filter = "RAIN"
                toast_msg = "Filter: EXTREME THUNDERSTORM"
                toast_until = now + 2.0
            elif key == ord("2"):
                locked_filter = "LOVE"
                toast_msg = "Filter: FLYING LOVE STREAM"
                toast_until = now + 2.0
            elif key == ord("3"):
                locked_filter = "DISCO"
                toast_msg = "Filter: CYBERPUNK LASER CLUB"
                toast_until = now + 2.0
            elif key == ord("0"):
                locked_filter = None
                toast_msg = "Mode: Gestur Otomatis (filter mengikuti pose)"
                toast_until = now + 2.0
            elif key in (ord("n"), ord("N")):
                music_muted = not music_muted
                toast_msg = f"Musik DJ: {'MUTE' if music_muted else 'ON'}"
                toast_until = now + 1.5
            elif key in (ord("m"), ord("M")):
                tracker.mirror = not tracker.mirror
                toast_msg = f"Mirror: {'ON' if tracker.mirror else 'OFF'}"
                toast_until = now + 1.5
            elif key in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, prop)
            elif key in (ord("c"), ord("C")):
                switched, new_idx = tracker.switch_camera()
                toast_msg = (
                    f"Kamera berpindah ke indeks {new_idx}"
                    if switched
                    else f"Hanya kamera {new_idx} yang tersedia"
                )
                toast_until = now + 2.0
            elif key in (ord("d"), ord("D")):
                debug_mode = not debug_mode
                toast_msg = f"Debug Gestur: {'ON' if debug_mode else 'OFF'}"
                toast_until = now + 1.5
            elif key in (ord("s"), ord("S")):
                saved = save_screenshot(frame)
                toast_msg = f"Tersimpan: output/{saved}"
                toast_until = now + 2.5

            # Keluar bersih jika pengguna menutup jendela lewat tombol [X]
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        dj_music.close()
        tracker.stop()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
