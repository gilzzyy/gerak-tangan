"""
Musik latar per-filter untuk Hand Tracking Filter.

- RAIN  : badai gelap (pad minor, timpani, gemuruh petir, desis hujan) 76 BPM
- LOVE  : romantis (music box, pad hangat, detak jantung lembut) 92 BPM
- DISCO : EDM klub (kick, clap, bass, arp synth) 128 BPM

Jika ada file milik sendiri di folder 'music/' (rain / love / disco atau dj, ekstensi mp3|wav|m4a|wma),
file itu dipakai menggantikan musik buatan kode. Pemutaran via Windows MCI (asinkron, loop),
sehingga tidak mengganggu FPS.
"""

from __future__ import annotations

import ctypes
import io
import os
import tempfile
import threading
import wave
from typing import Dict, Optional, Tuple

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class DJMusic:
    SAMPLE_RATE = 22050
    BPM = 128
    MODES = ("RAIN", "LOVE", "DISCO")
    FILE_NAMES: Dict[str, Tuple[str, ...]] = {
        "RAIN": ("rain",),
        "LOVE": ("love",),
        "DISCO": ("disco", "dj"),
    }
    EXTENSIONS = (".mp3", ".wav", ".m4a", ".wma")

    def __init__(self) -> None:
        self.enabled: bool = os.name == "nt"
        self.current: Optional[str] = None
        self._paths: Dict[str, str] = {}
        self._opened: Dict[str, bool] = {}
        self._lock = threading.Lock()
        if self.enabled:
            threading.Thread(target=self._prepare, name="DJMusicBuilder", daemon=True).start()

    @property
    def playing(self) -> bool:
        return self.current is not None

    @staticmethod
    def _mci(command: str) -> int:
        """Kirim perintah ke Windows MCI (mendukung mp3, wav, m4a)."""
        return ctypes.windll.winmm.mciSendStringW(command, None, 0, None)

    def _find_user_file(self, mode: str) -> Optional[str]:
        music_dir = os.path.join(BASE_DIR, "music")
        for base in self.FILE_NAMES[mode]:
            for ext in self.EXTENSIONS:
                candidate = os.path.join(music_dir, base + ext)
                if os.path.isfile(candidate):
                    return candidate
        return None

    def _prepare(self) -> None:
        builders = {
            "RAIN": self._build_storm_loop,
            "LOVE": self._build_love_loop,
            "DISCO": self._build_edm_loop,
        }
        try:
            for mode in self.MODES:
                user_file = self._find_user_file(mode)
                if user_file is not None:
                    path = user_file
                else:
                    path = os.path.join(tempfile.gettempdir(), f"hand_filter_{mode.lower()}_loop.wav")
                    with open(path, "wb") as f:
                        f.write(builders[mode]())
                with self._lock:
                    self._paths[mode] = path  # trek yang sudah jadi langsung bisa dipakai
        except Exception as exc:  # musik bersifat opsional
            print(f"[WARN] Musik tidak dapat disiapkan: {exc}")
            self.enabled = False

    # ---------- helper sintesis bersama ----------
    @classmethod
    def _mixer(cls, n: int):
        sr = cls.SAMPLE_RATE
        mix = np.zeros(n, dtype=np.float32)

        def add(start_s: float, snd: np.ndarray, gain: float) -> None:
            i = int(start_s * sr) % n
            end = i + len(snd)
            if end <= n:
                mix[i:end] += snd * gain
            else:  # sambung ke awal agar loop mulus
                cut = n - i
                mix[i:] += snd[:cut] * gain
                mix[: end - n] += snd[cut:] * gain

        return mix, add

    @classmethod
    def _env(cls, length: float, decay: float) -> Tuple[np.ndarray, np.ndarray]:
        t = np.arange(int(cls.SAMPLE_RATE * length), dtype=np.float32) / cls.SAMPLE_RATE
        return t, np.exp(-t * decay).astype(np.float32)

    @classmethod
    def _to_wav(cls, mix: np.ndarray, headroom: float = 0.92) -> bytes:
        peak = float(np.max(np.abs(mix))) or 1.0
        pcm = (np.clip(mix / peak * headroom, -1.0, 1.0) * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(cls.SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())
        return buf.getvalue()

    @classmethod
    def _pad_note(cls, freq: float, length: float, attack: float, release: float) -> np.ndarray:
        """Nada pad hangat: gabungan sinus dengan sedikit detune + envelope halus."""
        sr = cls.SAMPLE_RATE
        t = np.arange(int(sr * length), dtype=np.float32) / sr
        w = (
            np.sin(2 * np.pi * freq * t)
            + 0.5 * np.sin(2 * np.pi * freq * 2.004 * t)
            + 0.25 * np.sin(2 * np.pi * freq * 3.01 * t)
            + 0.6 * np.sin(2 * np.pi * freq * 0.998 * t)
        )
        env = np.minimum(1.0, t / max(attack, 1e-3)) * np.minimum(1.0, (length - t) / max(release, 1e-3))
        return (w * np.clip(env, 0.0, 1.0)).astype(np.float32)

    # ---------- RAIN: badai gelap ----------
    @classmethod
    def _build_storm_loop(cls) -> bytes:
        sr = cls.SAMPLE_RATE
        beat = 60.0 / 76
        bars = 8
        n = int(sr * beat * 4 * bars)
        mix, add = cls._mixer(n)
        rng = np.random.default_rng(11)

        # Desis hujan konstan + gemuruh rendah
        rain = np.diff(rng.standard_normal(n).astype(np.float32), prepend=0.0)
        mix += rain * 0.10
        rumble = np.convolve(rng.standard_normal(n).astype(np.float32), np.ones(220, dtype=np.float32) / 220, mode="same")
        rumble *= 3.0 * (0.6 + 0.4 * np.sin(np.linspace(0, np.pi * bars, n, dtype=np.float32)) ** 2)
        mix += rumble * 0.5

        # Pad minor gelap: Am - F - Dm - E (2 bar per akor)
        chords = [
            (110.0, 130.81, 164.81),
            (87.31, 110.0, 130.81),
            (73.42, 110.0, 146.83),
            (82.41, 123.47, 164.81),
        ]
        for c_i, chord in enumerate(chords):
            length = beat * 8.0
            for f in chord:
                add(c_i * length, cls._pad_note(f, length * 1.02, 1.2, 1.4), 0.16)
            add(c_i * length, cls._pad_note(chord[0] / 2, length * 1.02, 0.6, 1.2), 0.22)

        # Timpani berat
        t, e = cls._env(0.9, 5.5)
        timp = (np.sin(2 * np.pi * (62.0 * t + 40.0 * (1 - np.exp(-t * 14.0)) / 14.0)) * e).astype(np.float32)
        for b in range(bars * 4):
            if b % 4 in (0, 2):
                add(b * beat, timp, 0.85)
            if b % 8 == 7:
                add(b * beat + beat * 0.5, timp, 0.6)

        # Petir: ledakan lowpass berekor panjang + retakan tajam
        for ts in (2.4, 9.7, 15.2, 21.6, 26.9):
            t, e = cls._env(2.4, 1.6)
            body = np.convolve(rng.standard_normal(len(t)).astype(np.float32), np.ones(60, dtype=np.float32) / 60, mode="same")
            add(ts, body * e * 6.0, 0.85)
            t2, e2 = cls._env(0.35, 14.0)
            crack = np.diff(rng.standard_normal(len(t2)).astype(np.float32), prepend=0.0)
            add(ts, crack * e2, 0.55)

        # Nada tegang bertremolo
        notes = [329.63, 392.0, 440.0, 392.0, 329.63, 293.66, 329.63, 246.94]
        for i in range(bars * 2):
            t, e = cls._env(beat * 1.6, 2.5)
            trem = 0.6 + 0.4 * np.sin(2 * np.pi * 7.0 * t)
            add(i * beat * 2, np.sin(2 * np.pi * notes[i % len(notes)] * t) * e * trem, 0.10)

        return cls._to_wav(mix, 0.9)

    # ---------- LOVE: romantis ----------
    @classmethod
    def _build_love_loop(cls) -> bytes:
        sr = cls.SAMPLE_RATE
        beat = 60.0 / 92
        bars = 8
        n = int(sr * beat * 4 * bars)
        mix, add = cls._mixer(n)

        # Pad hangat: C - G - Am - F (2 bar per akor)
        chords = [
            (130.81, 164.81, 196.0),
            (98.0, 123.47, 146.83),
            (110.0, 130.81, 164.81),
            (87.31, 110.0, 130.81),
        ]
        arps = [
            [261.63, 329.63, 392.0, 523.25, 392.0, 329.63],
            [196.0, 246.94, 293.66, 392.0, 293.66, 246.94],
            [220.0, 261.63, 329.63, 440.0, 329.63, 261.63],
            [174.61, 220.0, 261.63, 349.23, 261.63, 220.0],
        ]
        for c_i, chord in enumerate(chords):
            length = beat * 8.0
            for f in chord:
                add(c_i * length, cls._pad_note(f, length * 1.03, 0.9, 1.2), 0.15)
            add(c_i * length, cls._pad_note(chord[0] / 2, length, 0.3, 0.8), 0.20)

            # Music box: arpeggio 8th note dengan overtone lonceng
            for step in range(16):
                f = arps[c_i][step % len(arps[c_i])]
                t, e = cls._env(beat * 1.5, 4.2)
                bell = (
                    np.sin(2 * np.pi * f * t)
                    + 0.35 * np.sin(2 * np.pi * f * 2.0 * t)
                    + 0.15 * np.sin(2 * np.pi * f * 4.01 * t)
                ) * e
                add(c_i * length + step * beat * 0.5, bell.astype(np.float32), 0.20)

        # Detak jantung lembut "dug-dug"
        t, e = cls._env(0.22, 16.0)
        thump = (np.sin(2 * np.pi * 58.0 * t) * e).astype(np.float32)
        for bar in range(bars):
            base = bar * beat * 4
            add(base, thump, 0.50)
            add(base + beat * 0.42, thump, 0.34)
            add(base + beat * 2.0, thump, 0.50)
            add(base + beat * 2.42, thump, 0.34)

        # Kilau lonceng tinggi
        sparkle = [1046.5, 1318.5, 1568.0, 1318.5]
        for i in range(bars * 2):
            t, e = cls._env(0.8, 6.0)
            add(i * beat * 2 + beat * 0.75, (np.sin(2 * np.pi * sparkle[i % 4] * t) * e).astype(np.float32), 0.07)

        return cls._to_wav(mix, 0.9)

    # ---------- DISCO: EDM klub ----------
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

    # ---------- kontrol pemutaran ----------
    def _alias(self, mode: str) -> str:
        return f"hf_{mode.lower()}"

    def play(self, mode: str) -> None:
        """Putar lagu milik filter `mode`. Jika sedang memutar lagu filter lain, otomatis berganti."""
        if not self.enabled or mode not in self.MODES or self.current == mode:
            return
        with self._lock:
            path = self._paths.get(mode)
        if path is None:  # trek belum selesai dibuat
            return
        try:
            self.stop()
            alias = self._alias(mode)
            if not self._opened.get(mode):
                self._mci(f"close {alias}")
                if self._mci(f'open "{path}" alias {alias}') != 0:
                    raise RuntimeError("MCI gagal membuka file musik")
                self._opened[mode] = True
            self._mci(f"seek {alias} to start")
            self._mci(f"play {alias} repeat")
            self.current = mode
        except Exception as exc:
            print(f"[WARN] Musik gagal diputar: {exc}")
            self.enabled = False

    def stop(self) -> None:
        if self.enabled and self.current is not None:
            self._mci(f"stop {self._alias(self.current)}")
        self.current = None

    def close(self) -> None:
        for mode, opened in list(self._opened.items()):
            if opened:
                self._mci(f"stop {self._alias(mode)}")
                self._mci(f"close {self._alias(mode)}")
        self._opened.clear()
        self.current = None
