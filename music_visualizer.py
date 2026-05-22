from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Optional

import numpy as np

try:
    import librosa
except ImportError:  # pragma: no cover - optional dependency
    librosa = None

try:
    import pygame
except ImportError:  # pragma: no cover - optional dependency
    pygame = None

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover - optional dependency
    sd = None


class MusicVisualizer:
    """Audio analysis for music-file playback, microphone input, or demo fallback."""

    def __init__(
        self,
        music_path: Optional[str] = None,
        use_microphone: bool = False,
        sample_rate: int = 22050,
        fallback_bpm: float = 120.0,
    ) -> None:
        self.music_path = Path(music_path).expanduser() if music_path else None
        self.use_microphone = use_microphone
        self.sample_rate = sample_rate
        self.fallback_bpm = fallback_bpm

        self.source = "demo"
        self.status_message = "Demo pulse mode"
        self.tempo_bpm = fallback_bpm

        self.track_duration = 0.0
        self.track_start_time = 0.0
        self.last_music_time = 0.0
        self.beat_index = 0
        self.last_beat_clock = 0.0
        self.last_beat_time = 0.0
        self.energy_times = np.array([], dtype=np.float32)
        self.energy_curve = np.array([], dtype=np.float32)
        self.bass_curve = np.array([], dtype=np.float32)
        self.beat_times = np.array([], dtype=np.float32)

        self.audio_chunks: Deque[np.ndarray] = deque(maxlen=8)
        self.stream = None
        self.noise_floor = 0.004
        self.prev_intensity = 0.0
        self.prev_bass = 0.0
        self.beat_decay = 0.0
        self.demo_start = time.perf_counter()
        self.sound_hold_until = 0.0
        self.prev_sound_detected = False
        self.mic_trigger_threshold = 0.009

    def start(self) -> None:
        if self.music_path and self.music_path.exists():
            started = self._start_music_file_mode()
            if started:
                return

        if self.use_microphone:
            started = self._start_microphone_mode()
            if started:
                return

        self.source = "demo"
        self.status_message = "Demo pulse mode active"

    def stop(self) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        if pygame is not None:
            try:
                if pygame.mixer.get_init():
                    pygame.mixer.music.stop()
                    pygame.mixer.quit()
            except pygame.error:
                pass

    def update(self) -> Dict[str, float | bool | str]:
        if self.source == "music_file":
            return self._update_music_file()
        if self.source == "microphone":
            return self._update_microphone()
        return self._update_demo()

    def _start_music_file_mode(self) -> bool:
        if librosa is None or pygame is None:
            missing = []
            if librosa is None:
                missing.append("librosa")
            if pygame is None:
                missing.append("pygame")
            self.status_message = f"Music file mode unavailable: missing {', '.join(missing)}"
            return False

        try:
            self._analyse_music_file(self.music_path)
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            pygame.mixer.music.load(str(self.music_path))
            pygame.mixer.music.play(-1)
            self.track_start_time = time.perf_counter()
            self.source = "music_file"
            self.status_message = f"Music sync: {self.music_path.name}"
            return True
        except Exception as exc:  # pragma: no cover - device and codec dependent
            self.status_message = f"Music file mode failed: {exc}"
            return False

    def _start_microphone_mode(self) -> bool:
        if sd is None:
            self.status_message = "Microphone mode unavailable: missing sounddevice"
            return False

        try:
            self.stream = sd.InputStream(
                channels=1,
                samplerate=self.sample_rate,
                blocksize=1024,
                callback=self._audio_callback,
            )
            self.stream.start()
            self.source = "microphone"
            self.status_message = "Microphone reactive mode"
            return True
        except Exception as exc:  # pragma: no cover - hardware dependent
            self.stream = None
            self.status_message = f"Microphone mode failed: {exc}"
            return False

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        del frames, time_info, status
        samples = np.array(indata[:, 0], dtype=np.float32)
        self.audio_chunks.append(samples.copy())

    def _analyse_music_file(self, music_path: Path) -> None:
        audio, sr = librosa.load(str(music_path), sr=self.sample_rate, mono=True)
        hop_length = 512
        onset_env = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=hop_length)
        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, hop_length=hop_length
        )
        rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=hop_length)[0]
        spectrum = np.abs(librosa.stft(audio, n_fft=2048, hop_length=hop_length))
        frequencies = librosa.fft_frequencies(sr=sr, n_fft=2048)
        bass_mask = frequencies <= 180
        bass_energy = spectrum[bass_mask].mean(axis=0)

        self.energy_times = librosa.frames_to_time(
            np.arange(len(rms)), sr=sr, hop_length=hop_length
        ).astype(np.float32)
        self.energy_curve = self._normalize_curve(rms)
        self.bass_curve = self._normalize_curve(bass_energy)
        self.beat_times = librosa.frames_to_time(
            beat_frames, sr=sr, hop_length=hop_length
        ).astype(np.float32)
        self.tempo_bpm = float(np.squeeze(tempo)) if np.size(tempo) else self.fallback_bpm
        self.track_duration = float(librosa.get_duration(y=audio, sr=sr))
        self.beat_index = 0
        self.last_music_time = 0.0

    def _update_music_file(self) -> Dict[str, float | bool | str]:
        raw_elapsed = time.perf_counter() - self.track_start_time
        if self.track_duration <= 0:
            return self._update_demo()

        current_time = raw_elapsed % self.track_duration
        if current_time < self.last_music_time:
            self.beat_index = 0
        self.last_music_time = current_time

        intensity = float(np.interp(current_time, self.energy_times, self.energy_curve))
        bass = float(np.interp(current_time, self.energy_times, self.bass_curve))

        beat_pulse = False
        while self.beat_index < len(self.beat_times) and current_time >= self.beat_times[self.beat_index]:
            beat_pulse = True
            self.last_beat_time = float(self.beat_times[self.beat_index])
            self.beat_index += 1

        return self._format_state(
            intensity=intensity,
            bass=bass,
            beat_pulse=beat_pulse,
            clock_time=current_time,
            sound_detected=True,
        )

    def _update_microphone(self) -> Dict[str, float | bool | str]:
        if self.audio_chunks:
            samples = np.concatenate(list(self.audio_chunks))
            self.audio_chunks.clear()
        else:
            samples = np.zeros(1024, dtype=np.float32)

        raw_level = float(np.sqrt(np.mean(np.square(samples))))
        clock_time = time.perf_counter()

        silence_like = raw_level < self.noise_floor * 1.4
        if silence_like:
            self.noise_floor = self.noise_floor * 0.97 + raw_level * 0.03
        else:
            self.noise_floor = self.noise_floor * 0.995 + raw_level * 0.005

        sound_threshold = max(self.mic_trigger_threshold, self.noise_floor * 2.35)
        instantaneous_sound = raw_level > sound_threshold
        if instantaneous_sound:
            self.sound_hold_until = clock_time + 0.22
        sound_detected = instantaneous_sound or clock_time < self.sound_hold_until

        intensity = 0.0
        if sound_detected:
            intensity = float(np.clip((raw_level - sound_threshold) * 42.0, 0.0, 1.0))

        windowed = samples * np.hanning(len(samples))
        fft_magnitude = np.abs(np.fft.rfft(windowed))
        if np.max(fft_magnitude) > 0:
            fft_magnitude = fft_magnitude / np.max(fft_magnitude)
        bass_bins = min(18, len(fft_magnitude))
        bass = 0.0
        if sound_detected:
            bass = float(np.clip(np.mean(fft_magnitude[:bass_bins]) * 1.3, 0.0, 1.0))

        onset_trigger = instantaneous_sound and not self.prev_sound_detected
        beat_gate = max(0.12, self.prev_intensity * 0.82 + 0.08)
        beat_pulse = (
            sound_detected
            and (
                onset_trigger
                or (
                    intensity > beat_gate
                    and bass > max(0.12, self.prev_bass * 0.8)
                )
            )
            and clock_time - self.last_beat_clock > 0.18
        )
        if beat_pulse:
            self.last_beat_clock = clock_time
        self.prev_sound_detected = instantaneous_sound

        self.status_message = (
            "Microphone listening..."
            if not sound_detected
            else f"Sound detected | level {raw_level:.3f}"
        )

        return self._format_state(
            intensity=intensity,
            bass=bass,
            beat_pulse=beat_pulse,
            clock_time=clock_time,
            sound_detected=sound_detected,
        )

    def _update_demo(self) -> Dict[str, float | bool | str]:
        elapsed = time.perf_counter() - self.demo_start
        beat_phase = (elapsed * self.fallback_bpm / 60.0) % 1.0
        beat_pulse = beat_phase < 0.08
        intensity = 0.42 + 0.3 * math.sin(elapsed * 2.4) + 0.12 * math.sin(elapsed * 7.8)
        bass = 0.45 + 0.35 * math.sin(elapsed * 1.6 + 1.2)
        return self._format_state(
            intensity=float(np.clip(intensity, 0.0, 1.0)),
            bass=float(np.clip(bass, 0.0, 1.0)),
            beat_pulse=beat_pulse,
            clock_time=elapsed,
            sound_detected=True,
        )

    def _format_state(
        self,
        intensity: float,
        bass: float,
        beat_pulse: bool,
        clock_time: float,
        sound_detected: bool = True,
    ) -> Dict[str, float | bool | str]:
        smooth_intensity = 0.14 if sound_detected else 0.28
        smooth_bass = 0.18 if sound_detected else 0.3
        self.prev_intensity = self.prev_intensity * (1.0 - smooth_intensity) + intensity * smooth_intensity
        self.prev_bass = self.prev_bass * (1.0 - smooth_bass) + bass * smooth_bass
        self.beat_decay = max(self.beat_decay * 0.84, 0.0)

        if beat_pulse:
            boost = max(self.prev_intensity, self.prev_bass, 0.5)
            self.beat_decay = min(1.0, 0.55 + boost * 0.6)

        return {
            "source": self.source,
            "status": self.status_message,
            "intensity": float(np.clip(self.prev_intensity, 0.0, 1.0)),
            "bass": float(np.clip(self.prev_bass, 0.0, 1.0)),
            "beat_pulse": bool(beat_pulse),
            "beat_strength": float(np.clip(self.beat_decay, 0.0, 1.0)),
            "tempo_bpm": float(self.tempo_bpm),
            "clock_time": float(clock_time),
            "sound_detected": bool(sound_detected),
        }

    @staticmethod
    def _normalize_curve(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        if not np.any(values):
            return np.zeros_like(values)
        low = np.percentile(values, 5)
        high = np.percentile(values, 98)
        normalized = (values - low) / max(high - low, 1e-5)
        return np.clip(normalized, 0.0, 1.0)
