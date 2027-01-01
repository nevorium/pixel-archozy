"""Segmentasi audio streaming: VAD + pemotongan kalimat.

Pipeline:
    PCM16 16 kHz  ->  frame 30 ms  ->  VAD  ->  buffer kalimat
                                              |-> partial (tiap ~620 ms)
                                              `-> final (setelah jeda 420 ms)

Kenapa begini? Whisper tidak benar-benar streaming. Strategi paling akurat +
cepat untuk ceramah: potong per kalimat (endpointing), decode kalimat pendek.
Kalimat 2–10 detik jauh lebih akurat daripada decode 30 detik sekaligus, dan
latensinya kecil karena tidak perlu menunggu konteks panjang.
"""
from __future__ import annotations

import collections
import logging
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

log = logging.getLogger("archozy.audio")

SAMPLE_RATE = 16000

try:  # VAD akurat & murah (butuh paket webrtcvad)
    import webrtcvad

    _HAS_WEBRTC = True
except Exception:  # pragma: no cover - tergantung environment
    webrtcvad = None  # type: ignore
    _HAS_WEBRTC = False


def pcm16_to_float32(data: bytes) -> np.ndarray:
    if not data:
        return np.zeros(0, dtype=np.float32)
    arr = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    return arr / 32768.0


def float32_to_pcm16(arr: np.ndarray) -> bytes:
    a = np.clip(arr, -1.0, 1.0)
    return (a * 32767.0).astype(np.int16).tobytes()


def rms(arr: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr), dtype=np.float64)))


class Vad:
    """VAD hybrid: WebRTC VAD + gerbang energi adaptif terhadap derau ruangan."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, frame_ms: int = 30, mode: int = 2):
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self._vad = None
        if _HAS_WEBRTC:
            try:
                self._vad = webrtcvad.Vad(mode)  # 2 = agresif (bagus untuk ruangan ramai)
            except Exception as e:  # pragma: no cover
                log.warning("WebRTC VAD gagal diinisialisasi: %s", e)
        self.noise_floor = 0.004

    @property
    def name(self) -> str:
        return "webrtcvad" if self._vad is not None else "energy"

    def frame_bytes(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000) * 2

    def is_speech(self, pcm_frame: bytes, samples: np.ndarray) -> bool:
        level = rms(samples)
        # derau ruangan: ikut turun/naik perlahan saat frame hening
        gate = max(0.0045, self.noise_floor * 2.6)
        noisy_enough = level > gate
        if not noisy_enough:
            self.noise_floor = 0.97 * self.noise_floor + 0.03 * level
            return False
        if self._vad is not None:
            try:
                if not self._vad.is_speech(pcm_frame, self.sample_rate):
                    self.noise_floor = 0.98 * self.noise_floor + 0.02 * level
                    return False
            except Exception:  # frame salah ukuran -> jatuh ke energi
                pass
        return True


@dataclass
class AudioEvent:
    kind: str            # "partial" | "final"
    seg_id: int
    audio: np.ndarray    # float32 mono 16 kHz
    start: float         # detik (relatif awal sesi)
    end: float
    reason: str = ""     # "silence" | "maxlen" | "partial" | "stop"

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class Segmenter:
    """Mengubah aliran PCM menjadi event partial/final per kalimat."""

    def __init__(
        self,
        frame_ms: int = 30,
        end_silence_ms: int = 420,
        max_segment_ms: int = 12000,
        min_segment_ms: int = 450,
        partial_ms: int = 620,
        preroll_ms: int = 240,
        sample_rate: int = SAMPLE_RATE,
        vad: Vad | None = None,
    ):
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.frame_bytes = self.frame_samples * 2
        self.end_silence_ms = end_silence_ms
        self.max_segment_ms = max_segment_ms
        self.min_segment_ms = min_segment_ms
        self.partial_ms = partial_ms
        self.preroll_frames = max(1, int(preroll_ms / frame_ms))
        self.vad = vad or Vad(sample_rate, frame_ms)

        self._inbuf = bytearray()
        self._preroll: collections.deque[tuple[bytes, np.ndarray]] = collections.deque(maxlen=self.preroll_frames)
        self._buf: list[np.ndarray] = []
        self._buf_n = 0                 # jumlah sample di buffer (akurat walau ada tail)
        self._buf_start_ms = 0.0
        self._pos_ms = 0.0            # posisi waktu audio (ms) yang sudah diproses
        self._in_speech = False
        self._voiced_run = 0
        self._silence_ms = 0.0
        self._last_partial_ms = 0.0
        self._seg_id = 0
        self._pending_speech_ms = 0.0  # durasi suara di buffer (tanpa preroll)

    # ---------- API ----------
    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def current_seg_id(self) -> int:
        """ID kalimat yang sedang dikumpulkan (untuk membuang partial basi)."""
        return self._seg_id

    def current_audio(self) -> np.ndarray:
        return np.concatenate(self._buf) if self._buf else np.zeros(0, dtype=np.float32)

    def flush(self) -> list[AudioEvent]:
        """Paksa tutup kalimat yang sedang berjalan (dipakai saat stop)."""
        events: list[AudioEvent] = []
        if self._in_speech and self._buf:
            events.append(self._finish("stop"))
        self._inbuf.clear()
        return events

    def push(self, pcm: bytes) -> list[AudioEvent]:
        """Masukkan PCM16 mono 16 kHz, kembalikan event yang siap dikirim."""
        events: list[AudioEvent] = []
        if not pcm:
            return events
        self._inbuf.extend(pcm)
        while len(self._inbuf) >= self.frame_bytes:
            frame = bytes(self._inbuf[: self.frame_bytes])
            del self._inbuf[: self.frame_bytes]
            events.extend(self._on_frame(frame))
        return events

    # ---------- internal ----------
    def _on_frame(self, frame: bytes) -> list[AudioEvent]:
        events: list[AudioEvent] = []
        samples = pcm16_to_float32(frame)
        self._pos_ms += self.frame_ms
        voiced = self.vad.is_speech(frame, samples)

        if not self._in_speech:
            self._preroll.append((frame, samples))
            self._voiced_run = self._voiced_run + 1 if voiced else 0
            if self._voiced_run >= 3:  # 3 frame (~90 ms) baru dianggap mulai bicara
                self._start_speech()
            return events

        self._buf.append(samples)
        self._buf_n += samples.size
        if voiced:
            self._silence_ms = 0.0
            self._pending_speech_ms += self.frame_ms
        else:
            self._silence_ms += self.frame_ms

        total_ms = self._buf_n / self.sample_rate * 1000.0
        if self._silence_ms >= self.end_silence_ms:
            if self._pending_speech_ms >= self.min_segment_ms:
                events.append(self._finish("silence"))
            else:  # cuma batuk/berisik sebentar -> buang
                self._reset()
            return events

        if total_ms >= self.max_segment_ms:
            events.append(self._finish("maxlen"))
            return events

        if self._pending_speech_ms >= self.min_segment_ms and (self._pos_ms - self._last_partial_ms) >= self.partial_ms:
            self._last_partial_ms = self._pos_ms
            audio = self.current_audio()
            start = max(0.0, self._buf_start_ms / 1000.0)
            events.append(
                AudioEvent("partial", self._seg_id, audio, start, start + len(audio) / self.sample_rate, "partial")
            )
        return events

    def _start_speech(self) -> None:
        self._in_speech = True
        self._silence_ms = 0.0
        self._pending_speech_ms = float(self._voiced_run * self.frame_ms)
        preroll = list(self._preroll)
        self._buf = [s for _, s in preroll]
        self._buf_n = int(sum(s.size for s in self._buf))
        frames = len(preroll)
        self._buf_start_ms = max(0.0, self._pos_ms - frames * self.frame_ms)
        self._last_partial_ms = 0.0
        self._preroll.clear()
        self._voiced_run = 0

    def _finish(self, reason: str) -> AudioEvent:
        audio = self.current_audio()
        start = max(0.0, self._buf_start_ms / 1000.0)
        end = start + len(audio) / self.sample_rate
        if reason == "silence":  # buang ekor hening
            keep = max(1, int(len(audio) - (self._silence_ms / 1000.0) * self.sample_rate))
            audio = audio[:keep]
            end = start + len(audio) / self.sample_rate
        ev = AudioEvent("final", self._seg_id, audio, start, end, reason)
        self._seg_id += 1
        # sambung: sisa audio terakhir jadi preroll kalimat berikutnya
        tail_ms = min(300.0, ev.duration * 1000)
        tail_samples = int(tail_ms / 1000 * self.sample_rate)
        if tail_samples > 0 and audio.size > tail_samples and reason == "maxlen":
            tail = audio[-tail_samples:]
            self._set_preroll_from(tail, end - tail_ms / 1000.0)
        self._reset(keep_preroll=reason == "maxlen")
        return ev

    def _set_preroll_from(self, tail: np.ndarray, t0: float) -> None:
        self._buf = [tail]
        self._buf_n = int(tail.size)
        self._buf_start_ms = t0 * 1000
        self._in_speech = True
        self._pending_speech_ms = 0.0
        self._silence_ms = 0.0
        self._last_partial_ms = self._pos_ms

    def _reset(self, keep_preroll: bool = False) -> None:
        if not keep_preroll:
            self._buf = []
            self._buf_n = 0
            self._preroll.clear()
            self._in_speech = False
            self._pending_speech_ms = 0.0
        self._silence_ms = 0.0
        self._voiced_run = 0


def resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resample sederhana (linear). Cukup untuk suara 16 kHz; browser sudah
    mengirim 16 kHz, ini hanya jaring pengaman untuk file audio lain."""
    if sr_in == sr_out or x.size == 0:
        return x.astype(np.float32)
    n_out = int(round(x.size * sr_out / sr_in))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    idx = np.linspace(0, x.size - 1, n_out, dtype=np.float64)
    lo = np.floor(idx).astype(np.int64)
    hi = np.minimum(lo + 1, x.size - 1)
    frac = (idx - lo).astype(np.float32)
    return (x[lo] * (1 - frac) + x[hi] * frac).astype(np.float32)


def concat_audio(chunks: Iterable[np.ndarray]) -> np.ndarray:
    chunks = [c for c in chunks if c is not None and c.size]
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def seconds(arr: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    return float(arr.size) / sr


def db(level: float) -> float:
    return 20 * math.log10(max(level, 1e-6))
