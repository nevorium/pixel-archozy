"""faster-whisper (CTranslate2) — mesin ASR default Archozy.

Kenapa faster-whisper?
- 4x lebih cepat dari openai-whisper dengan memori jauh lebih kecil (int8).
- Multibahasa, mendukung Arab dengan cukup baik.
- Bisa jalan di CPU laptop; kalau ada GPU NVIDIA, otomatis dipakai.

Model yang disarankan untuk kajian kitab berbahasa Arab fusha:
- ``large-v3-turbo``  : paling pas untuk real-time (akurasi ~large-v3, ~6x cepat)
- ``large-v3``        : akurasi tertinggi, butuh GPU/CPU kuat untuk real-time
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np

from ..config import Settings
from ..glossary import arabic_hotwords
from ..text import clean_arabic, is_garbage
from .base import Engine, Transcript

log = logging.getLogger("archozy.asr.faster_whisper")


def _has_hotwords() -> bool:
    """Apakah versi faster-whisper yang terpasang mendukung ``hotwords``?"""
    try:
        import inspect

        from faster_whisper import WhisperModel

        return "hotwords" in inspect.signature(WhisperModel.transcribe).parameters
    except Exception:
        return False


def _detect_device(settings: Settings) -> tuple[str, str]:
    device = settings.device
    if device == "auto":
        device = "cpu"
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                device = "cuda"
        except Exception:
            pass
    compute = settings.compute_type
    if compute == "auto":
        compute = "int8_float16" if device == "cuda" else "int8"
    return device, compute


class FasterWhisperEngine(Engine):
    name = "faster-whisper"

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.device, self.compute_type = _detect_device(settings)
        self.model_name = settings.asr_model or settings.preset()["model"]
        self.language = settings.language
        self.beam_final = settings.preset()["beam_final"]
        self.beam_partial = settings.preset()["beam_partial"]
        self.cpu_threads = settings.cpu_threads or 0
        self._model = None
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._stats = {"calls": 0, "audio_s": 0.0, "proc_s": 0.0}
        self.hotwords = arabic_hotwords() if settings.use_hotwords else ""
        self._supports_hotwords: bool | None = None

    # ---------- lifecycle ----------
    def load(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            from faster_whisper import WhisperModel

            t0 = time.time()
            kwargs = dict(
                device=self.device,
                compute_type=self.compute_type,
                download_root=str(self.settings.models_dir / "whisper"),
            )
            if self.cpu_threads:
                kwargs["cpu_threads"] = self.cpu_threads
            log.info("Memuat model %s (%s/%s)...", self.model_name, self.device, self.compute_type)
            self._supports_hotwords = _has_hotwords()
            self._model = WhisperModel(self.model_name, **kwargs)
            self.started = True
            log.info("Model siap dalam %.1fs", time.time() - t0)

    def info(self) -> dict:
        return {
            "engine": self.name,
            "model": self.model_name,
            "device": self.device,
            "compute_type": self.compute_type,
            "beam_final": self.beam_final,
            "language": self.language,
            "hotwords": bool(self.hotwords and self._supports_hotwords),
            "ready": self.started,
            "rtf": self.rtf(),
        }

    def rtf(self) -> float:
        if self._stats["audio_s"] <= 0:
            return 0.0
        return self._stats["proc_s"] / self._stats["audio_s"]

    def close(self) -> None:
        self._model = None
        self.started = False

    # ---------- inference ----------
    def transcribe(
        self,
        audio: np.ndarray,
        *,
        partial: bool = False,
        prompt: str = "",
        t_start: float = 0.0,
    ) -> Transcript:
        if audio is None or audio.size < 1600:  # <100 ms: tidak ada gunanya
            return Transcript("", 0.0, 0.0, 0.0)
        self.load()
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        dur = float(audio.size) / 16000.0
        t0 = time.perf_counter()
        kwargs = {}
        if self._supports_hotwords and self.hotwords:
            kwargs["hotwords"] = self.hotwords
        with self._lock:
            segments, _info = self._model.transcribe(
                audio,
                language=self.language,
                task="transcribe",
                beam_size=self.beam_partial if partial else self.beam_final,
                best_of=1 if partial else self.beam_final,
                temperature=0.0,
                condition_on_previous_text=False,
                initial_prompt=prompt or None,
                without_timestamps=True,
                vad_filter=False,
                no_speech_threshold=0.75 if partial else 0.6,
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                **kwargs,
            )
            text_parts: list[str] = []
            logprob = 0.0
            no_speech = 0.0
            n = 0
            for seg in segments:
                text_parts.append(seg.text)
                logprob += seg.avg_logprob
                no_speech = max(no_speech, getattr(seg, "no_speech_prob", 0.0) or 0.0)
                n += 1
        proc = time.perf_counter() - t0
        self._stats["calls"] += 1
        self._stats["audio_s"] += dur
        self._stats["proc_s"] += proc

        text = clean_arabic(" ".join(text_parts))
        if is_garbage(text):
            return Transcript("", logprob / max(n, 1), no_speech, dur)
        return Transcript(text, logprob / max(n, 1), no_speech, dur)
