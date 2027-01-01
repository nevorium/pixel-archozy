"""NVIDIA NeMo FastConformer (Arab) — mesin opsional, akurasi Arab tertinggi.

Status: **eksperimental**. Tidak dipilih otomatis. Aktifkan dengan:
    ARCHOZY_ASR_ENGINE=nemo pip install -r requirements-optional.txt

Kenapa NeMo? Model ``nvidia/stt_ar_fastconformer_hybrid_large_pc`` dilatih
khusus pada korpus Arab (termasuk dialek + MSA) dan tersedia versi *cache-aware
streaming* yang latensinya ~100–300 ms tanpa menunggu akhir kalimat. Untuk
audio bersih dan istilah fusha, WER-nya biasanya lebih baik daripada Whisper.

Catatan: NeMo butuh torch (~2 GB) + GPU lebih disarankan.
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np

from ..config import Settings
from ..text import clean_arabic, is_garbage
from .base import Engine, Transcript

log = logging.getLogger("archozy.asr.nemo")

DEFAULT_MODEL = "nvidia/stt_ar_fastconformer_hybrid_large_pc"


class NemoEngine(Engine):
    name = "nemo"

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.model_name = settings.asr_model or DEFAULT_MODEL
        self.device = "cuda" if settings.device in ("auto", "cuda") else "cpu"
        self._model = None
        self._lock = threading.Lock()

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import nemo.collections.asr as nemo_asr
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "NeMo belum terpasang. Jalankan: pip install -r requirements-optional.txt"
            ) from e
        log.info("Memuat NeMo %s ...", self.model_name)
        t0 = time.time()
        model = nemo_asr.models.ASRModel.from_pretrained(self.model_name)
        try:
            model = model.to(self.device)
        except Exception:  # CPU-only build
            self.device = "cpu"
        model.eval()
        self._model = model
        self.started = True
        log.info("NeMo siap dalam %.1fs", time.time() - t0)

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        partial: bool = False,
        prompt: str = "",
        t_start: float = 0.0,
    ) -> Transcript:
        if audio is None or audio.size < 1600:
            return Transcript("", 0.0, 0.0, 0.0)
        self.load()
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        dur = float(audio.size) / 16000.0
        with self._lock:
            out = self._model.transcribe([audio], batch_size=1, verbose=False)
        text = out[0] if isinstance(out, (list, tuple)) and out and isinstance(out[0], str) else getattr(out[0], "text", "")
        text = clean_arabic(text)
        if is_garbage(text):
            return Transcript("", 0.0, 0.0, dur)
        return Transcript(text, 0.0, 0.0, dur)

    def info(self) -> dict:
        return {
            "engine": self.name,
            "model": self.model_name,
            "device": self.device,
            "ready": self.started,
            "experimental": True,
        }
