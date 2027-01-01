"""Pabrik mesin ASR + deteksi ketersediaan."""
from __future__ import annotations

import importlib.util
import logging

from ..config import Settings
from .base import Engine, Transcript

log = logging.getLogger("archozy.asr")

__all__ = ["Engine", "Transcript", "create_engine", "capabilities", "faster_whisper_available"]


def faster_whisper_available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def nemo_available() -> bool:
    return importlib.util.find_spec("nemo") is not None


def capabilities(settings: Settings) -> dict:
    fw = faster_whisper_available()
    nm = nemo_available()
    cuda = False
    try:
        import ctranslate2

        cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        pass
    return {
        "faster_whisper": fw,
        "nemo": nm,
        "cuda": cuda,
        "asr_ready": fw or nm,
        "engine_choice": settings.asr_engine,
        "preset": settings.asr_preset,
        "preset_model": settings.preset()["model"],
        "demo": settings.demo,
    }


def create_engine(settings: Settings) -> Engine:
    """Pilih mesin sesuai config; jatuh ke demo kalau tidak ada yang siap."""
    choice = settings.asr_engine
    if settings.demo:
        choice = "demo"

    if choice in ("auto", "faster-whisper"):
        if faster_whisper_available():
            from .faster_whisper_engine import FasterWhisperEngine

            return FasterWhisperEngine(settings)
        if choice == "faster-whisper":
            raise RuntimeError("faster-whisper belum terpasang: pip install faster-whisper")

    if choice in ("auto", "nemo") and nemo_available():
        from .nemo_engine import NemoEngine

        return NemoEngine(settings)

    log.warning(
        "Tidak ada mesin ASR lokal yang terpasang — memakai mode DEMO. "
        "Pasang mesin asli: pip install faster-whisper"
    )
    from .demo_engine import DemoEngine

    return DemoEngine(settings)
