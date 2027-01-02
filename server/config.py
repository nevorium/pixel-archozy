"""Konfigurasi Archozy.

Semua bisa diatur lewat environment variable (prefix ``ARCHOZY_``) atau file
``config.json`` di root repo. Env menang atas file.

Contoh:
    ARCHOZY_ASR_PRESET=accurate ARCHOZY_TRANSLATOR=ollama uvicorn server.main:app
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("ARCHOZY_DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.environ.get("ARCHOZY_MODELS_DIR", ROOT / "models"))
WEB_DIR = ROOT / "web"


def _load_file() -> dict:
    p = ROOT / "config.json"
    if p.exists():
        try:
            return json.loads(p.read_text("utf-8"))
        except Exception:
            return {}
    return {}


_FILE = _load_file()


def _s(key: str, default: str) -> str:
    return str(os.environ.get(f"ARCHOZY_{key.upper()}", _FILE.get(key.lower(), default)))


def _i(key: str, default: int) -> int:
    try:
        return int(os.environ.get(f"ARCHOZY_{key.upper()}", _FILE.get(key.lower(), default)))
    except Exception:
        return default


def _f(key: str, default: float) -> float:
    try:
        return float(os.environ.get(f"ARCHOZY_{key.upper()}", _FILE.get(key.lower(), default)))
    except Exception:
        return default


def _b(key: str, default: bool) -> bool:
    raw = os.environ.get(f"ARCHOZY_{key.upper()}", _FILE.get(key.lower(), default))
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


# Preset model ASR. Ukuran vs akurasi vs kecepatan.
#   auto     : otomatis -> "accurate" bila ada GPU/CUDA, "turbo" bila CPU
#   kitab    : large-v3 + jeda panjang (700 ms) -> untuk bacaan kitab cepat
#   turbo    : large-v3-turbo, int8  -> cepat, akurasi di bawah large-v3
#   accurate : large-v3, int8/float16 -> akurasi Arab tertinggi di keluarga Whisper
#   balanced : medium, int8          -> untuk laptop/HP kelas menengah
#   fast     : small, int8           -> paling hemat, akurasi turun
#
# Catatan: ``large-v3-turbo`` adalah model *distilasi* (decoder dipangkas).
# Untuk teks klasik yang jarang (fikih, i'rab, harakat) ``large-v3`` penuh
# terbukti lebih akurat; turbo unggul di kecepatan, bukan ketelitian.
ASR_PRESETS: dict[str, dict] = {
    "auto": {"model": "large-v3", "beam_final": 5, "beam_partial": 2},
    "kitab": {"model": "large-v3", "beam_final": 5, "beam_partial": 2,
              "end_silence_ms": 700, "max_segment_ms": 16000},
    "turbo": {"model": "large-v3-turbo", "beam_final": 5, "beam_partial": 1},
    "accurate": {"model": "large-v3", "beam_final": 5, "beam_partial": 2},
    "balanced": {"model": "medium", "beam_final": 5, "beam_partial": 1},
    "fast": {"model": "small", "beam_final": 4, "beam_partial": 1},
}


#: Nilai segmentasi bawaan bila preset tidak menentukan sendiri.
DEFAULT_END_SILENCE_MS = 420
DEFAULT_MAX_SEGMENT_MS = 12000


@lru_cache(maxsize=1)
def _has_cuda() -> bool:
    """Ada GPU CUDA yang bisa dipakai CTranslate2/torch?"""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return True
    except Exception:
        pass
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@dataclass
class Settings:
    # --- server ---
    host: str = _s("host", "0.0.0.0")
    port: int = _i("port", 8000)
    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    models_dir: Path = field(default_factory=lambda: MODELS_DIR)

    # --- ASR ---
    asr_preset: str = _s("asr_preset", "auto")        # auto|kitab|accurate|turbo|balanced|fast
    asr_model: str = _s("asr_model", "")             # override nama/path model
    asr_engine: str = _s("asr_engine", "auto")       # auto|faster-whisper|nemo|demo
    device: str = _s("device", "auto")               # auto|cpu|cuda
    compute_type: str = _s("compute_type", "auto")   # auto|int8|int8_float16|float16|float32
    cpu_threads: int = _i("cpu_threads", 0)          # 0 = otomatis
    language: str = _s("language", "ar")
    use_hotwords: bool = _b("use_hotwords", True)     # bias decoding ke istilah kajian

    # --- Segmentasi (ms) ---
    frame_ms: int = _i("frame_ms", 30)
    # 0 = ikut preset ASR (mis. preset "kitab" memakai 700 ms); isi eksplisit
    # lewat ARCHOZY_END_SILENCE_MS / ARCHOZY_MAX_SEGMENT_MS untuk menimpanya.
    end_silence_ms: int = _i("end_silence_ms", 0)    # jeda yang menutup satu kalimat
    max_segment_ms: int = _i("max_segment_ms", 0)
    min_segment_ms: int = _i("min_segment_ms", 450)
    partial_ms: int = _i("partial_ms", 620)          # interval hipotesis sementara
    preroll_ms: int = _i("preroll_ms", 240)          # audio sebelum mulai bicara

    # --- Penerjemah ---
    translator: str = _s("translator", "auto")       # auto|nllb|ollama|none
    target_lang: str = _s("target_lang", "id")       # id|en|ms
    translate_partials: bool = _b("translate_partials", True)
    ollama_url: str = _s("ollama_url", "http://127.0.0.1:11434")
    ollama_model: str = _s("ollama_model", "qwen2.5:7b-instruct")

    # --- LLM lokal via API OpenAI-compatible -------------------------------
    # Cocok untuk llama.cpp server / vLLM / LM Studio / Ollama (/v1).
    # Ini jalur penerjemah paling akurat yang tetap 100% lokal.
    llm_url: str = _s("llm_url", "http://127.0.0.1:8080")
    llm_model: str = _s("llm_model", "qwen2.5-7b-instruct")
    llm_api_key: str = _s("llm_api_key", "")          # opsional (server lokal biasanya tanpa kunci)
    llm_temperature: float = _f("llm_temperature", 0.15)
    llm_max_tokens: int = _i("llm_max_tokens", 320)
    llm_timeout: float = _f("llm_timeout", 30.0)
    nllb_dir: str = _s("nllb_dir", "")               # folder model CT2 NLLB
    nllb_model: str = _s("nllb_model", "facebook/nllb-200-distilled-600M")
    context_segments: int = _i("context_segments", 3)  # konteks untuk prompt/LLM

    # --- lain-lain ---
    demo: bool = _b("demo", False)                   # paksa mode demo (tanpa model)
    log_level: str = _s("log_level", "INFO")

    def __post_init__(self) -> None:
        """Lengkapi nilai yang bergantung pada preset ASR."""
        preset = self.preset()
        if not self.end_silence_ms:
            self.end_silence_ms = int(preset.get("end_silence_ms", DEFAULT_END_SILENCE_MS))
        if not self.max_segment_ms:
            self.max_segment_ms = int(preset.get("max_segment_ms", DEFAULT_MAX_SEGMENT_MS))

    def as_public_dict(self) -> dict:
        d = asdict(self)
        d["data_dir"] = str(self.data_dir)
        d["models_dir"] = str(self.models_dir)
        return d

    def resolved_preset_name(self) -> str:
        """Nama preset efektif (``auto`` dipetakan sesuai ketersediaan GPU)."""
        name = self.asr_preset
        if name == "auto":
            return "accurate" if _has_cuda() else "turbo"
        return name if name in ASR_PRESETS else "turbo"

    def preset(self) -> dict:
        return ASR_PRESETS[self.resolved_preset_name()]


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.data_dir.mkdir(parents=True, exist_ok=True)
        _settings.models_dir.mkdir(parents=True, exist_ok=True)
    return _settings


def reset_settings() -> None:
    global _settings
    _settings = None
