"""Konfigurasi Archozy.

Semua bisa diatur lewat environment variable (prefix ``ARCHOZY_``) atau file
``config.json`` di root repo. Env menang atas file.

Contoh:
    ARCHOZY_ASR_PRESET=accurate ARCHOZY_TRANSLATOR=ollama uvicorn server.main:app
"""
from __future__ import annotations

import json
import os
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
#   turbo    : large-v3-turbo, int8  -> sweet spot (disarankan, GPU/CPU modern)
#   accurate : large-v3, int8/float16 -> akurasi Arab tertinggi di keluarga Whisper
#   balanced : medium, int8          -> untuk laptop/HP kelas menengah
#   fast     : small, int8           -> paling hemat, akurasi turun
ASR_PRESETS: dict[str, dict] = {
    "turbo": {"model": "large-v3-turbo", "beam_final": 5, "beam_partial": 1},
    "accurate": {"model": "large-v3", "beam_final": 5, "beam_partial": 2},
    "balanced": {"model": "medium", "beam_final": 5, "beam_partial": 1},
    "fast": {"model": "small", "beam_final": 4, "beam_partial": 1},
}


@dataclass
class Settings:
    # --- server ---
    host: str = _s("host", "0.0.0.0")
    port: int = _i("port", 8000)
    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    models_dir: Path = field(default_factory=lambda: MODELS_DIR)

    # --- ASR ---
    asr_preset: str = _s("asr_preset", "turbo")      # turbo|accurate|balanced|fast
    asr_model: str = _s("asr_model", "")             # override nama/path model
    asr_engine: str = _s("asr_engine", "auto")       # auto|faster-whisper|nemo|demo
    device: str = _s("device", "auto")               # auto|cpu|cuda
    compute_type: str = _s("compute_type", "auto")   # auto|int8|int8_float16|float16|float32
    cpu_threads: int = _i("cpu_threads", 0)          # 0 = otomatis
    language: str = _s("language", "ar")
    use_hotwords: bool = _b("use_hotwords", True)     # bias decoding ke istilah kajian

    # --- Segmentasi (ms) ---
    frame_ms: int = _i("frame_ms", 30)
    end_silence_ms: int = _i("end_silence_ms", 420)  # jeda yang menutup satu kalimat
    max_segment_ms: int = _i("max_segment_ms", 12000)
    min_segment_ms: int = _i("min_segment_ms", 450)
    partial_ms: int = _i("partial_ms", 620)          # interval hipotesis sementara
    preroll_ms: int = _i("preroll_ms", 240)          # audio sebelum mulai bicara

    # --- Penerjemah ---
    translator: str = _s("translator", "auto")       # auto|nllb|ollama|none
    target_lang: str = _s("target_lang", "id")       # id|en|ms
    translate_partials: bool = _b("translate_partials", True)
    ollama_url: str = _s("ollama_url", "http://127.0.0.1:11434")
    ollama_model: str = _s("ollama_model", "qwen2.5:7b-instruct")
    nllb_dir: str = _s("nllb_dir", "")               # folder model CT2 NLLB
    nllb_model: str = _s("nllb_model", "facebook/nllb-200-distilled-600M")
    context_segments: int = _i("context_segments", 3)  # konteks untuk prompt/LLM

    # --- lain-lain ---
    demo: bool = _b("demo", False)                   # paksa mode demo (tanpa model)
    log_level: str = _s("log_level", "INFO")

    def as_public_dict(self) -> dict:
        d = asdict(self)
        d["data_dir"] = str(self.data_dir)
        d["models_dir"] = str(self.models_dir)
        return d

    def preset(self) -> dict:
        return ASR_PRESETS.get(self.asr_preset, ASR_PRESETS["turbo"])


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
