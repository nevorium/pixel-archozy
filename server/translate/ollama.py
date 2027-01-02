"""Penerjemah via LLM lokal (Ollama) — paling paham konteks kajian.

Kelebihan dibanding NLLB: mengikuti glossary, konsisten menyebut istilah
(hadis/sanad/matan), dan tahu konteks beberapa kalimat sebelumnya.
Kekurangan: butuh model 3B–8B & RAM/VRAM lebih besar, latensi 300 ms – 2 s.

Contoh:  ollama pull qwen2.5:7b-instruct
"""
from __future__ import annotations

import logging
import time

from ..config import Settings
from . import Translator
from .prompt import build_system, build_user, clean_output, glossary_line

log = logging.getLogger("archozy.translate.ollama")


class OllamaTranslator(Translator):
    name = "ollama"
    fast = False  # hipotesis sementara cukup diterjemahkan di final saja (bisa diubah)

    def __init__(self, settings: Settings):
        self.settings = settings
        self.url = settings.ollama_url.rstrip("/")
        self.model = settings.ollama_model
        self.lang = settings.target_lang
        self.glossary = glossary_line()
        self.system = build_system(settings.target_lang, self.glossary)
        self._stats = {"calls": 0, "sec": 0.0}
        try:
            import httpx

            self._httpx = httpx
        except Exception:  # pragma: no cover
            self._httpx = None

    def ping(self) -> bool:
        if self._httpx is None:
            return False
        try:
            r = self._httpx.get(f"{self.url}/api/tags", timeout=0.6)
            return r.status_code == 200
        except Exception:
            return False

    def info(self) -> dict:
        avg = self._stats["sec"] / self._stats["calls"] if self._stats["calls"] else 0.0
        return {
            "translator": self.name,
            "model": self.model,
            "url": self.url,
            "ready": self.ping(),
            "fast": self.fast,
            "avg_latency_ms": round(avg * 1000, 1),
        }

    def translate(self, text: str, context: list[str] | None = None) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        if self._httpx is None:
            return ""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": build_user(text, context)},
            ],
            "stream": False,
            "options": {"temperature": 0.15, "top_p": 0.9, "num_predict": 320, "repeat_penalty": 1.05},
        }
        t0 = time.perf_counter()
        try:
            r = self._httpx.post(f"{self.url}/api/chat", json=payload, timeout=30.0)
            r.raise_for_status()
            out = (r.json().get("message") or {}).get("content", "").strip()
        except Exception as e:
            log.warning("Ollama gagal: %s", e)
            return ""
        self._stats["calls"] += 1
        self._stats["sec"] += time.perf_counter() - t0
        return clean_output(out, self.settings.target_lang)
