"""Penerjemah via LLM lokal ber-API OpenAI-compatible (``/v1/chat/completions``).

Kenapa jalur ini? Ini cara paling akurat menjalankan model 7B **lokal** tanpa
mengunci ke satu vendor. Yang kompatibel:

* **llama.cpp server** — ``python -m llama_cpp.server --model model.gguf``
  (lihat ``scripts/serve_llm.py``)
* **vLLM** — ``vllm serve Qwen/Qwen2.5-7B-Instruct``
* **LM Studio** — aktifkan *Local Server* (port 1234)
* **Ollama** — ``http://127.0.0.1:11434`` memakai ``/v1``
* API cloud apa pun yang OpenAI-compatible (opsional, isi ``ARCHOZY_LLM_API_KEY``)

Hasilnya biasanya jauh lebih baik daripada NLLB-600M untuk teks kitab klasik,
karena model besar memahami konteks, mengikuti glossary, dan tidak memotong
kalimat secara mekanis.
"""
from __future__ import annotations

import logging
import time

from ..config import Settings
from . import Translator
from .prompt import build_system, build_user, clean_output, glossary_line

log = logging.getLogger("archozy.translate.llm")

__all__ = ["LlmTranslator"]


def _base(url: str) -> str:
    """Normalisasi base URL → tanpa garis miring & tanpa akhiran ``/v1``."""
    u = (url or "").strip().rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3]
    return u


class LlmTranslator(Translator):
    """Terjemah Arab → Indonesia lewat endpoint chat-completions lokal."""

    name = "llm"
    fast = False  # terlalu berat untuk hipotesis sementara; pakai di segmen final

    def __init__(self, settings: Settings):
        self.settings = settings
        self.base = _base(settings.llm_url)
        self.model = settings.llm_model
        self.api_key = settings.llm_api_key
        self.system = build_system(settings.target_lang, glossary_line())
        self._stats = {"calls": 0, "sec": 0.0}
        try:
            import httpx

            self._httpx = httpx
        except Exception:  # pragma: no cover
            self._httpx = None

    # ---------- koneksi ----------
    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def ping(self) -> bool:
        """True bila server lokal menjawab daftar model."""
        if self._httpx is None:
            return False
        for path in ("/v1/models", "/api/tags"):  # OpenAI-compatible & Ollama
            try:
                r = self._httpx.get(f"{self.base}{path}", headers=self._headers(), timeout=0.8)
                if r.status_code == 200:
                    return True
            except Exception:
                continue
        return False

    def models(self) -> list[str]:
        """Daftar model yang tersedia di server (untuk diagnosa)."""
        if self._httpx is None:
            return []
        try:
            r = self._httpx.get(f"{self.base}/v1/models", headers=self._headers(), timeout=2.0)
            data = r.json()
            return [m.get("id", "") for m in data.get("data", []) if m.get("id")]
        except Exception:
            return []

    def info(self) -> dict:
        avg = self._stats["sec"] / self._stats["calls"] if self._stats["calls"] else 0.0
        return {
            "translator": self.name,
            "model": self.model,
            "url": self.base,
            "ready": self.ping(),
            "fast": self.fast,
            "avg_latency_ms": round(avg * 1000, 1),
        }

    # ---------- terjemah ----------
    def translate(self, text: str, context: list[str] | None = None) -> str:
        text = (text or "").strip()
        if not text or self._httpx is None:
            return ""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": build_user(text, context)},
            ],
            "temperature": self.settings.llm_temperature,
            "max_tokens": self.settings.llm_max_tokens,
            "stream": False,
        }
        t0 = time.perf_counter()
        try:
            r = self._httpx.post(
                f"{self.base}/v1/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=self.settings.llm_timeout,
            )
            r.raise_for_status()
            data = r.json()
            choices = data.get("choices") or []
            raw = (choices[0].get("message") or {}).get("content", "") if choices else ""
        except Exception as e:  # jaringan/model mati → jangan gagalkan transkripsi
            log.warning("LLM lokal gagal (%s): %s", self.base, e)
            return ""
        self._stats["calls"] += 1
        self._stats["sec"] += time.perf_counter() - t0
        return clean_output(raw, self.settings.target_lang)
