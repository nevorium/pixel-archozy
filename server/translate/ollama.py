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
from ..glossary import load_glossary, post_edit
from . import Translator

log = logging.getLogger("archozy.translate.ollama")

LANG_NAME = {"id": "Indonesia", "en": "Inggris", "ms": "Melayu"}

SYSTEM = """Kamu adalah penerjemah ahli bahasa Arab untuk kajian kitab klasik (fikih, hadis, tafsir, tauhid) di Indonesia.

Aturan:
1. Terjemahkan teks Arab menjadi {lang} yang mengalir, natural, dan setia pada makna.
2. Pertahankan istilah keagamaan memakai ejaan Indonesia baku: hadis, sanad, matan, isnad, sahih, hasan, daif, fikih, tauhid, akidah, salat, wudu, zakat, haji, sunah.
3. Jangan menambah penjelasan, tafsir, atau catatan apa pun. Hanya terjemahan.
4. Kalimat bisa terpotong karena berasal dari transkripsi langsung; teruskan maknanya secara wajar.
5. Jangan menerjemahkan nama diri yang sudah lazim dalam bahasa Arab (Allah, Jibril, Abdullah, Muhammad).
6. Jika teks tidak mengandung bahasa Arab yang bermakna, balas dengan satu kata: KOSONG.

Istilah penting:
{glossary}
"""


class OllamaTranslator(Translator):
    name = "ollama"
    fast = False  # hipotesis sementara cukup diterjemahkan di final saja (bisa diubah)

    def __init__(self, settings: Settings):
        self.settings = settings
        self.url = settings.ollama_url.rstrip("/")
        self.model = settings.ollama_model
        self.lang = LANG_NAME.get(settings.target_lang, "Indonesia")
        g = load_glossary()
        terms = g.get("terms", [])[:40]
        self.glossary = "; ".join(f"{t['ar']}={t['id']}" for t in terms if t.get("id"))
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
        system = SYSTEM.format(lang=self.lang, glossary=self.glossary)
        user = text
        if context:
            ctx = "\n".join(c.strip() for c in context if c and c.strip())[-500:]
            if ctx:
                user = f"[Konteks sebelumnya]\n{ctx}\n\n[Terjemahkan ini]\n{text}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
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
        if out.upper().startswith("KOSONG"):
            return ""
        for prefix in ("Terjemahan:", "**Terjemahan:**", "```"):
            if out.startswith(prefix):
                out = out[len(prefix):].strip()
        out = out.strip().strip("`").strip()
        return post_edit(out, self.settings.target_lang)
