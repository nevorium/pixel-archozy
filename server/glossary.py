"""Glossary kajian kitab: koreksi istilah + prompt konteks untuk ASR.

Dua fungsi penting:
1. :func:`arabic_prompt` — daftar istilah Arab yang dijadikan ``initial_prompt``
   Whisper. Ini pendongkrak akurasi paling murah: model jadi "tahu" kosakata
   yang dipakai di kajian (fikih/hadis/tasawuf) sehingga nama istilah tidak
   salah dengar.
2. :func:`post_edit` — rapikan hasil terjemahan (ejaan KBBI: hadits→hadis,
   sholat→salat, dst.) tanpa mengubah makna.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from .text import normalize_arabic

_PATH = Path(__file__).parent / "data" / "glossary.json"


@lru_cache(maxsize=1)
def load_glossary() -> dict:
    try:
        return json.loads(_PATH.read_text("utf-8"))
    except Exception:
        return {"terms": [], "indonesian_fixups": [], "prompt_terms": [], "arabic_fixups": []}


def arabic_prompt(extra_text: str = "") -> str:
    """Konteks untuk ``initial_prompt`` Whisper: ekor transkrip sebelumnya.

    Catatan: daftar istilah **tidak** dimasukkan di sini karena sudah dikirim
    lewat parameter ``hotwords`` (lihat :func:`arabic_hotwords`). Keduanya
    berbagi anggaran prompt yang sama, jadi menduplikasi hanya membuang ruang.
    """
    return (extra_text or "").strip()[-220:]


def arabic_hotwords() -> str:
    """Daftar istilah untuk fitur ``hotwords`` faster-whisper.

    Berbeda dari ``initial_prompt`` (konteks di awal), hotwords membiaskan
    decoding *setiap* langkah — hasilnya lebih tahan pada istilah langka.
    """
    g = load_glossary()
    terms = [t.strip() for t in g.get("prompt_terms", []) if t and t.strip()]
    # dibatasi: prompt Whisper hanya ~224 token untuk konteks tambahan
    return ", ".join(terms[:24])


def fix_arabic(text: str) -> str:
    """Perbaikan pola Arab yang sering salah di ASR (mis. wasallam terpisah)."""
    g = load_glossary()
    out = text or ""
    for pat, rep in g.get("arabic_fixups", []):
        out = out.replace(pat, rep)
    return out


def post_edit(text: str, target_lang: str = "id") -> str:
    """Rapikan ejaan hasil terjemahan sesuai kaidah bahasa target."""
    if not text:
        return text
    g = load_glossary()
    out = text
    if target_lang.startswith("id"):
        for a, b in g.get("indonesian_fixups", []):
            out = re.sub(rf"(?<![\w-]){re.escape(a)}(?![\w-])", b, out, flags=re.IGNORECASE)
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r"[,;:]+$", ".", out.strip())
    if out and out[0].islower() and not out.startswith(("dan ", "atau ")):
        out = out[0].upper() + out[1:]
    return out


def term_hits(arabic_text: str, limit: int = 6) -> list[str]:
    """Istilah glossary yang muncul di teks Arab (untuk badge/penanda di UI)."""
    g = load_glossary()
    norm = normalize_arabic(arabic_text)
    hits: list[str] = []
    for t in g.get("terms", []):
        ar = normalize_arabic(t.get("ar", ""))
        if ar and ar in norm and t.get("id"):
            hits.append(t["id"])
        if len(hits) >= limit:
            break
    return hits


def render_glossary_md(terms: Iterable[dict] | None = None) -> str:
    g = load_glossary()
    terms = list(terms or g.get("terms", []))
    lines = ["| Arab | Indonesia |", "| --- | --- |"]
    lines += [f"| {t.get('ar','')} | {t.get('id','')} |" for t in terms]
    return "\n".join(lines)
