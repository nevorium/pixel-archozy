"""Prompt & pembersihan keluaran untuk penerjemah berbasis LLM lokal.

Dipakai bersama oleh ``ollama.py`` (API Ollama) dan ``openai_compat.py``
(llama.cpp server / vLLM / LM Studio / Ollama ``/v1``), supaya kualitas
terjemahan tidak berbeda hanya karena beda jalur API.
"""
from __future__ import annotations

import re

from ..glossary import load_glossary, post_edit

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

_PREFIXES = ("Terjemahan:", "**Terjemahan:**", "```")


def glossary_line(limit: int = 40) -> str:
    """Ringkas glossary kajian menjadi ``ar=id`` dipisah titik-koma."""
    g = load_glossary()
    terms = g.get("terms", [])[:limit]
    return "; ".join(f"{t['ar']}={t['id']}" for t in terms if t.get("id"))


def build_system(target_lang: str, glossary: str) -> str:
    return SYSTEM.format(lang=LANG_NAME.get(target_lang, "Indonesia"), glossary=glossary)


def build_user(text: str, context: list[str] | None = None, budget: int = 500) -> str:
    """Susun pesan pengguna: konteks beberapa kalimat sebelumnya + teks target."""
    text = (text or "").strip()
    if not context:
        return text
    ctx = "\n".join(c.strip() for c in context if c and c.strip())[-budget:]
    if not ctx:
        return text
    return f"[Konteks sebelumnya]\n{ctx}\n\n[Terjemahkan ini]\n{text}"


def clean_output(raw: str, target_lang: str) -> str:
    """Buang pembungkus/prefiks yang kadang ditambahkan model, terapkan post-edit."""
    out = (raw or "").strip()
    if out.upper().startswith("KOSONG"):
        return ""
    for prefix in _PREFIXES:
        if out.startswith(prefix):
            out = out[len(prefix):].strip()
    out = out.strip().strip("`").strip()
    # buang baris pembuka basa-basi khas model chat
    out = re.sub(r"^(tentu|baik|berikut)[^:]{0,60}:\s*", "", out, flags=re.IGNORECASE)
    return post_edit(out, target_lang)
