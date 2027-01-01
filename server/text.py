"""Utilitas teks Arab/Indonesia untuk hasil ASR & terjemahan."""

from __future__ import annotations

import re
import unicodedata

# Harakat + tanda baca Arab (untuk pencocokan/glossary, bukan untuk ditampilkan)
_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]")
_ARABIC_CHAR = re.compile(r"[\u0600-\u06FF]")
_SPACES = re.compile(r"[ \t\u00A0]+")
# "kata" yang berulang terus-menerus (halusinasi Whisper pada audio hening)
_LOOP = re.compile(r"(\b[\w\u0600-\u06FF]{2,}\b(?:\s+\b[\w\u0600-\u06FF]{1,}\b){0,4})(?:\s+\1){2,}")


def strip_tashkeel(text: str) -> str:
    return _TASHKEEL.sub("", text or "")


def normalize_arabic(text: str) -> str:
    """Normalisasi ringan untuk perbandingan & de-duplikasi."""
    t = unicodedata.normalize("NFKC", text or "")
    t = strip_tashkeel(t)
    t = (t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
          .replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي"))
    t = re.sub(r"[\u0640]", "", t)  # tatweel
    t = re.sub(r"[^\w\s\u0600-\u06FF]", " ", t)
    return _SPACES.sub(" ", t).strip()


def has_arabic(text: str) -> bool:
    return bool(_ARABIC_CHAR.search(text or ""))


def collapse_loops(text: str) -> str:
    """Buang pengulangan frasa yang khas halusinasi Whisper."""
    prev = None
    out = text
    while prev != out:
        prev = out
        out = _LOOP.sub(r"\1", out)
    return out


def clean_arabic(text: str) -> str:
    """Rapikan output ASR Arab: buang loop, spasi ganda, tanda baca aneh."""
    t = (text or "").strip()
    t = collapse_loops(t)
    t = t.replace("،,", "،").replace(".,", ".")
    t = re.sub(r"^[\s\-–—:،.]+", "", t)
    t = _SPACES.sub(" ", t).strip()
    t = re.sub(r"([،.؟!])\1+", r"\1", t)
    return t


def clean_indonesian(text: str) -> str:
    t = (text or "").strip()
    t = collapse_loops(t)
    t = _SPACES.sub(" ", t).strip()
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    return t


def is_garbage(text: str, min_chars: int = 2) -> bool:
    """True kalau hasil ASR tidak layak ditampilkan (kosong / bukan Arab / simbol)."""
    if not text:
        return True
    if not has_arabic(text):
        return True
    stripped = re.sub(r"[^\w\u0600-\u06FF]+", "", text)
    return len(stripped) < min_chars


def srt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:
        s, ms = s + 1, 0
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def clock(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
