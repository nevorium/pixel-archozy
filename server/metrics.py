"""Metrik kualitas transkripsi Arab (WER / CER) — untuk memilih model terbaik.

Dipakai ``scripts/bench_asr.py``: kita bandingkan beberapa model Whisper pada
rekaman yang sama lalu memilih yang paling akurat untuk bacaan kitab.

Kenapa perlu normalisasi dulu? Whisper hampir selalu mengeluarkan teks **tanpa
harakat** dan dalam ejaan imla'i. Kalau dibandingkan mentah-mentah dengan teks
kitab berharakat, WER akan terlihat jauh lebih buruk daripada kenyataannya.
Karena itu perbandingan dilakukan pada teks ternormalisasi (tanpa harakat,
alif/ya/ta-marbuta diseragamkan) — sama seperti praktik paper ASR Arab.
"""
from __future__ import annotations

from dataclasses import dataclass

from .text import normalize_arabic

__all__ = ["WERResult", "word_error_rate", "character_error_rate", "tokens"]


def tokens(text: str) -> list[str]:
    """Pecah teks ternormalisasi menjadi token kata."""
    return [t for t in normalize_arabic(text).split() if t]


def _levenshtein(ref: list[str], hyp: list[str]) -> int:
    """Jarak edit (substitusi/insersi/deletion) antara dua urutan token."""
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i]
        for j, h in enumerate(hyp, start=1):
            cur.append(min(
                prev[j] + 1,          # hapus
                cur[j - 1] + 1,       # sisip
                prev[j - 1] + (r != h),  # ganti
            ))
        prev = cur
    return prev[-1]


@dataclass
class WERResult:
    """Hasil satu perbandingan."""

    errors: int
    total: int

    @property
    def rate(self) -> float:
        return self.errors / self.total if self.total else 0.0

    @property
    def accuracy(self) -> float:
        return max(0.0, 1.0 - self.rate)

    def __str__(self) -> str:  # pragma: no cover - tampilan CLI
        return f"{self.rate * 100:.1f}% ({self.errors}/{self.total})"


def word_error_rate(reference: str, hypothesis: str) -> WERResult:
    """WER pada tingkat kata, setelah normalisasi Arab."""
    ref, hyp = tokens(reference), tokens(hypothesis)
    return WERResult(_levenshtein(ref, hyp), len(ref))


def character_error_rate(reference: str, hypothesis: str) -> WERResult:
    """CER pada tingkat karakter (lebih toleran untuk kata tersambung/terpisah)."""
    ref = list(normalize_arabic(reference).replace(" ", ""))
    hyp = list(normalize_arabic(hypothesis).replace(" ", ""))
    return WERResult(_levenshtein(ref, hyp), len(ref))
