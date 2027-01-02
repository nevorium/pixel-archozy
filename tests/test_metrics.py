"""Uji metrik WER/CER yang dipakai untuk memilih model ASR terbaik."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from server.metrics import character_error_rate, tokens, word_error_rate  # noqa: E402


def test_tokens_ignore_harakat_and_orthography():
    """Harakat & varian alif/ya/ta-marbuta tidak boleh dihitung sebagai salah."""
    assert tokens("الحَمْدُ لِلَّهِ") == tokens("الحمد لله")


def test_wer_perfect_match_is_zero():
    r = word_error_rate("الحمد لله رب العالمين", "الحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ")
    assert r.errors == 0
    assert r.rate == 0.0
    assert r.accuracy == 1.0


def test_wer_counts_word_errors():
    ref = "الحمد لله رب العالمين"
    hyp = "الحمد لله رب الناس"          # satu kata salah dari empat
    r = word_error_rate(ref, hyp)
    assert r.total == 4
    assert r.errors == 1
    assert abs(r.rate - 0.25) < 1e-9


def test_wer_missing_and_extra_words():
    assert word_error_rate("كتاب الفقه", "كتاب").errors == 1
    assert word_error_rate("كتاب", "كتاب الفقه").errors == 1


def test_wer_empty_inputs():
    assert word_error_rate("", "").rate == 0.0
    assert word_error_rate("", "كلمة").errors == 1


def test_cer_more_tolerant_than_wer_for_near_miss():
    ref = "المسألة الأولى في الطهارة"
    hyp = "المساله الاولي في الطهاره"     # hanya beda ejaan
    assert character_error_rate(ref, hyp).rate == 0.0
