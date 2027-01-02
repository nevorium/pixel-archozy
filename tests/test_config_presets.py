"""Uji pemilihan preset ASR (auto/kitab) dan pengaruhnya ke segmentasi.

Latar belakang: ``large-v3-turbo`` adalah model distilasi — cepat tetapi kurang
teliti untuk teks klasik. Karena itu preset default sekarang ``auto``:
GPU → ``accurate`` (large-v3 penuh), CPU → ``turbo``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import server.config as config  # noqa: E402
from server.config import ASR_PRESETS, Settings  # noqa: E402


def test_default_preset_is_auto_and_gpu_aware(monkeypatch):
    assert Settings().asr_preset == "auto"

    monkeypatch.setattr(config, "_has_cuda", lambda: True)
    assert Settings().resolved_preset_name() == "accurate"
    assert Settings().preset()["model"] == "large-v3"

    monkeypatch.setattr(config, "_has_cuda", lambda: False)
    assert Settings().resolved_preset_name() == "turbo"
    assert Settings().preset()["model"] == "large-v3-turbo"


def test_kitab_preset_uses_full_model_and_longer_pauses():
    s = Settings(asr_preset="kitab")
    assert s.preset()["model"] == "large-v3"
    assert s.end_silence_ms == 700      # pembaca kitab tidak berhenti 420 ms
    assert s.max_segment_ms == 16000    # satu kalimat panjang tetap utuh
    assert s.preset()["beam_final"] == 5


def test_explicit_values_override_preset():
    s = Settings(asr_preset="kitab", end_silence_ms=1000, max_segment_ms=20000)
    assert (s.end_silence_ms, s.max_segment_ms) == (1000, 20000)


def test_legacy_presets_keep_previous_timing():
    for name in ("turbo", "accurate", "balanced", "fast"):
        s = Settings(asr_preset=name)
        assert s.end_silence_ms == 420
        assert s.max_segment_ms == 12000


def test_unknown_preset_falls_back_to_turbo():
    s = Settings(asr_preset="tidak-ada")
    assert s.resolved_preset_name() == "turbo"


def test_asr_model_override_wins_over_preset():
    """Model hasil fine-tune dipakai lewat ARCHOZY_ASR_MODEL, bukan preset."""
    s = Settings(asr_preset="kitab", asr_model="models/whisper-ar-finetuned")
    assert s.asr_model == "models/whisper-ar-finetuned"
    assert s.preset()["model"] == "large-v3"   # preset tetap nilai default


def test_every_preset_defines_required_keys():
    for name, p in ASR_PRESETS.items():
        assert "model" in p, name
        assert "beam_final" in p, name
        assert "beam_partial" in p, name


def test_llm_translator_settings_defaults():
    s = Settings()
    assert s.llm_url == "http://127.0.0.1:8080"
    assert s.llm_model
    assert s.llm_timeout > 0
    assert s.llm_max_tokens > 0


def test_settings_endpoint_applies_preset_timings():
    """Ganti preset lewat /api/settings harus ikut menggeser timing segmentasi."""
    from fastapi.testclient import TestClient

    from server.main import app
    from server.config import get_settings

    s = get_settings()
    original = s.asr_preset
    client = TestClient(app)
    try:
        r = client.post("/api/settings", json={"asr_preset": "kitab"})
        assert r.status_code == 200
        assert r.json()["settings"]["asr_preset"] == "kitab"
        assert s.end_silence_ms == 700
        assert s.max_segment_ms == 16000

        r = client.post("/api/settings", json={"asr_preset": "turbo"})
        assert s.end_silence_ms == 420
        assert s.max_segment_ms == 12000
    finally:
        client.post("/api/settings", json={"asr_preset": original})
