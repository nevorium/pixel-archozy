"""Uji lapisan pembungkus faster-whisper tanpa mengunduh model.

Kita mengganti ``WhisperModel`` dengan tiruan, sehingga yang diuji adalah
logika Archozy: kwargs yang dikirim, pembersihan teks, dan penolakan hasil
sampah — bukan akurasi modelnya.
"""
import numpy as np
import pytest

fw = pytest.importorskip("faster_whisper")

from server.asr.faster_whisper_engine import FasterWhisperEngine  # noqa: E402
from server.config import Settings  # noqa: E402


class FakeSeg:
    def __init__(self, text, logprob=-0.2, no_speech=0.01):
        self.text = text
        self.avg_logprob = logprob
        self.no_speech_prob = no_speech


class FakeModel:
    instances = []

    def __init__(self, *a, **kw):
        self.init_kwargs = kw
        self.last_kwargs = None
        FakeModel.instances.append(self)

    def transcribe(self, audio, **kw):
        self.last_kwargs = kw
        return iter(FakeModel.next_segments), (None, None)


def engine(monkeypatch, segments, **overrides):
    monkeypatch.setattr(fw, "WhisperModel", FakeModel)
    FakeModel.next_segments = segments
    s = Settings()
    s.device = "cpu"
    s.compute_type = "int8"
    for k, v in overrides.items():
        setattr(s, k, v)
    return FasterWhisperEngine(s)


def audio(seconds=2.0):
    t = np.arange(int(16000 * seconds)) / 16000
    return (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


def test_final_uses_beam_and_hotwords(monkeypatch):
    e = engine(monkeypatch, [FakeSeg(" الحمد لله رب العالمين")])
    tr = e.transcribe(audio(), partial=False, prompt="حديث")
    assert tr.text == "الحمد لله رب العالمين"
    kw = FakeModel.instances[-1].last_kwargs
    assert kw["language"] == "ar"
    assert kw["beam_size"] == 5            # preset turbo -> final beam 5
    assert kw["initial_prompt"] == "حديث"
    assert kw["without_timestamps"] is True
    if "hotwords" in kw:                   # hanya versi faster-whisper baru
        assert "حديث" in kw["hotwords"] or "فقه" in kw["hotwords"]


def test_partial_uses_greedy(monkeypatch):
    e = engine(monkeypatch, [FakeSeg("الحديث")])
    e.transcribe(audio(1.0), partial=True)
    kw = FakeModel.instances[-1].last_kwargs
    assert kw["beam_size"] == 1


def test_non_arabic_output_is_rejected(monkeypatch):
    e = engine(monkeypatch, [FakeSeg(" Thanks for watching!")])
    assert e.transcribe(audio(), partial=False).text == ""


def test_short_audio_skipped_without_loading(monkeypatch):
    e = engine(monkeypatch, [FakeSeg("الحديث")])
    assert e.transcribe(np.zeros(800, dtype=np.float32)).text == ""
    assert e._model is None                 # model tidak perlu dimuat


def test_repeated_hallucination_is_collapsed(monkeypatch):
    e = engine(monkeypatch, [FakeSeg(" الحديث صحيح الحديث صحيح الحديث صحيح")])
    assert e.transcribe(audio(), partial=False).text == "الحديث صحيح"


def test_rtf_is_tracked(monkeypatch):
    e = engine(monkeypatch, [FakeSeg("الحديث")])
    e.transcribe(audio(2.0))
    assert e.info()["rtf"] >= 0.0
    assert e.info()["ready"] is True
