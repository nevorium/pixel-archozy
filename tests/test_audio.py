import numpy as np
import pytest

from server.audio import SAMPLE_RATE, Segmenter, Vad, float32_to_pcm16, resample_linear


class FakeVad:
    """VAD deterministik untuk test: bunyi keras = bicara."""

    name = "fake"

    def is_speech(self, frame: bytes, samples: np.ndarray) -> bool:
        return float(np.sqrt(np.mean(samples**2))) > 0.02


def burst(seconds: float, freq: float = 180.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def run(segmenter: Segmenter, audio: np.ndarray, step: int = 1600):
    pcm = float32_to_pcm16(audio)
    events = []
    for i in range(0, len(pcm), step * 2):
        events.extend(segmenter.push(pcm[i : i + step * 2]))
    events.extend(segmenter.flush())
    return events


def make(**kw):
    params = dict(frame_ms=30, end_silence_ms=300, max_segment_ms=8000, min_segment_ms=300, partial_ms=600, preroll_ms=180)
    params.update(kw)
    return Segmenter(vad=FakeVad(), **params)


def test_two_utterances_produce_two_finals():
    audio = np.concatenate([silence(0.4), burst(1.0), silence(0.6), burst(1.2), silence(0.6)])
    ev = run(make(), audio)
    finals = [e for e in ev if e.kind == "final"]
    assert len(finals) == 2, [f.kind for f in ev]
    for f in finals:
        assert 0.7 < f.duration < 2.2
        assert f.end > f.start
    assert finals[0].start < finals[1].start


def test_partials_emitted_while_speaking():
    audio = np.concatenate([silence(0.2), burst(3.0), silence(0.5)])
    ev = run(make(partial_ms=600), audio)
    partials = [e for e in ev if e.kind == "partial"]
    assert len(partials) >= 2
    assert all(p.duration > 0.2 for p in partials)


def test_short_noise_is_dropped():
    audio = np.concatenate([silence(0.3), burst(0.12), silence(0.8)])
    ev = run(make(min_segment_ms=450), audio)
    assert [e for e in ev if e.kind == "final"] == []


def test_max_segment_forces_cut():
    audio = np.concatenate([silence(0.2), burst(4.0), silence(0.6)])
    ev = run(make(max_segment_ms=1500), audio)
    finals = [e for e in ev if e.kind == "final"]
    assert len(finals) >= 2
    assert all(f.duration <= 1.7 for f in finals)


def test_resample_linear_length():
    x = np.sin(np.linspace(0, 100, 48000)).astype(np.float32)
    y = resample_linear(x, 48000, 16000)
    assert y.shape[0] == 16000
    assert y.dtype == np.float32


def test_real_vad_available_flag():
    v = Vad(frame_ms=30)
    assert v.name in ("webrtcvad", "energy")
    assert v.frame_bytes() == 960
