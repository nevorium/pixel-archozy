"""Pemrosesan file rekaman (bukan live) lewat pipeline yang sama.

Dipakai oleh CLI (`python -m server.cli`) dan skrip benchmark.
"""
from __future__ import annotations

import logging
import time
import wave
from pathlib import Path
from typing import Iterator

import numpy as np

from .audio import SAMPLE_RATE, Segmenter, Vad, float32_to_pcm16, resample_linear
from .config import Settings
from .glossary import arabic_prompt, fix_arabic, post_edit, term_hits
from .text import clean_arabic, clean_indonesian

log = logging.getLogger("archozy.batch")


def load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Baca audio apa pun menjadi float32 mono 16 kHz."""
    path = Path(path)
    try:  # faster-whisper membawa PyAV -> dukung mp3/m4a/ogg
        from faster_whisper.audio import decode_audio

        return np.asarray(decode_audio(str(path), sampling_rate=target_sr), dtype=np.float32)
    except Exception:
        pass

    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise RuntimeError("Hanya WAV 16-bit yang didukung tanpa PyAV. Konversi dulu: ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return resample_linear(data, sr, target_sr)


def chunk_wav(path: str | Path, seconds: float = 60.0) -> Iterator[np.ndarray]:
    audio = load_audio(path)
    step = int(seconds * SAMPLE_RATE)
    for i in range(0, max(1, audio.size), step):
        yield audio[i : i + step]


def process_file(
    path: str | Path,
    settings: Settings,
    engine,
    translator=None,
    *,
    progress=print,
) -> list[dict]:
    """Segmentasi + transkripsi (+ terjemahan) satu file audio."""
    audio = load_audio(path)
    total = audio.size / SAMPLE_RATE
    log.info("Audio %s: %.1f detik", Path(path).name, total)

    seg = Segmenter(
        frame_ms=settings.frame_ms,
        end_silence_ms=max(settings.end_silence_ms, 500),
        max_segment_ms=max(settings.max_segment_ms, 15000),
        min_segment_ms=settings.min_segment_ms,
        partial_ms=10**9,  # matikan partial: file diproses sekali jalan
        preroll_ms=settings.preroll_ms,
        vad=Vad(mode=2, frame_ms=settings.frame_ms),
    )
    results: list[dict] = []
    pcm = float32_to_pcm16(audio)
    step = SAMPLE_RATE * 2 // 10  # 100 ms
    events = []
    for i in range(0, len(pcm), step):
        events.extend(seg.push(pcm[i : i + step]))
    events.extend(seg.flush())

    decode_sec = 0.0
    audio_sec = 0.0
    context_tail: list[str] = []
    for n, ev in enumerate([e for e in events if e.kind == "final"], 1):
        prompt = arabic_prompt(" ".join(context_tail[-settings.context_segments :]))
        t0 = time.perf_counter()
        tr = engine.transcribe(ev.audio, partial=False, prompt=prompt, t_start=ev.start)
        decode_sec += time.perf_counter() - t0
        audio_sec += ev.duration
        ar = fix_arabic(clean_arabic(tr.text))
        if not ar:
            continue
        id_text = ""
        if translator is not None:
            id_text = post_edit(clean_indonesian(translator.translate(ar, context_tail[-3:])), settings.target_lang)
        context_tail.append(ar)
        item = {
            "seg": ev.seg_id,
            "t0": round(ev.start, 2),
            "t1": round(ev.end, 2),
            "ar": ar,
            "id": id_text,
            "duration": round(ev.duration, 2),
            "terms": term_hits(ar),
        }
        results.append(item)
        if progress:
            progress(f"[{len(results):3d}] {ev.start:7.1f}s  {ar[:70]}")
            if id_text:
                progress(f"       ↳ {id_text[:90]}")

    rtf = decode_sec / audio_sec if audio_sec else 0.0
    log.info(
        "Selesai: %d kalimat · %.1fs audio · decode %.1fs · RTF %.2f",
        len(results), audio_sec, decode_sec, rtf,
    )
    return results
