"""Orkestrasi sesi live: audio → segmentasi → ASR → terjemah → kirim ke UI."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Awaitable, Callable

from .asr.base import Engine
from .audio import AudioEvent, Segmenter, Vad
from .config import Settings
from .glossary import arabic_prompt, fix_arabic, post_edit, term_hits
from .storage import SessionStore
from .text import clean_arabic, clean_indonesian, normalize_arabic
from .translate import Translator

log = logging.getLogger("archozy.pipeline")

Emit = Callable[[dict], Awaitable[None]]


class LiveSession:
    """Satu sesi live (satu WebSocket / satu mikrofon)."""

    def __init__(
        self,
        engine: Engine,
        translator: Translator,
        settings: Settings,
        emit: Emit,
        store: SessionStore | None = None,
        title: str = "",
    ):
        self.engine = engine
        self.translator = translator
        self.settings = settings
        self.emit = emit
        self.store = store
        self.session_id = store.new_id() if store else None
        self.title = title or f"Kajian {time.strftime('%d/%m %H:%M')}"
        self.created = time.strftime("%Y-%m-%dT%H:%M:%S")

        self.segmenter = Segmenter(
            frame_ms=settings.frame_ms,
            end_silence_ms=settings.end_silence_ms,
            max_segment_ms=settings.max_segment_ms,
            min_segment_ms=settings.min_segment_ms,
            partial_ms=settings.partial_ms,
            preroll_ms=settings.preroll_ms,
            vad=Vad(mode=2, frame_ms=settings.frame_ms),
        )
        self.segments: list[dict] = []
        self.bookmarks: list[dict] = []
        self.notes = ""
        self.audio_seconds = 0.0
        self.started_at = time.time()

        self._finals: list[AudioEvent] = []
        self._pending_partial: AudioEvent | None = None
        self._wake = asyncio.Event()
        self._closing = False
        self._worker: asyncio.Task | None = None
        self._last_text_norm = ""
        self._last_id_text = ""
        self._decode_stats = {"calls": 0, "sec": 0.0, "audio": 0.0}
        self._translate_on = translator.name != "none"
        self.settings_warning = ""

    # ---------------- lifecycle ----------------
    async def start(self) -> None:
        self._worker = asyncio.create_task(self._loop(), name="archozy-decode")
        await self.emit(
            {
                "type": "ready",
                "session_id": self.session_id,
                "title": self.title,
                "engine": self.engine.info(),
                "translator": self.translator.info(),
                "translate": self._translate_on,
                "target": self.settings.target_lang,
                "vad": self.segmenter.vad.name,
                "warning": self.settings_warning,
            }
        )

    async def stop(self) -> dict:
        self._closing = True
        for ev in self.segmenter.flush():
            if ev.kind == "final":
                self._finals.append(ev)
        self._wake.set()
        if self._worker:
            try:
                await asyncio.wait_for(self._worker, timeout=25)
            except asyncio.TimeoutError:
                log.warning("Decode terakhir kelamaan; worker dihentikan paksa")
                self._worker.cancel()
        session = self._snapshot(final=True)
        if self.store and self.segments:
            self.store.save(session)
        return session

    # ---------------- input ----------------
    async def push_pcm(self, data: bytes) -> None:
        if not data or self._closing:
            return
        self.audio_seconds += len(data) / (16000 * 2)
        for ev in self.segmenter.push(data):
            if ev.kind == "partial":
                self._pending_partial = ev
            else:
                self._finals.append(ev)
                self._pending_partial = None
            self._wake.set()

    def bookmark(self, label: str = "") -> dict:
        mark = {
            "t": round(self.audio_seconds, 2),
            "label": label or "Momen penting",
            "ar": self.segments[-1]["ar"] if self.segments else "",
        }
        self.bookmarks.append(mark)
        return mark

    # ---------------- worker ----------------
    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()

            while self._finals:
                ev = self._finals.pop(0)
                try:
                    await self._handle_final(ev)
                except Exception as e:  # jangan sampai worker mati
                    log.exception("Gagal memproses final: %s", e)

            partial = self._pending_partial
            self._pending_partial = None
            if partial is not None:
                try:
                    await self._handle_partial(partial)
                except Exception as e:
                    log.exception("Gagal memproses partial: %s", e)

            if self._closing and not self._finals:
                return

    # ---------------- pemrosesan ----------------
    def _prompt(self) -> str:
        tail = " ".join(s["ar"] for s in self.segments[-self.settings.context_segments :])
        return arabic_prompt(tail)

    async def _decode(self, ev: AudioEvent, partial: bool) -> tuple[str, float]:
        t0 = time.perf_counter()
        tr = await asyncio.to_thread(
            self.engine.transcribe, ev.audio, partial=partial, prompt=self._prompt(), t_start=ev.start
        )
        dt = time.perf_counter() - t0
        self._decode_stats["calls"] += 1
        self._decode_stats["sec"] += dt
        self._decode_stats["audio"] += ev.duration
        return (tr.text or "", dt)

    async def _translate(self, text: str) -> str:
        if not self._translate_on or not text:
            return ""
        ctx = [s["ar"] for s in self.segments[-self.settings.context_segments :]]
        out = await asyncio.to_thread(self.translator.translate, text, ctx)
        return post_edit(clean_indonesian(out), self.settings.target_lang)

    async def _handle_partial(self, ev: AudioEvent) -> None:
        text, dt = await self._decode(ev, partial=True)
        if not text:
            return
        if ev.seg_id + 1 < self.segmenter.current_seg_id:
            return  # sudah basi: kalimat ini selesai saat masih di-decode
        tr = ""
        if self._translate_on and self.settings.translate_partials and self.translator.fast:
            tr = await self._translate(text)
        await self.emit(
            {
                "type": "partial",
                "seg": ev.seg_id,
                "t0": round(ev.start, 2),
                "ar": text,
                "id": tr,
                "latency_ms": round(dt * 1000),
            }
        )

    async def _handle_final(self, ev: AudioEvent) -> None:
        text, dt = await self._decode(ev, partial=False)
        if not text:
            return
        norm = normalize_arabic(text)
        if norm and norm == self._last_text_norm and ev.duration < 1.6:
            return  # pengulangan halusinasi pada audio pendek
        if self._last_text_norm and norm.startswith(self._last_text_norm) and len(norm) - len(self._last_text_norm) < 3 and ev.duration < 1.5:
            return
        self._last_text_norm = norm

        ar = fix_arabic(clean_arabic(text))
        tr = await self._translate(ar)
        self._last_id_text = tr
        seg = {
            "seg": ev.seg_id,
            "t0": round(ev.start, 2),
            "t1": round(ev.end, 2),
            "ar": ar,
            "id": tr,
            "duration": round(ev.duration, 2),
            "terms": term_hits(ar),
            "latency_ms": round(dt * 1000),
        }
        self.segments.append(seg)
        if self.store and self.session_id:
            self.store.save(self._snapshot())
        await self.emit({"type": "final", **seg, "stats": self.stats()})

    # ---------------- util ----------------
    def stats(self) -> dict:
        rtf = self._decode_stats["sec"] / self._decode_stats["audio"] if self._decode_stats["audio"] else 0.0
        return {
            "audio_s": round(self.audio_seconds, 1),
            "segments": len(self.segments),
            "rtf": round(rtf, 3),
            "decode_ms": round(self._decode_stats["sec"] * 1000),
        }

    def _snapshot(self, final: bool = False) -> dict:
        return {
            "id": self.session_id,
            "title": self.title,
            "created": self.created,
            "duration": round(self.audio_seconds, 1),
            "engine": f"{self.engine.name}:{getattr(self.engine, 'model_name', '')}",
            "translator": self.translator.name,
            "target": self.settings.target_lang,
            "segments": self.segments,
            "bookmarks": self.bookmarks,
            "notes": self.notes,
            "final": final,
        }
