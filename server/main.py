"""Server Archozy: HTTP API + WebSocket audio streaming."""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from . import config
from .asr import capabilities as asr_capabilities
from .asr import create_engine
from .config import WEB_DIR, get_settings
from .demo import DemoPlayer
from .glossary import load_glossary, render_glossary_md
from .pipeline import LiveSession
from .storage import SessionStore
from .translate import create_translator, translator_capabilities

logging.basicConfig(
    level=getattr(logging, (config.get_settings().log_level or "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
log = logging.getLogger("archozy.main")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    log.info("Archozy start · data=%s · model=%s", _settings.data_dir, _settings.models_dir)
    _warmup_async()
    yield
    log.info("Archozy berhenti")


app = FastAPI(
    title="Archozy",
    description="Transkrip & terjemah kajian kitab real-time, lokal",
    version="1.0.0",
    lifespan=lifespan,
)

# UI boleh di-host terpisah (mis. Vercel) dan memanggil server ini via ngrok/domain
# sendiri. Karena itu API dibuka lintas-origin. Tidak ada kredensial yang dikirim,
# jadi `allow_credentials` tetap False (syarat pemakaian wildcard "*").
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
    max_age=600,
)

_settings = get_settings()
_store = SessionStore(_settings.data_dir)

_runtime_lock = threading.Lock()
_runtime: dict = {"engine": None, "translator": None, "warm": False, "error": None}
_active_sessions = 0


def _ensure_runtime() -> tuple:
    """Siapkan mesin ASR + penerjemah (sekali, dipakai bersama semua sesi)."""
    with _runtime_lock:
        if _runtime["engine"] is None:
            engine = create_engine(_settings)
            try:
                engine.load()
                _runtime["error"] = None
            except Exception as e:  # model gagal diunduh/dimuat -> jangan matikan server
                log.exception("Gagal memuat mesin ASR: %s", e)
                _runtime["error"] = str(e)
                if engine.name != "demo":
                    from .asr.demo_engine import DemoEngine

                    log.warning("Beralih ke mode demo agar UI tetap bisa dipakai.")
                    engine = DemoEngine(_settings)
                    engine.load()
            _runtime["engine"] = engine
        if _runtime["translator"] is None:
            try:
                _runtime["translator"] = create_translator(_settings)
            except Exception as e:
                log.exception("Gagal memuat penerjemah: %s", e)
                from .translate import NoneTranslator

                _runtime["translator"] = NoneTranslator()
        _runtime["warm"] = True
        return _runtime["engine"], _runtime["translator"]


def _warmup_async() -> None:
    def run():
        try:
            _ensure_runtime()
            log.info("Runtime siap: %s", _runtime["engine"].info())
        except Exception as e:  # pragma: no cover
            log.exception("Warmup gagal: %s", e)

    threading.Thread(target=run, name="archozy-warmup", daemon=True).start()


# ------------------------- info & konfigurasi -------------------------
@app.get("/api/health")
async def health() -> dict:
    engine = _runtime["engine"]
    tr = _runtime["translator"]
    return {
        "ok": True,
        "warm": _runtime["warm"],
        "error": _runtime["error"],
        "engine": engine.info() if engine else None,
        "translator": tr.info() if tr else None,
        "sessions_active": _active_sessions,
        "uptime_s": round(time.time() - STARTED_AT, 1),
        "ws": "/ws",
        "cors": "*",
    }


@app.get("/api/capabilities")
async def api_capabilities() -> dict:
    s = get_settings()
    return {
        "asr": asr_capabilities(s),
        "translate": translator_capabilities(s),
        "settings": {
            "asr_preset": s.asr_preset,
            "asr_presets": list(config.ASR_PRESETS.keys()),
            "asr_engine": s.asr_engine,
            "device": s.device,
            "language": s.language,
            "target_lang": s.target_lang,
            "translator": s.translator,
            "translate_partials": s.translate_partials,
            "ollama_model": s.ollama_model,
            "end_silence_ms": s.end_silence_ms,
            "partial_ms": s.partial_ms,
        },
        "runtime": {
            "engine": _runtime["engine"].info() if _runtime["engine"] else None,
            "translator": _runtime["translator"].info() if _runtime["translator"] else None,
        },
    }


@app.post("/api/settings")
async def api_settings(payload: dict) -> dict:
    """Ubah pengaturan runtime; berlaku pada sesi berikutnya."""
    allowed = {
        "asr_preset": str,
        "target_lang": str,
        "translator": str,
        "ollama_model": str,
        "llm_url": str,
        "llm_model": str,
        "language": str,
        "end_silence_ms": int,
        "max_segment_ms": int,
        "partial_ms": int,
        "translate_partials": bool,
    }
    changed = {}
    for k, typ in allowed.items():
        if k in payload:
            v = payload[k]
            if typ is bool:
                v = bool(v) if not isinstance(v, str) else v.lower() in ("1", "true", "yes", "on")
            elif typ is int:
                v = int(v)
            else:
                v = str(v)
            setattr(_settings, k, v)
            changed[k] = v
    if "asr_preset" in changed:
        # Preset menentukan model + timing segmentasi (mis. kitab: 700 ms).
        # Nilai yang tidak dikirim eksplisit ikut preset baru.
        preset = _settings.preset()
        if "end_silence_ms" not in changed:
            _settings.end_silence_ms = int(
                preset.get("end_silence_ms", config.DEFAULT_END_SILENCE_MS)
            )
        if "max_segment_ms" not in changed:
            _settings.max_segment_ms = int(
                preset.get("max_segment_ms", config.DEFAULT_MAX_SEGMENT_MS)
            )
    if "asr_preset" in changed or "language" in changed:
        with _runtime_lock:
            _runtime["engine"] = None
            _runtime["translator"] = None
            _runtime["warm"] = False
        _warmup_async()
    if ("translator" in changed or "target_lang" in changed
            or "ollama_model" in changed or "llm_url" in changed or "llm_model" in changed):
        with _runtime_lock:
            _runtime["translator"] = None
        _warmup_async()
    return {"ok": True, "changed": changed, "settings": (await api_capabilities())["settings"]}


@app.get("/api/glossary", response_model=None)
async def api_glossary(fmt: str = "json"):
    g = load_glossary()
    if fmt == "md":
        return PlainTextResponse(render_glossary_md(g.get("terms", [])))
    return g


STARTED_AT = time.time()


# ------------------------- arsip sesi -------------------------
@app.get("/api/sessions")
async def api_sessions(q: str = "") -> dict:
    items = _store.list()
    if q:
        ql = q.lower()
        items = [i for i in items if ql in (i["title"] or "").lower() or ql in (i["preview"] or "").lower()]
    return {"sessions": items}


@app.get("/api/sessions/{sid}")
async def api_session(sid: str) -> dict:
    s = _store.load(sid)
    if not s:
        raise HTTPException(404, "Sesi tidak ditemukan")
    return s


@app.patch("/api/sessions/{sid}")
async def api_session_patch(sid: str, payload: dict) -> dict:
    s = _store.load(sid)
    if not s:
        raise HTTPException(404, "Sesi tidak ditemukan")
    if "title" in payload:
        s["title"] = str(payload["title"])[:200]
    if "notes" in payload:
        s["notes"] = str(payload["notes"])[:20000]
    return _store.save(s)


@app.delete("/api/sessions/{sid}")
async def api_session_delete(sid: str) -> dict:
    ok = _store.delete(sid)
    if not ok:
        raise HTTPException(404, "Sesi tidak ditemukan")
    return {"ok": True}


@app.get("/api/sessions/{sid}/export")
async def api_session_export(sid: str, fmt: str = "md", download: int = 1):
    s = _store.load(sid)
    if not s:
        raise HTTPException(404, "Sesi tidak ditemukan")
    content, ctype = _store.export(s, fmt)
    headers = {}
    if download:
        ext = {"md": "md", "txt": "txt", "srt": "srt", "json": "json"}.get(fmt, "md")
        safe = "".join(c for c in (s.get("title") or "kajian") if c.isalnum() or c in " -_").strip().replace(" ", "-")
        headers["Content-Disposition"] = f'attachment; filename="{safe or "kajian"}.{ext}"'
    return Response(content=content, media_type=f"{ctype}; charset=utf-8", headers=headers)


# ------------------------- websocket live -------------------------
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    global _active_sessions
    await ws.accept()
    session: LiveSession | None = None
    demo: DemoPlayer | None = None
    demo_task: asyncio.Task | None = None
    lock = asyncio.Lock()

    async def emit(payload: dict) -> None:
        async with lock:
            try:
                await ws.send_json(payload)
            except Exception:
                pass

    await emit({"type": "hello", "server": "archozy", "version": app.version, "mode": "idle"})
    _active_sessions += 1
    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                if session is not None:
                    await session.push_pcm(message["bytes"])
                continue

            raw = message.get("text")
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except Exception:
                await emit({"type": "error", "msg": "Pesan bukan JSON valid"})
                continue
            kind = msg.get("type")

            if kind == "ping":
                await emit({"type": "pong", "t": time.time()})
                continue

            if kind == "start":
                if session is not None:
                    await emit({"type": "error", "msg": "Sesi sudah berjalan"})
                    continue
                engine, translator = await asyncio.to_thread(_ensure_runtime)
                if msg.get("translate") is False:
                    from .translate import NoneTranslator

                    translator = NoneTranslator()
                mode = msg.get("mode", "mic")
                # klien boleh minta mode demo eksplisit (naskah contoh, tanpa mikrofon)
                if mode == "demo":
                    demo = DemoPlayer(emit, loop=True)
                    demo_task = asyncio.create_task(demo.run())
                    await emit(
                        {
                            "type": "ready",
                            "mode": "demo",
                            "session_id": None,
                            "title": "Demo kajian",
                            "engine": engine.info(),
                            "translator": translator.info(),
                            "translate": translator.name != "none",
                            "target": _settings.target_lang,
                            "vad": "demo",
                        }
                    )
                    continue
                session = LiveSession(
                    engine=engine,
                    translator=translator,
                    settings=_settings,
                    emit=emit,
                    store=_store,
                    title=str(msg.get("title") or "")[:200],
                )
                if _runtime.get("error"):
                    session.settings_warning = f"Model ASR gagal dimuat: {_runtime['error'][:200]}"
                await session.start()
                continue

            if kind == "bookmark":
                if session is not None:
                    mark = session.bookmark(str(msg.get("label") or ""))
                    await emit({"type": "bookmark", **mark})
                continue

            if kind == "stop":
                if demo is not None:
                    demo.stop()
                    if demo_task:
                        demo_task.cancel()
                    demo, demo_task = None, None
                    await emit({"type": "stopped", "session_id": None, "duration": 0})
                    continue
                if session is not None:
                    snap = await session.stop()
                    session = None
                    await emit(
                        {
                            "type": "saved",
                            "session_id": snap["id"],
                            "segments": len(snap["segments"]),
                            "duration": snap["duration"],
                        }
                    )
                    await emit({"type": "stopped", "session_id": snap["id"], "duration": snap["duration"]})
                continue

            await emit({"type": "error", "msg": f"Perintah tidak dikenal: {kind}"})

    except WebSocketDisconnect:
        pass
    except Exception as e:  # pragma: no cover
        log.exception("WebSocket error: %s", e)
        await emit({"type": "error", "msg": str(e)})
    finally:
        _active_sessions = max(0, _active_sessions - 1)
        if demo is not None:
            demo.stop()
        if demo_task:
            demo_task.cancel()
        if session is not None:
            try:
                await session.stop()
            except Exception:
                pass


# ------------------------- web -------------------------
@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
