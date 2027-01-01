import asyncio
import json

import numpy as np
from fastapi.testclient import TestClient

from server.asr.demo_engine import DemoEngine
from server.config import get_settings
from server.pipeline import LiveSession
from server.storage import SessionStore
from server.translate import NoneTranslator


class FakeVad:
    name = "fake"

    def is_speech(self, frame, samples) -> bool:
        return float(np.sqrt(np.mean(samples**2))) > 0.02


def tone(seconds: float, amp: float = 0.3) -> bytes:
    t = np.arange(int(seconds * 16000)) / 16000
    x = (amp * np.sin(2 * np.pi * 175 * t)).astype(np.float32)
    return (x * 32767).astype(np.int16).tobytes()


def silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(seconds * 16000)


def test_live_session_emits_final(tmp_path):
    events: list[dict] = []

    async def emit(payload: dict) -> None:
        events.append(payload)

    async def run():
        settings = get_settings()
        settings.translate_partials = False
        session = LiveSession(
            engine=DemoEngine(settings),
            translator=NoneTranslator(),
            settings=settings,
            emit=emit,
            store=SessionStore(tmp_path),
            title="Uji pipeline",
        )
        session.segmenter.vad = FakeVad()
        await session.start()
        for chunk in (silence(0.3), tone(1.0), silence(0.6), tone(1.0), silence(0.8)):
            for i in range(0, len(chunk), 3200):
                await session.push_pcm(chunk[i : i + 3200])
                await asyncio.sleep(0.01)
        snap = await session.stop()
        return snap

    snap = asyncio.run(run())

    kinds = [e["type"] for e in events]
    assert kinds[0] == "ready"
    assert "final" in kinds

    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) >= 1
    assert finals[0]["ar"]
    assert snap["segments"], "segmen harus tersimpan"
    # sesi tersimpan ke disk
    store = SessionStore(tmp_path)
    assert store.load(snap["id"]) is not None


def test_websocket_demo_mode():
    from server.main import app

    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"

        ws.send_text(json.dumps({"type": "start", "mode": "demo"}))
        msg = ws.receive_json()
        assert msg["type"] == "ready"
        assert msg["mode"] == "demo"

        # mode demo memutar naskah: setidaknya ada partial dalam beberapa detik
        got_partial = False
        for _ in range(40):
            m = ws.receive_json()
            if m["type"] == "partial":
                got_partial = True
                assert m["ar"]
                break
        assert got_partial
        ws.send_text(json.dumps({"type": "stop"}))
        while True:
            m = ws.receive_json()
            if m["type"] == "stopped":
                break


def test_capabilities_endpoint():
    from server.main import app

    client = TestClient(app)
    r = client.get("/api/capabilities")
    assert r.status_code == 200
    data = r.json()
    assert "asr" in data and "translate" in data
    health = client.get("/api/health").json()
    assert health["ok"] is True


def test_cors_allows_remote_ui():
    from server.main import app

    client = TestClient(app)
    pre = client.options(
        "/api/capabilities",
        headers={
            "Origin": "https://fushawhisper.vercel.app",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "ngrok-skip-browser-warning",
        },
    )
    assert pre.status_code in (200, 204)
    assert pre.headers.get("access-control-allow-origin") == "*"

    got = client.get("/api/health", headers={"Origin": "https://fushawhisper.vercel.app"})
    assert got.headers.get("access-control-allow-origin") == "*"


def test_remote_backend_assets_served():
    from server.main import app

    client = TestClient(app)
    for path in ("/backend.js", "/config.js"):
        r = client.get(path)
        assert r.status_code == 200, path
    assert "ARCHOZY_BACKEND" in client.get("/config.js").text


def test_index_and_static_served():
    from server.main import app

    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert "Archozy" in r.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/worklet.js").status_code == 200
