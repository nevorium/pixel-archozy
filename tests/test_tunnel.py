"""Uji helper tunnel ngrok (tanpa jaringan sama sekali).

Fokus: rantai cadangan yang memperbaiki error Colab
``field schemes not found in type config.Endpoint`` — parsing URL dari log CLI
agen, dan urutan fallback CLI → pyngrok → agen versi lama.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import tunnel  # noqa: E402


FAKE_AGENT = """#!/bin/sh
if [ "$1" = "config" ]; then
  echo "Authtoken saved to configuration file"
  exit 0
fi
echo 'lvl=info msg="starting web service" obj=web addr=127.0.0.1:4040'
sleep 0.2
echo 'lvl=info msg="started tunnel" obj=tunnels name=command_line addr=http://localhost:8000 url=https://abcd-1234.ngrok-free.app'
sleep 30
"""


@pytest.fixture()
def fake_agent(tmp_path: Path) -> Path:
    path = tmp_path / "ngrok"
    path.write_text(FAKE_AGENT)
    path.chmod(0o755)
    return path


def test_ngrok_url_pattern():
    assert tunnel.NGROK_URL_RE.search("https://abcd-1234.ngrok-free.app").group(0) == (
        "https://abcd-1234.ngrok-free.app"
    )
    assert tunnel.NGROK_URL_RE.search("url=https://foo.ngrok.io/x").group(0) == "https://foo.ngrok.io"
    assert tunnel.NGROK_URL_RE.search("http://localhost:8000") is None


def test_cli_tunnel_reads_url_from_log(fake_agent: Path):
    t = tunnel._cli_tunnel(str(fake_agent), 8000, "token-palsu", timeout=10)
    try:
        assert t.url == "https://abcd-1234.ngrok-free.app"
        assert t.kind == "cli"
        assert t.public_url == t.url  # kompatibel dengan API pyngrok
    finally:
        t.stop()


def test_open_tunnel_requires_token():
    with pytest.raises(RuntimeError) as err:
        tunnel.open_tunnel(8000, "   ")
    assert "authtoken" in str(err.value).lower()


def test_open_tunnel_falls_back_to_legacy_agent(fake_agent: Path, monkeypatch):
    """CLI & pyngrok gagal (kasus Colab) → tetap dapat URL lewat agen versi lama."""
    monkeypatch.setattr(tunnel, "_ngrok_binary", lambda: str(fake_agent / "tidak-ada"))
    monkeypatch.setattr(
        tunnel,
        "_pyngrok_tunnel",
        lambda port, token: (_ for _ in ()).throw(
            RuntimeError("invalid endpoint configuration: field schemes not found")
        ),
    )
    monkeypatch.setattr(tunnel, "_install_agent", lambda version: str(fake_agent))

    t = tunnel.open_tunnel(8000, "token-palsu")
    try:
        assert t.url.startswith("https://")
        assert t.kind == "cli"
    finally:
        t.stop()


def test_open_tunnel_error_message_has_manual_recipe(monkeypatch):
    monkeypatch.setattr(tunnel, "_ngrok_binary", lambda: (_ for _ in ()).throw(RuntimeError("rusak")))
    monkeypatch.setattr(
        tunnel, "_pyngrok_tunnel", lambda port, token: (_ for _ in ()).throw(RuntimeError("schemes"))
    )
    monkeypatch.setattr(
        tunnel, "_install_agent", lambda version: (_ for _ in ()).throw(RuntimeError("unduhan gagal"))
    )
    with pytest.raises(RuntimeError) as err:
        tunnel.open_tunnel(8000, "token-palsu")
    msg = str(err.value)
    assert "schemes" in msg
    assert "ngrok http" in msg  # petunjuk manual ikut dicetak
