#!/usr/bin/env python3
"""Jalankan Archozy + tunnel ngrok dalam satu perintah (untuk laptop sendiri).

Pakai:
    export NGROK_AUTHTOKEN=xxxxxxxx        # sekali saja, dari dashboard ngrok
    python scripts/serve_ngrok.py

    # atau langsung:
    NGROK_AUTHTOKEN=xxx python scripts/serve_ngrok.py --preset accurate --translator nllb

Skrip ini mencetak dua alamat:
  1. URL ngrok          -> buka langsung (UI + server jadi satu)
  2. URL Vercel+backend -> UI Vercel yang diarahkan ke server ini

Catatan: audio tetap diproses di mesinmu; ngrok hanya jembatan akses dari
browser mana pun (mis. HP saat di majelis). Matikan dengan Ctrl+C.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def wait_health(port: int, timeout: float = 240.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=3) as r:
                if b'"warm":true' in r.read():
                    return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Archozy + tunnel ngrok")
    ap.add_argument("--port", type=int, default=int(os.environ.get("ARCHOZY_PORT", "8000")))
    ap.add_argument("--preset", choices=["turbo", "accurate", "balanced", "fast"])
    ap.add_argument("--translator", choices=["auto", "nllb", "ollama", "none"])
    ap.add_argument("--vercel", default="https://fushawhisper.vercel.app",
                    help="domain UI Vercel yang mau diarahkan (kosongkan untuk melewati)")
    args = ap.parse_args()

    token = os.environ.get("NGROK_AUTHTOKEN", "").strip()
    if not token:
        print("! NGROK_AUTHTOKEN belum diset.\n"
              "  Ambil gratis di https://dashboard.ngrok.com/get-started/your-authtoken lalu:\n"
              "    export NGROK_AUTHTOKEN=xxxxxxxx\n", file=sys.stderr)
        return 2

    try:
        from scripts.tunnel import close_all, open_tunnel
    except Exception:
        from tunnel import close_all, open_tunnel  # dijalankan dari folder scripts/

    try:
        import pyngrok  # noqa: F401
    except Exception:
        print("! pyngrok belum terpasang:  pip install -r requirements-tunnel.txt", file=sys.stderr)
        return 2

    env = os.environ.copy()
    if args.preset:
        env["ARCHOZY_ASR_PRESET"] = args.preset
    if args.translator:
        env["ARCHOZY_TRANSLATOR"] = args.translator

    print(f"▸ mulai server di port {args.port} …")
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.main:app", "--host", "127.0.0.1", "--port", str(args.port)],
        cwd=str(ROOT),
        env=env,
    )

    def shutdown(*_a):
        print("\n▸ berhenti…")
        try:
            close_all()
        except Exception:
            pass
        server.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    if not wait_health(args.port):
        print("! Server belum lapor siap (model mungkin masih diunduh). Tunnel tetap dibuka.", file=sys.stderr)

    try:
        close_all()  # bersihkan tunnel lama
    except Exception:
        pass
    try:
        tunnel = open_tunnel(args.port, token)
    except RuntimeError as exc:
        print(f"! gagal membuka tunnel:\n{exc}", file=sys.stderr)
        server.terminate()
        return 3
    url = tunnel.url

    print("\n" + "=" * 74)
    print("URL aplikasi      :", url)
    if args.vercel:
        print("UI Vercel + server:", f"{args.vercel}/?backend={url}")
    print("=" * 74)
    print("Buka di browser, izinkan mikrofon, tekan Mulai. Ctrl+C untuk berhenti.\n")

    try:
        server.wait()
    except KeyboardInterrupt:
        shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
