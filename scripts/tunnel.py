#!/usr/bin/env python3
"""Buka tunnel ngrok untuk server Archozy — tahan terhadap bentrok versi agen.

Kenapa tidak langsung ``pyngrok.ngrok.connect()`` saja?

pyngrok membuat tunnel lewat API lokal agen ngrok dengan menyertakan field
``schemes`` (mis. ``schemes: ["https"]`` untuk ``bind_tls=True``). Sejak agen
ngrok 3.3x, struktur *endpoint configuration* berubah dan field ``schemes``
sudah tidak dikenal, sehingga agen menolak dengan:

    PyngrokNgrokHTTPError: ngrok client exception, API returned 400:
    {"error_code":103,...,"msg":"invalid endpoint configuration",
     "details":{"err":"yaml: unmarshal errors:\\n line 1: field schemes not
     found in type config.Endpoint"}}

Karena itu :func:`open_tunnel` mencoba beberapa jalur berurutan:

1. **CLI agen langsung** — ``ngrok http <port>`` (jalur resmi yang selalu
   diperbaiki ngrok sendiri, tidak memakai field ``schemes``).
2. **pyngrok** — ``ngrok.connect(port, "http")`` tanpa ``bind_tls``.
3. **Agen versi lama** — unduh ulang agen yang masih menerima ``schemes``
   (default ``3.19.1``, ubah lewat env ``ARCHOZY_NGROK_VERSION``) lalu ulangi
   jalur CLI.

Semua jalur mengembalikan :class:`Tunnel` dengan atribut ``url``.
"""

from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
import time

__all__ = ["Tunnel", "open_tunnel", "close_all", "NGROK_URL_RE"]

#: Pola URL publik ngrok (gratis: ``https://abcd-1234.ngrok-free.app``).
NGROK_URL_RE = re.compile(
    r"https://[A-Za-z0-9][A-Za-z0-9._-]*\.ngrok(?:-free)?\.(?:app|dev|io|com)"
)

#: Versi agen yang masih kompatibel dengan ``schemes`` (jalur cadangan terakhir).
LEGACY_AGENT_VERSION = os.environ.get("ARCHOZY_NGROK_VERSION", "3.19.1")

_ACTIVE: list["Tunnel"] = []


class Tunnel:
    """Tunnel yang sudah terbuka.

    ``url`` selalu berupa HTTPS. ``stop()`` menutup tunnel; aman dipanggil
    berkali-kali.
    """

    def __init__(self, url: str, kind: str, handle=None, proc: subprocess.Popen | None = None):
        self.url = url
        self.kind = kind
        self.handle = handle
        self.proc = proc
        self._closed = False

    # --- kompatibilitas dengan API pyngrok (tunnel.public_url) ---
    @property
    def public_url(self) -> str:
        return self.url

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        if self.handle is not None:
            try:
                from pyngrok import ngrok as _ngrok

                _ngrok.disconnect(self.handle.public_url)
            except Exception:
                pass

    def __repr__(self) -> str:  # pragma: no cover - hanya untuk log
        return f"<Tunnel {self.url} via {self.kind}>"


# --------------------------------------------------------------------------- #
# pembantu
# --------------------------------------------------------------------------- #
def _log(msg: str) -> None:
    print(f"▸ {msg}", flush=True)


def _is_exec(path) -> bool:
    """True bila ``path`` menunjuk berkas yang bisa dijalankan."""
    return bool(path) and os.path.isfile(str(path)) and os.access(str(path), os.X_OK)


def _ngrok_binary() -> str:
    """Lokasi binary ``ngrok`` versi default pyngrok (diunduh bila belum ada).

    API pyngrok berubah antar versi (7.x/8.x vs 9.x), jadi beberapa bentuk
    pemanggilan dicoba satu per satu.
    """
    from pyngrok import conf, installer

    cfg = conf.get_default()
    path = str(getattr(cfg, "ngrok_path", "") or "")
    if _is_exec(path):
        return path

    attempts = (
        lambda: installer.get_ngrok_bin(),  # pyngrok >= 8
        lambda: installer.get_ngrok_bin(cfg),  # pyngrok 7.x
        lambda: installer.install_ngrok(path, ngrok_version=getattr(cfg, "ngrok_version", None)),
        lambda: installer.install_ngrok(path),
    )
    last_error: Exception | None = None
    for attempt in attempts:
        try:
            out = attempt()
        except TypeError:
            continue
        except Exception as exc:  # unduhan gagal (mis. tanpa internet)
            raise RuntimeError(f"gagal menyiapkan binary ngrok: {exc}") from exc
        for candidate in (out, path, str(getattr(cfg, "ngrok_path", "") or "")):
            if _is_exec(candidate):
                return str(candidate)
        last_error = RuntimeError("pyngrok tidak mengembalikan path binary yang valid")
    raise RuntimeError(
        f"binary ngrok tidak ditemukan ({last_error or 'API pyngrok tidak dikenal'}). "
        "Coba: pip install -U pyngrok"
    )


def _install_agent(version: str) -> str:
    """Pasang agen ngrok versi tertentu (jalur cadangan) dan kembalikan path."""
    import tempfile

    from pyngrok import conf, installer

    cfg = conf.get_default()
    try:
        cfg.ngrok_version = version
    except Exception:
        pass

    target = os.path.join(tempfile.gettempdir(), f"ngrok-{version}")
    attempts = (
        lambda: installer.install_ngrok(target, ngrok_version=version),  # pyngrok 9.x
        lambda: installer.install_ngrok(target, ngrok_version=version, force=True),
        lambda: installer.install_ngrok(ngrok_version=version, force=True),  # pyngrok 7.x
        lambda: installer.install_ngrok(version=version, force=True),
        lambda: _install_agent_via_ngrok(cfg, version),
    )
    for attempt in attempts:
        try:
            out = attempt()
        except TypeError:
            continue
        except Exception as exc:
            _log(f"gagal unduh agen ngrok {version}: {exc}")
            break
        for candidate in (out, target, str(getattr(cfg, "ngrok_path", "") or "")):
            if _is_exec(candidate):
                try:
                    cfg.ngrok_path = str(candidate)
                except Exception:
                    pass
                return str(candidate)
    raise RuntimeError(
        f"agen ngrok {version} tidak bisa dipasang. "
        "Coba versi lain: ARCHOZY_NGROK_VERSION=3.12.1, atau jalankan `ngrok http 8000` manual."
    )


def _install_agent_via_ngrok(cfg, version: str):
    """API tingkat tinggi pyngrok 9.x: ``ngrok.install_ngrok(config)``."""
    from pyngrok import ngrok as _ngrok

    cfg.ngrok_version = version
    _ngrok.install_ngrok(cfg)
    return cfg.ngrok_path


def _cli_tunnel(binary: str, port: int, token: str, timeout: float = 45.0) -> Tunnel:
    """Jalankan ``ngrok http <port>`` sebagai proses dan baca URL dari lognya."""
    config = os.path.join("/tmp" if os.name != "nt" else os.environ.get("TEMP", "."), "ngrok-archozy.yml")
    subprocess.run(
        [binary, "config", "add-authtoken", token, "--config", config],
        check=True,
        capture_output=True,
        text=True,
    )

    proc = subprocess.Popen(
        [binary, "http", str(port), "--config", config, "--log", "stdout", "--log-format", "logfmt"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    lines: "queue.Queue[str | None]" = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=_reader, daemon=True).start()

    deadline = time.time() + timeout
    tail: list[str] = []
    while time.time() < deadline:
        try:
            line = lines.get(timeout=0.5)
        except queue.Empty:
            if proc.poll() is not None:
                break
            continue
        if line is None:
            break
        tail.append(line.rstrip())
        match = NGROK_URL_RE.search(line)
        if match:
            return Tunnel(match.group(0), "cli", proc=proc)
    try:
        proc.terminate()
    except Exception:
        pass
    detail = " | ".join(tail[-4:]) or "tanpa keluaran"
    raise RuntimeError(f"agen ngrok tidak memberi URL publik: {detail}")


def _pyngrok_tunnel(port: int, token: str) -> Tunnel:
    """Jalur kedua: pyngrok tanpa ``bind_tls`` (tanpa field ``schemes``)."""
    from pyngrok import conf, ngrok as _ngrok

    conf.get_default().auth_token = token
    handle = _ngrok.connect(port, "http")
    url = handle.public_url.replace("http://", "https://")
    return Tunnel(url, "pyngrok", handle=handle)


# --------------------------------------------------------------------------- #
# API utama
# --------------------------------------------------------------------------- #
def open_tunnel(port: int, token: str, *, verbose: bool = True) -> Tunnel:
    """Buka tunnel HTTPS ke ``http://127.0.0.1:<port>`` dan kembalikan :class:`Tunnel`.

    Melempar ``RuntimeError`` bila semua jalur gagal, dengan pesan berisi
    petunjuk manual.
    """
    token = (token or "").strip()
    if not token:
        raise RuntimeError(
            "authtoken ngrok kosong. Ambil gratis di "
            "https://dashboard.ngrok.com/get-started/your-authtoken lalu isi NGROK_AUTHTOKEN."
        )

    try:  # pyngrok dipakai jalur 1-2; kalau belum ada, jalur 3 juga tak bisa
        import pyngrok  # noqa: F401
    except Exception as exc:  # pragma: no cover - pyngrok hampir selalu ada
        raise RuntimeError(
            "pyngrok belum terpasang: pip install pyngrok  "
            "(atau: pip install -r requirements-tunnel.txt)"
        ) from exc

    errors: list[str] = []

    # 1) CLI agen yang sudah terpasang
    try:
        binary = _ngrok_binary()
        if verbose:
            _log(f"tunnel lewat CLI ngrok ({binary}) …")
        tunnel = _cli_tunnel(binary, port, token)
        _ACTIVE.append(tunnel)
        return tunnel
    except Exception as exc:
        errors.append(f"cli: {exc}")
        if verbose:
            _log(f"jalur CLI gagal ({exc}) — coba pyngrok …")

    # 2) pyngrok (tanpa bind_tls/schemes)
    try:
        tunnel = _pyngrok_tunnel(port, token)
        _ACTIVE.append(tunnel)
        return tunnel
    except Exception as exc:
        errors.append(f"pyngrok: {exc}")
        if verbose:
            _log(f"jalur pyngrok gagal ({exc}) — coba agen ngrok {LEGACY_AGENT_VERSION} …")

    # 3) agen versi lama + CLI
    try:
        binary = _install_agent(LEGACY_AGENT_VERSION)
        tunnel = _cli_tunnel(binary, port, token, timeout=60.0)
        _ACTIVE.append(tunnel)
        return tunnel
    except Exception as exc:
        errors.append(f"agen {LEGACY_AGENT_VERSION}: {exc}")

    raise RuntimeError(
        "tidak bisa membuka tunnel ngrok. Rincian:\n  - "
        + "\n  - ".join(errors)
        + "\n\nCoba manual di Colab/laptop:\n"
        "  from pyngrok import installer, conf, ngrok\n"
        f"  conf.get_default().ngrok_path = installer.install_ngrok(ngrok_version='{LEGACY_AGENT_VERSION}', force=True)\n"
        "  conf.get_default().auth_token = 'TOKEN_KAMU'\n"
        "  print(ngrok.connect(8000, 'http').public_url)\n"
        "atau langsung di terminal:\n"
        f"  ngrok config add-authtoken TOKEN_KAMU && ngrok http {port}"
    )


def close_all() -> None:
    """Tutup semua tunnel yang dibuka modul ini + sisa proses pyngrok."""
    while _ACTIVE:
        _ACTIVE.pop().stop()
    try:
        from pyngrok import ngrok as _ngrok

        _ngrok.kill()
    except Exception:
        pass


if __name__ == "__main__":  # pragma: no cover - uji manual
    import argparse

    ap = argparse.ArgumentParser(description="Buka tunnel ngrok ke server Archozy yang sudah jalan")
    ap.add_argument("--port", type=int, default=int(os.environ.get("ARCHOZY_PORT", "8000")))
    ap.add_argument("--token", default=os.environ.get("NGROK_AUTHTOKEN", ""))
    ns = ap.parse_args()
    t = open_tunnel(ns.port, ns.token)
    print("\nURL:", t.url, f"(via {t.kind})")
    print("UI Vercel:", f"https://fushawhisper.vercel.app/?backend={t.url}")
    print("Ctrl+C untuk berhenti.")
    try:
        while True:
            time.sleep(5)
    except KeyboardInterrupt:
        close_all()
        sys.exit(0)
