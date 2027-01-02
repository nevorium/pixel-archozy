#!/usr/bin/env python3
"""Jalankan LLM lokal 7B ber-API OpenAI-compatible untuk penerjemah Archozy.

Ini jalur "akurasi terbaik yang tetap 100% lokal": model besar (Qwen2.5-7B,
Aya-Expanse-8B, Gemma-2-9B …) menerjemahkan Arab klasik → Indonesia jauh lebih
baik daripada NLLB-600M, karena paham konteks dan bisa diarahkan glossary.

Pakai:

    pip install -r requirements-llm.txt          # llama-cpp-python + hf_hub

    # unduh sekali (Q4_K_M, ±4.7 GB) lalu jalankan server di port 8080
    python scripts/serve_llm.py --hf-repo bartowski/Qwen2.5-7B-Instruct-GGUF \\
        --hf-file Qwen2.5-7B-Instruct-Q4_K_M.gguf

    # atau pakai GGUF yang sudah ada
    python scripts/serve_llm.py --gguf models/llm/Qwen2.5-7B-Instruct-Q4_K_M.gguf

Lalu jalankan Archozy dengan penerjemah ini:

    export ARCHOZY_TRANSLATOR=llm
    export ARCHOZY_LLM_URL=http://127.0.0.1:8080
    export ARCHOZY_LLM_MODEL=qwen2.5-7b-instruct

Catatan: server llama.cpp hanya melayani satu model, jadi nilai ``llm_model``
boleh apa saja — dipakai hanya sebagai label.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLM_DIR = ROOT / "models" / "llm"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080


def resolve_model(args) -> Path:
    """Tentukan path GGUF: dari --gguf atau unduh dari HuggingFace."""
    if args.gguf:
        path = Path(args.gguf)
        if not path.exists():
            print(f"! GGUF tidak ditemukan: {path}", file=sys.stderr)
            raise SystemExit(2)
        return path

    if not (args.hf_repo and args.hf_file):
        print("! Isi --gguf, atau --hf-repo bersama --hf-file.", file=sys.stderr)
        raise SystemExit(2)

    LLM_DIR.mkdir(parents=True, exist_ok=True)
    target = LLM_DIR / Path(args.hf_file).name
    if target.exists() and not args.force:
        print(f"→ GGUF sudah ada: {target} ({target.stat().st_size / 1e9:.1f} GB)")
        return target

    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        print("! huggingface_hub belum terpasang: pip install -r requirements-llm.txt",
              file=sys.stderr)
        raise SystemExit(2)

    print(f"→ mengunduh {args.hf_repo}/{args.hf_file} → {target}")
    print("  (beberapa GB; sekali saja per mesin)")
    hf_hub_download(repo_id=args.hf_repo, filename=args.hf_file, local_dir=str(LLM_DIR))
    if not target.exists():
        # beberapa repo menaruh berkas di subfolder
        found = list(LLM_DIR.rglob(Path(args.hf_file).name))
        if found:
            return found[0]
        print("! unduhan selesai tapi berkas GGUF tidak ditemukan", file=sys.stderr)
        raise SystemExit(2)
    return target


def main() -> int:
    ap = argparse.ArgumentParser(description="Server LLM lokal (OpenAI-compatible) untuk Archozy")
    ap.add_argument("--gguf", help="path berkas .gguf yang sudah ada")
    ap.add_argument("--hf-repo", help="repo HuggingFace GGUF (mis. bartowski/Qwen2.5-7B-Instruct-GGUF)")
    ap.add_argument("--hf-file", help="nama berkas di repo (mis. Qwen2.5-7B-Instruct-Q4_K_M.gguf)")
    ap.add_argument("--force", action="store_true", help="unduh ulang walau sudah ada")
    ap.add_argument("--host", default=DEFAULT_HOST, help=f"default {DEFAULT_HOST}")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"default {DEFAULT_PORT}")
    ap.add_argument("--ctx", type=int, default=4096, help="panjang konteks (default 4096)")
    ap.add_argument("--gpu-layers", type=int, default=-1,
                    help="-1 = semua lapisan ke GPU bila ada (default), 0 = CPU saja")
    ap.add_argument("--threads", type=int, default=0, help="jumlah thread CPU (0 = otomatis)")
    ap.add_argument("--chat-format", default="chatml",
                    help="format chat llama.cpp (chatml untuk Qwen, llama-3 untuk Llama 3)")
    args = ap.parse_args()

    try:
        import llama_cpp  # noqa: F401
    except Exception:
        print("! llama-cpp-python belum terpasang:\n"
              "    pip install -r requirements-llm.txt\n"
              "  (di Colab/Linux, bila kompilasi lambat:\n"
              "    CMAKE_ARGS='-DGGML_CUDA=on' pip install llama-cpp-python --no-cache-dir)",
              file=sys.stderr)
        return 2

    model = resolve_model(args)

    cmd = [
        sys.executable, "-m", "llama_cpp.server",
        "--model", str(model),
        "--host", args.host,
        "--port", str(args.port),
        "--n_ctx", str(args.ctx),
        "--n_gpu_layers", str(args.gpu_layers),
        "--chat_format", args.chat_format,
    ]
    if args.threads:
        cmd += ["--n_threads", str(args.threads)]

    print("\n" + "=" * 74)
    print("LLM lokal (OpenAI-compatible)")
    print(f"  model : {model.name}")
    print(f"  URL   : http://{args.host}:{args.port}/v1")
    print("\nJalankan Archozy dengan:")
    print(f"  export ARCHOZY_TRANSLATOR=llm")
    print(f"  export ARCHOZY_LLM_URL=http://{args.host}:{args.port}")
    print(f"  export ARCHOZY_LLM_MODEL={model.stem.lower()}")
    print("=" * 74 + "\n")
    sys.stdout.flush()

    env = os.environ.copy()
    try:
        return subprocess.call(cmd, env=env)
    except KeyboardInterrupt:
        print("\n▸ berhenti")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
