#!/usr/bin/env python3
"""Siapkan model lokal Archozy (sekali saja, butuh internet).

    python scripts/prepare_models.py --all
    python scripts/prepare_models.py --asr large-v3-turbo
    python scripts/prepare_models.py --nllb

Yang dilakukan:
1. Mengunduh model Whisper (format CTranslate2) ke ``models/whisper/``.
2. Mengunduh NLLB-200-distilled-600M lalu mengonversinya ke CTranslate2 int8
   di ``models/nllb-200-distilled-600M-ct2-int8/`` (Arab → Indonesia, jalan CPU).

Unduhan: Whisper large-v3-turbo ± 1.6 GB, NLLB-600M int8 ± 640 MB.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODELS = ROOT / "models"
NLLB_SRC = "facebook/nllb-200-distilled-600M"
NLLB_DIR = MODELS / "nllb-200-distilled-600M-ct2-int8"


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def prepare_asr(model: str) -> Path:
    from faster_whisper import download_model

    MODELS.mkdir(parents=True, exist_ok=True)
    print(f"→ Mengunduh Whisper '{model}' (CTranslate2)…")
    t0 = time.time()
    path = download_model(model, cache_dir=str(MODELS / "whisper"))
    print(f"  selesai {time.time()-t0:.0f}s → {path}")
    return Path(path)


def prepare_nllb(quantization: str = "int8", force: bool = False) -> Path:
    if (NLLB_DIR / "model.bin").exists() and not force:
        print(f"→ NLLB sudah ada: {NLLB_DIR} ({human(dir_size(NLLB_DIR))})")
        return NLLB_DIR

    from ctranslate2.converters import TransformersConverter

    print(f"→ Mengunduh & mengonversi {NLLB_SRC} → CT2 {quantization}…")
    NLLB_DIR.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    conv = TransformersConverter(NLLB_SRC)
    conv.convert(str(NLLB_DIR), quantization=quantization, force=force)
    print(f"  konversi selesai {time.time()-t0:.0f}s")

    # Pastikan tokenizer ikut tersimpan (dibutuhkan saat runtime)
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(NLLB_SRC)
        tok.save_pretrained(str(NLLB_DIR))
        print("  tokenizer disimpan")
    except Exception as e:
        print(f"  ! gagal menyimpan tokenizer: {e}")
    print(f"  ukuran: {human(dir_size(NLLB_DIR))} → {NLLB_DIR}")
    return NLLB_DIR


def main() -> int:
    ap = argparse.ArgumentParser(description="Siapkan model lokal Archozy")
    ap.add_argument("--all", action="store_true", help="ASR turbo + NLLB")
    ap.add_argument("--asr", nargs="?", const="large-v3-turbo", default=None,
                    help="unduh model whisper (default large-v3-turbo)")
    ap.add_argument("--nllb", action="store_true", help="unduh + konversi NLLB (Arab→Indonesia)")
    ap.add_argument("--accuracy", action="store_true", help="pakai large-v3 (bukan turbo)")
    ap.add_argument("--force", action="store_true", help="timpa konversi NLLB yang ada")
    ap.add_argument("--check", action="store_true", help="hanya laporkan model yang tersedia")
    args = ap.parse_args()

    if args.check:
        print(f"Direktori model: {MODELS}")
        for label, p in [("whisper", MODELS / "whisper"), ("nllb", NLLB_DIR)]:
            ok = p.exists() and any(p.rglob("*"))
            size = human(dir_size(p)) if p.exists() else "-"
            print(f"  {'✓' if ok else '✗'} {label:8s} {size:>9s}  {p}")
        return 0

    if not (args.all or args.asr or args.nllb):
        ap.print_help()
        return 1

    asr_model = "large-v3" if args.accuracy else (args.asr or "large-v3-turbo")
    if args.all or args.asr:
        try:
            prepare_asr(asr_model)
        except Exception as e:
            print(f"! Gagal menyiapkan ASR: {e}", file=sys.stderr)
    if args.all or args.nllb:
        try:
            prepare_nllb(force=args.force)
        except Exception as e:
            print(f"! Gagal menyiapkan NLLB: {e}", file=sys.stderr)

    print("\nSelesai. Jalankan aplikasi:  python -m uvicorn server.main:app --host 0.0.0.0 --port 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
