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

# Kandidat model ASR Arab. Yang penting di sini: ``large-v3`` penuh vs
# ``large-v3-turbo`` (distilasi). Untuk bacaan kitab klasik, large-v3 penuh
# biasanya menang; turbo menang di kecepatan. Model fine-tune Arab/Qur'an bisa
# lebih baik lagi, TAPI ukur dulu dengan ``scripts/bench_asr.py``.
AR_ASR_CANDIDATES: list[tuple[str, str]] = [
    ("large-v3", "openai/whisper-large-v3",
     "baseline terbaik keluarga Whisper (umum + MSA) — preset accurate/kitab"),
    ("large-v3-turbo", "openai/whisper-large-v3-turbo",
     "distilasi: 2-4x lebih cepat, akurasi Arab di bawah large-v3 — preset turbo"),
    ("whisper-ar-finetuned", "Abu-Dju/whisper-large-v3-ar",
     "fine-tune Qur'an+Hadis+MSA (paper: WER Qur'an ~0.33%, MSA broadcast ~9.5%)"),
    ("whisper-quran-v1", "wasimlhr/whisper-quran-v1",
     "khusus bacaan Qur'an (WER ~5.4%) — kurang cocok untuk prosa fikih"),
]

# Berkas non-bobot yang wajib ada di folder CTranslate2 Whisper.
_AUX_FILES = (
    "config.json", "preprocessor_config.json", "tokenizer.json",
    "tokenizer_config.json", "vocabulary.json", "generation_config.json",
    "special_tokens_map.json",
)


def list_asr_candidates() -> None:
    print("Kandidat model ASR Arab (ukur sendiri dengan scripts/bench_asr.py):\n")
    for name, repo, note in AR_ASR_CANDIDATES:
        print(f"  {name:22s} {repo}")
        print(f"  {'':22s} {note}")
    print("\nPakai model fine-tune:")
    print("  python scripts/prepare_models.py --asr-hf Abu-Dju/whisper-large-v3-ar")
    print("  export ARCHOZY_ASR_MODEL=models/whisper-ar-finetuned")
    print("  export ARCHOZY_ASR_PRESET=kitab")


def prepare_asr_hf(repo: str, name: str = "", quantization: str = "int8_float16",
                   force: bool = False) -> Path:
    """Unduh model Whisper dari HuggingFace lalu konversi ke CTranslate2.

    Konversi butuh RAM besar (model large ~3 GB float16); di Colab T4 aman.
    """
    target = MODELS / (name or f"whisper-{repo.split('/')[-1]}")
    if (target / "model.bin").exists() and not force:
        print(f"→ Model sudah ada: {target} ({human(dir_size(target))})")
        return target

    from ctranslate2.converters import TransformersConverter

    print(f"→ Mengunduh + mengonversi {repo} → {target} (quantization={quantization})…")
    print("  (unduhan beberapa GB; konversi bisa 3–10 menit)")
    t0 = time.time()
    converter = TransformersConverter(repo)
    converter.convert(str(target), quantization=quantization, force=force)

    # CTranslate2 tidak selalu menyalin berkas tokenizer/preprocessor.
    missing = [f for f in _AUX_FILES if not (target / f).exists()]
    if missing:
        try:
            from huggingface_hub import hf_hub_download

            for f in missing:
                try:
                    hf_hub_download(repo_id=repo, filename=f, local_dir=str(target))
                except Exception:
                    pass
        except Exception:
            pass
    print(f"  selesai {time.time()-t0:.0f}s → {target} ({human(dir_size(target))})")
    if not (target / "model.bin").exists():
        raise RuntimeError("konversi gagal: model.bin tidak terbentuk")
    return target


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
    ap.add_argument("--asr-hf", metavar="REPO", default=None,
                    help="unduh + konversi model Whisper dari HuggingFace (mis. Abu-Dju/whisper-large-v3-ar)")
    ap.add_argument("--asr-hf-name", default="",
                    help="nama folder hasil konversi (default: whisper-<nama-repo>)")
    ap.add_argument("--asr-quant", default="int8_float16",
                    help="quantization CTranslate2 (int8_float16 disarankan untuk GPU)")
    ap.add_argument("--list-asr", action="store_true", help="tampilkan kandidat model ASR Arab")
    ap.add_argument("--check", action="store_true", help="hanya laporkan model yang tersedia")
    args = ap.parse_args()

    if args.list_asr:
        list_asr_candidates()
        return 0

    if args.check:
        print(f"Direktori model: {MODELS}")
        entries = [("whisper", MODELS / "whisper"), ("nllb", NLLB_DIR)]
        entries += [(p.name, p) for p in sorted(MODELS.glob("whisper-*")) if p.is_dir()]
        for label, p in entries:
            ok = p.exists() and any(p.rglob("*"))
            size = human(dir_size(p)) if p.exists() else "-"
            print(f"  {'✓' if ok else '✗'} {label:22s} {size:>9s}  {p}")
        return 0

    if not (args.all or args.asr or args.nllb or args.asr_hf):
        ap.print_help()
        return 1

    asr_model = "large-v3" if args.accuracy else (args.asr or "large-v3-turbo")
    if args.all or args.asr:
        try:
            prepare_asr(asr_model)
        except Exception as e:
            print(f"! Gagal menyiapkan ASR: {e}", file=sys.stderr)
    if args.asr_hf:
        try:
            target = prepare_asr_hf(args.asr_hf, args.asr_hf_name, args.asr_quant, args.force)
            print(f"\nPakai model ini:\n  export ARCHOZY_ASR_MODEL='{target.relative_to(ROOT)}'")
            print("  export ARCHOZY_ASR_PRESET=kitab   # jeda 700 ms, beam 5")
        except Exception as e:
            print(f"! Gagal menyiapkan model HuggingFace: {e}", file=sys.stderr)

    if args.all or args.nllb:
        try:
            prepare_nllb(force=args.force)
        except Exception as e:
            print(f"! Gagal menyiapkan NLLB: {e}", file=sys.stderr)

    print("\nSelesai. Jalankan aplikasi:  python -m uvicorn server.main:app --host 0.0.0.0 --port 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
