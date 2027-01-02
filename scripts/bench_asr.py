#!/usr/bin/env python3
"""Bandingkan beberapa model ASR pada rekaman yang sama dan pilih yang terbaik.

Kenapa perlu? Akurasi Whisper pada bacaan kitab sangat bergantung pada model.
``large-v3-turbo`` (distilasi) cepat tetapi sering tertinggal dari ``large-v3``
penuh untuk teks klasik; model hasil fine-tune Arab/Qur'an bisa lebih baik lagi
— tetapi **hanya bisa dipastikan dengan mengukurnya pada rekamanmu sendiri**.

Contoh:

    # bandingkan dua model default pada satu rekaman + teks rujukan
    python scripts/bench_asr.py --audio rekam.m4a --ref kitab-hal-1.txt

    # bandingkan model lokal hasil fine-tune (folder CTranslate2)
    python scripts/bench_asr.py --audio rekam.m4a --ref ref.txt \\
        --models large-v3-turbo,large-v3,models/whisper-ar-finetuned

    # hanya lihat kecepatan (tanpa teks rujukan)
    python scripts/bench_asr.py --audio rekam.m4a

Keluaran: tabel WER / CER / RTF. Angka WER dihitung setelah normalisasi Arab
(tanpa harakat, alif/ya/ta-marbuta diseragamkan) — lihat ``server/metrics.py``.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from server.metrics import character_error_rate, word_error_rate  # noqa: E402

DEFAULT_MODELS = "large-v3-turbo,large-v3"


def _detect_device() -> tuple[str, str]:
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "int8_float16"
    except Exception:
        pass
    return "cpu", "int8"


def transcribe_file(model_name: str, audio_path: Path, *, device: str, compute_type: str,
                    beam: int, hotwords: str) -> tuple[str, float, float]:
    """Transkripsi satu berkas. Mengembalikan (teks, durasi_audio_s, waktu_proses_s)."""
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio

    model = WhisperModel(model_name, device=device, compute_type=compute_type,
                         download_root=str(ROOT / "models" / "whisper"))
    audio = decode_audio(str(audio_path), sampling_rate=16000)
    dur = len(audio) / 16000.0

    kwargs = {}
    try:
        import inspect

        if "hotwords" in inspect.signature(WhisperModel.transcribe).parameters and hotwords:
            kwargs["hotwords"] = hotwords
    except Exception:
        pass

    t0 = time.perf_counter()
    segments, _info = model.transcribe(
        audio,
        language="ar",
        task="transcribe",
        beam_size=beam,
        best_of=beam,
        temperature=0.0,
        condition_on_previous_text=False,
        without_timestamps=True,
        vad_filter=False,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        **kwargs,
    )
    text = " ".join(seg.text for seg in segments).strip()
    elapsed = time.perf_counter() - t0
    return text, dur, elapsed


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark model ASR Arab (WER/CER/RTF)")
    ap.add_argument("--audio", required=True, type=Path, help="berkas audio (wav/m4a/mp3)")
    ap.add_argument("--ref", type=Path, help="teks rujukan (transkrip manual) untuk menghitung WER")
    ap.add_argument("--models", default=DEFAULT_MODELS,
                    help=f"daftar model dipisah koma (default: {DEFAULT_MODELS})")
    ap.add_argument("--beam", type=int, default=5, help="beam size final (default 5)")
    ap.add_argument("--hotwords", default="", help="istilah yang dibiaskan (opsional)")
    ap.add_argument("--out", type=Path, help="simpan transkrip terbaik ke berkas ini")
    args = ap.parse_args()

    if not args.audio.exists():
        print(f"! audio tidak ditemukan: {args.audio}", file=sys.stderr)
        return 2
    reference = args.ref.read_text("utf-8") if args.ref else ""

    device, compute_type = _detect_device()
    print(f"audio: {args.audio}  |  device: {device}/{compute_type}\n")

    rows: list[dict] = []
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        print(f"▸ {name} …", flush=True)
        try:
            text, dur, elapsed = transcribe_file(
                name, args.audio, device=device, compute_type=compute_type,
                beam=args.beam, hotwords=args.hotwords,
            )
        except Exception as exc:
            print(f"  ✗ gagal: {exc}\n")
            rows.append({"model": name, "error": str(exc)})
            continue
        row = {
            "model": name,
            "text": text,
            "rtf": elapsed / dur if dur else 0.0,
            "sec": elapsed,
            "dur": dur,
        }
        if reference:
            wer = word_error_rate(reference, text)
            cer = character_error_rate(reference, text)
            row["wer"], row["cer"] = wer.rate, cer.rate
            row["wer_raw"] = str(wer)
        rows.append(row)
        print()

    ok = [r for r in rows if "error" not in r]
    if not ok:
        print("Semua model gagal. Periksa nama model / unduhan.", file=sys.stderr)
        return 1

    header = f"{'model':34s} {'RTF':>7s} {'waktu':>9s}"
    if reference:
        header += f" {'WER':>14s} {'CER':>8s}"
    print(header)
    print("-" * len(header))
    for r in rows:
        if "error" in r:
            print(f"{r['model']:34s} gagal")
            continue
        line = f"{r['model']:34s} {r['rtf']:7.2f} {r['sec']:8.1f}s"
        if reference:
            line += f" {r['wer_raw']:>14s} {r['cer'] * 100:7.1f}%"
        print(line)

    best = min(ok, key=lambda r: (r.get("wer", 0.0), r["rtf"]))
    print(f"\n→ Terbaik menurut WER: {best['model']}")
    if not reference:
        fastest = min(ok, key=lambda r: r["rtf"])
        print(f"→ Tercepat (RTF terkecil): {fastest['model']}")
        print("  (tambahkan --ref untuk menghitung akurasi, bukan hanya kecepatan)")

    if args.out:
        args.out.write_text(best["text"], "utf-8")
        print(f"→ transkrip '{best['model']}' disimpan ke {args.out}")

    print("\nMau pakai model pemenang? Set sebelum menjalankan server:")
    print(f"  export ARCHOZY_ASR_MODEL='{best['model']}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
