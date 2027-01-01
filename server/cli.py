"""CLI Archozy: transkrip file rekaman, uji kecepatan, siapkan model.

Contoh:
    python -m server.cli models --all
    python -m server.cli transcribe rekaman.m4a --translate --out kajian.md
    python -m server.cli bench rekaman.wav --preset turbo
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .asr import create_engine
from .batch import process_file
from .config import ASR_PRESETS, get_settings
from .glossary import load_glossary
from .storage import SessionStore
from .translate import create_translator


def cmd_transcribe(args) -> int:
    s = get_settings()
    if args.preset:
        s.asr_preset = args.preset
    if args.model:
        s.asr_model = args.model
    if args.lang:
        s.language = args.lang
    if args.device:
        s.device = args.device

    engine = create_engine(s)
    engine.load()
    print(f"Mesin: {engine.info()}", file=sys.stderr)
    translator = None
    if not args.no_translate:
        translator = create_translator(s)
        print(f"Penerjemah: {translator.info()}", file=sys.stderr)

    t0 = time.time()
    segments = process_file(args.audio, s, engine, translator)
    print(f"— {len(segments)} kalimat dalam {time.time() - t0:.1f}s", file=sys.stderr)

    session = {
        "id": "cli-" + time.strftime("%Y%m%d-%H%M%S"),
        "title": args.title or Path(args.audio).stem,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration": segments[-1]["t1"] if segments else 0,
        "engine": f"{engine.name}:{getattr(engine, 'model_name', '')}",
        "translator": translator.name if translator else "none",
        "segments": segments,
        "bookmarks": [],
        "notes": args.notes or "",
        "final": True,
    }
    store = SessionStore(s.data_dir)
    store.save(session)

    fmt = args.format
    content, _ = store.export(session, fmt)
    if args.out:
        Path(args.out).write_text(content, "utf-8")
        print(f"Ditulis ke {args.out}", file=sys.stderr)
    else:
        print(content)
    if not args.no_save:
        print(f"Sesi tersimpan: {session['id']}", file=sys.stderr)
    return 0


def cmd_bench(args) -> int:
    """Ukur RTF (real time factor) & hasil transkrip untuk file uji."""
    s = get_settings()
    if args.preset:
        s.asr_preset = args.preset
    if args.device:
        s.device = args.device
    engine = create_engine(s)
    t0 = time.time()
    engine.load()
    load_s = time.time() - t0
    translator = create_translator(s) if args.translate else None
    t1 = time.time()
    segments = process_file(args.audio, s, engine, translator, progress=print if args.verbose else None)
    elapsed = time.time() - t1
    from .batch import load_audio

    dur = load_audio(args.audio).size / 16000
    report = {
        "model": getattr(engine, "model_name", engine.name),
        "device": engine.info().get("device"),
        "preset": s.asr_preset,
        "load_s": round(load_s, 1),
        "audio_s": round(dur, 1),
        "decode_total_s": round(elapsed, 1),
        "rtf": round(elapsed / dur, 3) if dur else None,
        "segments": len(segments),
        "chars": sum(len(x["ar"]) for x in segments),
        "translator": translator.name if translator else "none",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_glossary(args) -> int:
    g = load_glossary()
    print(json.dumps(g, indent=1, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="archozy", description="Archozy — transkrip & terjemah kajian kitab (lokal)")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("transcribe", help="transkrip file audio/video")
    t.add_argument("audio")
    t.add_argument("--translate", action="store_true", help="(default sudah terjemah; pakai ini untuk memaksa)")
    t.add_argument("--no-translate", action="store_true")
    t.add_argument("--out", "-o")
    t.add_argument("--format", "-f", default="md", choices=["md", "txt", "srt", "json"])
    t.add_argument("--title")
    t.add_argument("--notes")
    t.add_argument("--preset", choices=list(ASR_PRESETS))
    t.add_argument("--model", help="override nama/path model Whisper")
    t.add_argument("--lang", default=None)
    t.add_argument("--device", choices=["cpu", "cuda"])
    t.add_argument("--no-save", action="store_true")
    t.set_defaults(func=cmd_transcribe)

    b = sub.add_parser("bench", help="ukur kecepatan (RTF) pada file uji")
    b.add_argument("audio")
    b.add_argument("--preset", choices=list(ASR_PRESETS))
    b.add_argument("--device", choices=["cpu", "cuda"])
    b.add_argument("--translate", action="store_true")
    b.add_argument("--verbose", "-v", action="store_true")
    b.set_defaults(func=cmd_bench)

    g = sub.add_parser("glossary", help="lihat glossary istilah kajian")
    g.set_defaults(func=cmd_glossary)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
