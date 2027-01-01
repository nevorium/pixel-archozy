"""NLLB-200 sebagai penerjemah lokal cepat (CTranslate2, int8).

Latensi tipikal di CPU 4 core: 120–350 ms per kalimat pendek (600M int8).
Di GPU: 20–60 ms. Kualitas Arab fusha → Indonesia cukup baik, dan karena
deterministik, tidak "ngarang" seperti LLM kecil.

Model harus dikonversi dulu:
    python scripts/prepare_models.py --nllb
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from ..config import Settings
from . import Translator

log = logging.getLogger("archozy.translate.nllb")

# Kode bahasa NLLB (FLORES-200)
NLLB_LANG = {
    "ar": "arb_Arab",
    "id": "ind_Lat",
    "en": "eng_Lat",
    "ms": "zsm_Lat",
    "jv": "jav_Lat",
    "su": "sun_Lat",
}

DEFAULT_DIRNAME = "nllb-200-distilled-600M-ct2-int8"


def resolve_model_dir(settings: Settings) -> Path | None:
    cands: list[Path] = []
    if settings.nllb_dir:
        cands.append(Path(settings.nllb_dir))
    cands.append(Path(settings.models_dir) / DEFAULT_DIRNAME)
    for c in cands:
        if (c / "model.bin").exists():
            return c
    return None


class NllbTranslator(Translator):
    name = "nllb"
    fast = True

    def __init__(self, settings: Settings, beam_size: int = 2):
        import ctranslate2
        from transformers import AutoTokenizer

        self.settings = settings
        self.model_dir = resolve_model_dir(settings)
        if self.model_dir is None:
            raise FileNotFoundError("Model NLLB CT2 tidak ditemukan")
        src = NLLB_LANG.get(settings.language, "arb_Arab")
        tgt = NLLB_LANG.get(settings.target_lang, "ind_Lat")
        self.src_lang, self.tgt_lang = src, tgt
        self.beam_size = beam_size
        self._lock = threading.Lock()
        self._stats = {"calls": 0, "chars": 0, "sec": 0.0}

        device = "cuda" if settings.device in ("auto", "cuda") else "cpu"
        if device == "cuda":
            try:
                if ctranslate2.get_cuda_device_count() == 0:
                    device = "cpu"
            except Exception:
                device = "cpu"
        compute = "int8_float16" if device == "cuda" else "int8"
        log.info("Memuat NLLB dari %s (%s/%s)", self.model_dir, device, compute)
        self._tr = ctranslate2.Translator(str(self.model_dir), device=device, compute_type=compute)
        self._tok = AutoTokenizer.from_pretrained(str(self.model_dir))
        self._src_tok = self._tok.convert_ids_to_tokens(self._tok.convert_tokens_to_ids(src))
        self._tgt_tok = self._tok.convert_ids_to_tokens(self._tok.convert_tokens_to_ids(tgt))
        log.info("NLLB siap: %s -> %s", self._src_tok, self._tgt_tok)

    def info(self) -> dict:
        avg = self._stats["sec"] / self._stats["calls"] if self._stats["calls"] else 0.0
        return {
            "translator": self.name,
            "model": str(self.model_dir.name),
            "ready": True,
            "fast": self.fast,
            "src": self.src_lang,
            "tgt": self.tgt_lang,
            "avg_latency_ms": round(avg * 1000, 1),
        }

    def _to_tokens(self, text: str) -> list[str]:
        ids = self._tok.encode(text, add_special_tokens=False)
        toks = self._tok.convert_ids_to_tokens(ids)
        if isinstance(toks, str):
            toks = [toks]
        return [t for t in toks if t]

    def translate(self, text: str, context: list[str] | None = None) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        tokens = [self._src_tok, *self._to_tokens(text), self._tok.eos_token or "</s>"]
        t0 = time.perf_counter()
        with self._lock:
            results = self._tr.translate_batch(
                [tokens],
                target_prefix=[[self._tgt_tok]],
                beam_size=self.beam_size,
                max_decoding_length=280,
                repetition_penalty=1.05,
                no_repeat_ngram_size=0,
                replace_unknowns=True,
            )
        hyp = results[0].hypotheses[0]
        if hyp and hyp[0] == self._tgt_tok:
            hyp = hyp[1:]
        ids = self._tok.convert_tokens_to_ids(hyp)
        if isinstance(ids, int):
            ids = [ids]
        out = self._tok.decode(ids, skip_special_tokens=True).strip()
        dt = time.perf_counter() - t0
        self._stats["calls"] += 1
        self._stats["chars"] += len(text)
        self._stats["sec"] += dt
        return out
