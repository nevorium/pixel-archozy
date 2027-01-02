"""Penerjemah lokal Arab → Indonesia (opsional, bisa dimatikan)."""
from __future__ import annotations

import importlib.util
import logging

from ..config import Settings

log = logging.getLogger("archozy.translate")

__all__ = ["Translator", "create_translator", "translator_capabilities"]


class Translator:
    """Antarmuka penerjemah."""

    name = "none"
    fast = True  # cukup cepat untuk menerjemahkan hipotesis sementara?

    def translate(self, text: str, context: list[str] | None = None) -> str:
        raise NotImplementedError

    def info(self) -> dict:
        return {"translator": self.name, "ready": True, "fast": self.fast}

    def close(self) -> None:
        pass


class NoneTranslator(Translator):
    name = "none"

    def translate(self, text: str, context: list[str] | None = None) -> str:
        return ""


def _nllb_ready(settings: Settings) -> bool:
    if importlib.util.find_spec("ctranslate2") is None:
        return False
    if importlib.util.find_spec("transformers") is None:
        return False
    from .nllb import resolve_model_dir

    return resolve_model_dir(settings) is not None


def translator_capabilities(settings: Settings) -> dict:
    ollama = False
    try:
        import httpx

        r = httpx.get(f"{settings.ollama_url}/api/tags", timeout=0.6)
        ollama = r.status_code == 200
    except Exception:
        ollama = False

    llm = False
    try:
        from .openai_compat import LlmTranslator

        llm = LlmTranslator(settings).ping()
    except Exception:
        llm = False

    return {
        "nllb": _nllb_ready(settings),
        "ollama": ollama,
        "ollama_model": settings.ollama_model,
        "llm": llm,
        "llm_url": settings.llm_url,
        "llm_model": settings.llm_model,
        "choice": settings.translator,
        "target": settings.target_lang,
    }


def create_translator(settings: Settings) -> Translator:
    choice = settings.translator
    if choice == "none":
        return NoneTranslator()

    # 1) LLM lokal via API OpenAI-compatible (paling akurat untuk kitab)
    if choice in ("auto", "llm"):
        from .openai_compat import LlmTranslator

        t = LlmTranslator(settings)
        if t.ping():
            return t
        if choice == "llm":
            log.warning("LLM lokal tidak aktif di %s — penerjemah dimatikan.", settings.llm_url)
            return NoneTranslator()

    # 2) Ollama (API asli Ollama)
    if choice in ("auto", "ollama"):
        from .ollama import OllamaTranslator

        t = OllamaTranslator(settings)
        if t.ping():
            return t
        if choice == "ollama":
            log.warning("Ollama tidak aktif di %s — penerjemah dimatikan.", settings.ollama_url)
            return NoneTranslator()

    # 3) NLLB (CT2, paling ringan)
    if choice in ("auto", "nllb") or choice == "ollama":
        if _nllb_ready(settings):
            from .nllb import NllbTranslator

            try:
                return NllbTranslator(settings)
            except Exception as e:
                log.warning("NLLB gagal dimuat: %s", e)
        elif choice in ("auto", "nllb"):
            log.warning(
                "Model NLLB belum siap. Jalankan: python scripts/prepare_models.py --nllb"
            )
    return NoneTranslator()
