"""Mesin ASR (speech-to-text) lokal."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ..config import Settings

log = logging.getLogger("archozy.asr")


@dataclass
class Transcript:
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    duration: float = 0.0


class Engine:
    """Antarmuka minimal yang harus dipenuhi semua mesin ASR."""

    name = "base"
    model_name = ""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = settings.device
        self.started = False

    def load(self) -> None:  # pragma: no cover - implementasi anak
        raise NotImplementedError

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        partial: bool = False,
        prompt: str = "",
        t_start: float = 0.0,
    ) -> Transcript:
        """``partial`` = hipotesis cepat; ``t_start`` = posisi audio (detik) di sesi."""
        raise NotImplementedError

    def info(self) -> dict:
        return {
            "engine": self.name,
            "model": self.model_name,
            "device": self.device,
            "ready": self.started,
        }

    def close(self) -> None:
        pass
