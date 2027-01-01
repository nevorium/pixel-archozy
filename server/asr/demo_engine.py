"""Mesin ASR demo: mengeluarkan naskah contoh tanpa model.

Berguna untuk mencoba UI di mesin tanpa model, dan untuk unit test pipeline.
"""
from __future__ import annotations

import numpy as np

from ..config import Settings
from ..demo_script import SCRIPT
from ..text import clean_arabic
from .base import Engine, Transcript


class DemoEngine(Engine):
    name = "demo"

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.model_name = "demo-script"
        self._i = 0

    def load(self) -> None:
        self.started = True

    def transcribe(self, audio: np.ndarray, *, partial: bool = False, prompt: str = "", t_start: float = 0.0) -> Transcript:
        dur = float(audio.size) / 16000.0 if audio is not None else 0.0
        if not partial:
            item = SCRIPT[self._i % len(SCRIPT)]
            self._i += 1
            return Transcript(clean_arabic(item["ar"]), -0.2, 0.01, dur)
        idx = min(len(SCRIPT) - 1, max(0, int(t_start / 4.0) % len(SCRIPT)))
        item = SCRIPT[idx]
        words = item["ar"].split()
        k = max(1, int(len(words) * min(1.0, dur / 4.0)))
        return Transcript(clean_arabic(" ".join(words[:k])), -0.3, 0.02, dur)

    def info(self) -> dict:
        return {"engine": self.name, "model": self.model_name, "device": "cpu", "ready": True, "demo": True}
