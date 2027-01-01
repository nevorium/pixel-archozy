"""Pemutar demo: meniru sesi live (partial → final) tanpa mikrofon/model."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Awaitable, Callable

from .demo_script import SCRIPT, partial_indonesian

log = logging.getLogger("archozy.demo")

Emit = Callable[[dict], Awaitable[None]]


class DemoPlayer:
    def __init__(self, emit: Emit, loop: bool = True, word_delay: float = 0.11):
        self.emit = emit
        self.loop = loop
        self.word_delay = word_delay
        self._stop = asyncio.Event()
        self.t = 0.0

    def stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        await self.emit({"type": "status", "level": "info", "msg": "Mode demo: memutar contoh kajian kitab"})
        while not self._stop.is_set():
            for i, item in enumerate(SCRIPT):
                if self._stop.is_set():
                    return
                words = item["ar"].split()
                t0 = self.t
                for k in range(1, len(words) + 1):
                    if self._stop.is_set():
                        return
                    await asyncio.sleep(self.word_delay)
                    if self._stop.is_set():
                        return
                    await self.emit(
                        {
                            "type": "partial",
                            "seg": i,
                            "t0": round(t0, 2),
                            "ar": " ".join(words[:k]),
                            "id": partial_indonesian(item["id"], k / len(words)),
                        }
                    )
                self.t += max(2.5, len(words) * self.word_delay + 0.7)
                await self.emit(
                    {
                        "type": "final",
                        "seg": i,
                        "t0": round(t0, 2),
                        "t1": round(self.t, 2),
                        "ar": item["ar"],
                        "id": item["id"],
                        "duration": round(self.t - t0, 2),
                    }
                )
                await asyncio.sleep(0.55)
            if not self.loop:
                break
            await self.emit({"type": "status", "level": "info", "msg": "Demo selesai — putar ulang contoh"})
            await asyncio.sleep(0.4)
        await self.emit({"type": "demo_end"})
