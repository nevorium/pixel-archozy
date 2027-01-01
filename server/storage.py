"""Penyimpanan sesi (catatan kajian) di disk — JSON per sesi."""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

from .text import srt_time

log = logging.getLogger("archozy.storage")


class SessionStore:
    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir) / "sessions"
        self.dir.mkdir(parents=True, exist_ok=True)

    # ---------- io ----------
    def _path(self, sid: str) -> Path:
        sid = re.sub(r"[^a-zA-Z0-9_\-]", "", sid)
        return self.dir / f"{sid}.json"

    def new_id(self) -> str:
        return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]

    def save(self, session: dict) -> dict:
        session["updated"] = datetime.now().isoformat(timespec="seconds")
        path = self._path(session["id"])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(session, ensure_ascii=False, indent=1), "utf-8")
        tmp.replace(path)
        return session

    def load(self, sid: str) -> dict | None:
        p = self._path(sid)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text("utf-8"))
        except Exception as e:
            log.warning("Sesi %s rusak: %s", sid, e)
            return None

    def delete(self, sid: str) -> bool:
        p = self._path(sid)
        if p.exists():
            p.unlink()
            return True
        return False

    def list(self, limit: int = 200) -> list[dict]:
        items: list[dict] = []
        for p in sorted(self.dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:limit]:
            try:
                d = json.loads(p.read_text("utf-8"))
            except Exception:
                continue
            segs = d.get("segments", [])
            items.append(
                {
                    "id": d.get("id"),
                    "title": d.get("title") or "Kajian tanpa judul",
                    "created": d.get("created"),
                    "updated": d.get("updated"),
                    "duration": d.get("duration", 0),
                    "segments": len(segs),
                    "chars": sum(len(s.get("ar", "")) for s in segs),
                    "engine": d.get("engine"),
                    "translator": d.get("translator"),
                    "preview": (segs[0]["ar"][:120] if segs else ""),
                    "bookmarks": len(d.get("bookmarks", [])),
                }
            )
        return items

    # ---------- export ----------
    def export(self, session: dict, fmt: str = "md") -> tuple[str, str]:
        """Kembalikan (isi, content_type)."""
        segs = session.get("segments", [])
        title = session.get("title") or "Catatan Kajian"
        meta = (
            f"{session.get('created','')[:16].replace('T',' ')} · "
            f"{session.get('engine','')} + {session.get('translator','')}"
        )
        if fmt == "json":
            return json.dumps(session, ensure_ascii=False, indent=2), "application/json"

        if fmt == "srt":
            lines: list[str] = []
            for i, s in enumerate(segs, 1):
                lines += [str(i), f"{srt_time(s.get('t0',0))} --> {srt_time(s.get('t1',0))}",
                          s.get("ar", ""), s.get("id", "") or "", ""]
            return "\n".join(lines), "application/x-subrip"

        if fmt == "txt":
            lines = [title, meta, ""]
            for s in segs:
                ts = time.strftime("%H:%M:%S", time.gmtime(s.get("t0", 0)))
                lines.append(f"[{ts}] {s.get('ar','')}")
                if s.get("id"):
                    lines.append(f"        {s['id']}")
            return "\n".join(lines), "text/plain"

        # default: markdown
        out = [f"# {title}", "", f"_{meta}_", ""]
        notes = (session.get("notes") or "").strip()
        if notes:
            out += ["> **Catatan:** " + notes.replace("\n", "\n> "), ""]
        marks = session.get("bookmarks") or []
        if marks:
            out.append("## Penanda penting")
            for m in marks:
                ts = time.strftime("%H:%M:%S", time.gmtime(m.get("t", 0)))
                out.append(f"- `{ts}` {m.get('label','')} — {m.get('ar','')}")
            out.append("")
        out.append("## Transkrip")
        out.append("")
        for s in segs:
            ts = time.strftime("%H:%M:%S", time.gmtime(s.get("t0", 0)))
            out.append(f"**{ts}**")
            out.append("")
            out.append(f"> {s.get('ar','')}")
            if s.get("id"):
                out.append("")
                out.append(s["id"])
            out.append("")
        return "\n".join(out), "text/markdown"
