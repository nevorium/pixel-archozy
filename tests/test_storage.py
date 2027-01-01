from server.storage import SessionStore


def sample(store: SessionStore) -> dict:
    return {
        "id": store.new_id(),
        "title": "Kajian Mustalah Hadis",
        "created": "2026-01-01T20:00:00",
        "duration": 12.5,
        "engine": "faster-whisper:large-v3-turbo",
        "translator": "nllb",
        "notes": "Bab pertama",
        "bookmarks": [{"t": 3.2, "label": "Poin penting", "ar": "الحديث"}],
        "segments": [
            {"seg": 0, "t0": 0.0, "t1": 3.0, "ar": "الحمد لله رب العالمين", "id": "Segala puji bagi Allah"},
            {"seg": 1, "t0": 3.4, "t1": 7.0, "ar": "الحديث الصحيح", "id": "Hadis sahih"},
        ],
    }


def test_save_load_list_delete(tmp_path):
    store = SessionStore(tmp_path)
    s = sample(store)
    store.save(s)

    loaded = store.load(s["id"])
    assert loaded["title"] == s["title"]
    assert len(loaded["segments"]) == 2

    items = store.list()
    assert len(items) == 1
    assert items[0]["segments"] == 2
    assert items[0]["bookmarks"] == 1

    assert store.delete(s["id"])
    assert store.load(s["id"]) is None
    assert store.list() == []


def test_export_markdown_and_srt(tmp_path):
    store = SessionStore(tmp_path)
    s = sample(store)
    md, ctype = store.export(s, "md")
    assert ctype.startswith("text/markdown")
    assert "# Kajian Mustalah Hadis" in md
    assert "الحمد لله" in md
    assert "Penanda penting" in md

    srt, ctype = store.export(s, "srt")
    assert "00:00:00,000 --> 00:00:03,000" in srt
    assert "Hadis sahih" in srt

    txt, _ = store.export(s, "txt")
    assert "[00:00:03]" in txt


def test_sanitises_ids(tmp_path):
    store = SessionStore(tmp_path)
    s = sample(store)
    s["id"] = "../../etc/passwd"
    store.save(s)
    # id dibersihkan, file tetap di dalam folder sessions
    files = list((tmp_path / "sessions").glob("*.json"))
    assert len(files) == 1
    assert files[0].parent.name == "sessions"
