"""Uji penerjemah LLM lokal (API OpenAI-compatible) tanpa server sungguhan."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from server.config import Settings  # noqa: E402
from server.translate import create_translator  # noqa: E402
from server.translate.openai_compat import LlmTranslator, _base  # noqa: E402
from server.translate.prompt import build_user, clean_output  # noqa: E402


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeHttpx:
    """Meniru httpx: GET /v1/models dan POST /v1/chat/completions."""

    def __init__(self, reply="Terjemahan kitab.", models=("qwen2.5-7b-instruct",)):
        self.reply = reply
        self.models = list(models)
        self.calls: list[tuple[str, dict]] = []
        self.fail = False

    def get(self, url, **kwargs):
        if self.fail:
            raise ConnectionError("server mati")
        return FakeResponse({"data": [{"id": m} for m in self.models]})

    def post(self, url, json=None, **kwargs):
        if self.fail:
            raise ConnectionError("server mati")
        self.calls.append((url, json))
        return FakeResponse({"choices": [{"message": {"content": self.reply}}]})


def make(settings: Settings | None = None, fake: FakeHttpx | None = None) -> tuple[LlmTranslator, FakeHttpx]:
    t = LlmTranslator(settings or Settings(translator="llm"))
    fake = fake or FakeHttpx()
    t._httpx = fake
    return t, fake


def test_base_url_normalization():
    assert _base("http://127.0.0.1:8080/") == "http://127.0.0.1:8080"
    assert _base("http://127.0.0.1:8080/v1/") == "http://127.0.0.1:8080"


def test_ping_and_models():
    t, _ = make()
    assert t.ping() is True
    assert t.models() == ["qwen2.5-7b-instruct"]


def test_ping_false_when_server_down():
    t, fake = make()
    fake.fail = True
    assert t.ping() is False


def test_translate_posts_chat_completions():
    t, fake = make()
    out = t.translate("الحمد لله")
    assert out == "Terjemahan kitab."
    url, payload = fake.calls[0]
    assert url.endswith("/v1/chat/completions")
    assert payload["messages"][0]["role"] == "system"
    assert "fikih" in payload["messages"][0]["content"]
    assert payload["messages"][1]["content"] == "الحمد لله"
    assert payload["stream"] is False


def test_translate_sends_context():
    t, fake = make()
    t.translate("الحمد لله", context=["kalimat pertama", "kalimat kedua"])
    _url, payload = fake.calls[0]
    assert "Konteks sebelumnya" in payload["messages"][1]["content"]
    assert payload["messages"][1]["content"].rstrip().endswith("الحمد لله")


def test_translate_empty_text_no_call():
    t, fake = make()
    assert t.translate("   ") == ""
    assert fake.calls == []


def test_translate_survives_dead_server():
    t, fake = make()
    fake.fail = True
    assert t.translate("الحمد لله") == ""      # jangan gagalkan transkripsi


def test_clean_output_strips_wrappers():
    assert clean_output("Terjemahan: Segala puji bagi Allah", "id") == "Segala puji bagi Allah"
    assert clean_output("```\nSegala puji\n```", "id") == "Segala puji"
    assert clean_output("KOSONG", "id") == ""
    assert clean_output("Berikut terjemahannya: Segala puji", "id") == "Segala puji"


def test_clean_output_applies_indonesian_fixups():
    # post_edit merapikan ejaan tidak baku → baku (hadits → hadis)
    assert "hadits" not in clean_output("Hadits ini sahih", "id").lower()


def test_build_user_without_context():
    assert build_user("نص") == "نص"


def test_factory_returns_llm_when_available(monkeypatch):
    import server.translate.openai_compat as oc

    monkeypatch.setattr(oc.LlmTranslator, "ping", lambda self: True)
    t = create_translator(Settings(translator="llm"))
    assert t.name == "llm"


def test_factory_off_when_llm_missing(monkeypatch):
    import server.translate.openai_compat as oc

    monkeypatch.setattr(oc.LlmTranslator, "ping", lambda self: False)
    assert create_translator(Settings(translator="llm")).name == "none"
