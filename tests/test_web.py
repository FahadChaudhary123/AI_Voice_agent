"""Web server (api/index.py) with a fake brain: no network calls."""
import json

import pytest

flask = pytest.importorskip("flask")
from api import index as web  # noqa: E402


class FakeBrain:
    def __init__(self, reply=("Hello ", "there."), fail=None):
        self.reply, self.fail = reply, fail
        self.history, self.on_tool, self.last_model = [], None, "fake-model"
        self._search_off_until = 0.0
        self.asked = None

    def ask_stream(self, text, note=None):
        self.asked = (text, note, list(self.history))
        if self.on_tool:
            self.on_tool("get_weather", {"city": "Lahore"})
        yield from self.reply
        if self.fail:
            raise RuntimeError(self.fail)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("ACCESS_CODE", raising=False)
    return web.app.test_client()


def events(resp):
    return [json.loads(line) for line in resp.get_data(as_text=True).splitlines() if line.strip()]


def test_chat_streams_tool_text_and_done(client, monkeypatch):
    fake = FakeBrain()
    monkeypatch.setattr(web, "make_brain", lambda *a: fake)
    resp = client.post("/api/chat", json={"text": "hi", "history": [
        {"role": "user", "text": "earlier"}, {"role": "model", "text": "reply"}, {"role": "system", "text": "x"}]})
    evs = events(resp)
    assert evs[0] == {"type": "tool", "name": "get_weather", "args": {"city": "Lahore"}}
    assert "".join(e["text"] for e in evs if e["type"] == "text") == "Hello there."
    assert evs[-1] == {"type": "done", "model": "fake-model"}
    assert len(fake.asked[2]) == 2  # unknown roles dropped from the history


def test_chat_error_after_partial_reply_is_reported(client, monkeypatch):
    monkeypatch.setattr(web, "make_brain", lambda *a: FakeBrain(reply=("Part",), fail="all models failed"))
    evs = events(client.post("/api/chat", json={"text": "hi"}))
    assert evs[-1]["type"] == "error" and "all models failed" in evs[-1]["message"]


def test_empty_message_rejected(client):
    assert client.post("/api/chat", json={"text": "  "}).status_code == 400


def test_access_code_required_when_set(client, monkeypatch):
    monkeypatch.setenv("ACCESS_CODE", "secret")
    assert client.post("/api/ping").status_code == 401
    assert client.post("/api/ping", headers={"X-Access-Code": "wrong"}).status_code == 401
    assert client.post("/api/ping", headers={"X-Access-Code": "secret"}).status_code == 200


def test_browser_memory_ignores_malformed_entries():
    mem = web.BrowserMemory({"facts": [{"text": "Lives in Lahore", "source": "user"}, "junk", {"text": 5}],
                             "examples": [{"user": "q", "assistant": "a"}, {"user": "q"}]})
    assert mem.facts() == ["Lives in Lahore"]
    assert len(mem.data["examples"]) == 1
    assert "Lives in Lahore" in mem.build_context("where do I live")
    mem.add_fact("Prefers short answers")  # must not try to write a file
    assert web.BrowserMemory(None).facts() == []


def test_visitor_clock_used_in_prompt(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")  # no request is made
    b = web.make_brain(web.BrowserMemory({}), "en", "Friday, 01 January 2027, 09:00 am (UTC+5)")
    assert "Friday, 01 January 2027, 09:00 am (UTC+5)" in b._system_instruction("hi")
