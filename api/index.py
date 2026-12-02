"""Web version of the agent: a small Flask app that Vercel runs as a serverless function.

The browser does the listening (its own speech recognition) and plays the audio;
this server does the thinking (Gemini, via the same brain.py as the desktop app)
and the voice (gTTS). Vercel has no permanent disk, so the learned memory
(facts and examples) lives in the visitor's browser and is sent with each request.

Endpoints (all POST, JSON in):
  /api/chat   {text, note?, history, memory, language, clock}  -> NDJSON stream of
              {"type":"tool"|"text"|"done"|"error", ...}
  /api/tts    {text}                                           -> audio/mpeg
  /api/learn  {turns, memory}                                  -> {"facts": [...]}
  /api/ping   {}                                               -> {"ok": true}  (checks the access code)

Environment: GEMINI_API_KEY, GEMINI_MODEL, GEMINI_FALLBACK_MODELS, and optionally
ACCESS_CODE. When ACCESS_CODE is set, every request must send it in the
X-Access-Code header, so strangers who find the URL can't use up your Gemini quota.

Run locally:  python api/index.py   (then open http://localhost:8000)
"""
import hmac
import io
import json
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flask import Flask, Response, jsonify, request, send_from_directory  # noqa: E402
from google.genai import types  # noqa: E402
from gtts import gTTS  # noqa: E402

import brain as brain_module  # noqa: E402
from brain import GeminiBrain  # noqa: E402
from language import LANGS, script_language  # noqa: E402
from learning import LearningMemory  # noqa: E402

MAX_TEXT = 2000        # characters per message
MAX_TTS_TEXT = 400     # characters per spoken piece
MAX_HISTORY = 24       # messages of history accepted from the browser
MAX_FACTS, MAX_EXAMPLES = 200, 200

app = Flask(__name__, static_folder=None)


class BrowserMemory(LearningMemory):
    """LearningMemory filled from the browser's copy; nothing is written to disk."""

    def __init__(self, data: dict | None):
        self._lock = threading.Lock()
        data = data if isinstance(data, dict) else {}
        self.data = {
            "facts": [f for f in data.get("facts", [])[-MAX_FACTS:]
                      if isinstance(f, dict) and isinstance(f.get("text"), str)],
            "examples": [e for e in data.get("examples", [])[-MAX_EXAMPLES:]
                         if isinstance(e, dict) and isinstance(e.get("user"), str)
                         and isinstance(e.get("assistant"), str)],
        }

    def _save(self) -> None:
        pass

    def log_turn(self, *a, **kw) -> None:
        pass


# Shared between requests on a warm instance, so a failing model is skipped by
# later requests too (each request gets its own brain: conversations differ).
_shared = {"client": None, "cooldown": {}, "no_thinking": set(), "no_search": set(), "search_off": [0.0]}


def make_brain(memory: LearningMemory, language: str, clock: str | None) -> GeminiBrain:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set on the server.")
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
    fallbacks = [m.strip() for m in os.environ.get("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
    b = GeminiBrain(key, model, memory, fallback_models=fallbacks, max_concurrent=1)
    if _shared["client"] is None:
        _shared["client"] = b.client
    b.client = _shared["client"]
    b._cooldown, b._no_thinking_cfg, b._no_search_combo = (
        _shared["cooldown"], _shared["no_thinking"], _shared["no_search"])
    b._search_off_until = _shared["search_off"][0]
    b.language = language if language in LANGS else "auto"
    if clock:
        b.clock = lambda: clock[:80]
    return b


def _save_shared(b: GeminiBrain) -> None:
    _shared["search_off"][0] = max(_shared["search_off"][0], b._search_off_until)


def _history(items) -> list[types.Content]:
    out = []
    for m in (items or [])[-MAX_HISTORY:]:
        if not isinstance(m, dict) or m.get("role") not in ("user", "model"):
            continue
        text = str(m.get("text", ""))[:MAX_TEXT]
        if text.strip():
            out.append(types.Content(role=m["role"], parts=[types.Part(text=text)]))
    return out


@app.before_request
def check_access():
    if request.path in ("/", "/index.html") or not request.path.startswith("/api/"):
        return None
    code = os.environ.get("ACCESS_CODE", "")
    if code and not hmac.compare_digest(request.headers.get("X-Access-Code", ""), code):
        return jsonify(error="access code needed"), 401
    return None


@app.post("/api/ping")
def ping():
    return jsonify(ok=True, model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash"))


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    text = str(body.get("text", "")).strip()[:MAX_TEXT]
    if not text:
        return jsonify(error="empty message"), 400
    note = body.get("note")
    note = str(note)[:MAX_TEXT] if note else None
    try:
        b = make_brain(BrowserMemory(body.get("memory")), str(body.get("language", "auto")), body.get("clock"))
    except RuntimeError as e:
        return jsonify(error=str(e)), 500
    b.history = _history(body.get("history"))
    events: list[dict] = []
    b.on_tool = lambda name, args: events.append({"type": "tool", "name": name, "args": args})

    def stream():
        try:
            for piece in b.ask_stream(text, note=note):
                while events:
                    yield json.dumps(events.pop(0), ensure_ascii=False) + "\n"
                yield json.dumps({"type": "text", "text": piece}, ensure_ascii=False) + "\n"
            yield json.dumps({"type": "done", "model": b.last_model}) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "message": str(e).splitlines()[0][:300]}) + "\n"
        finally:
            _save_shared(b)

    return Response(stream(), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.post("/api/tts")
def tts():
    body = request.get_json(silent=True) or {}
    text = str(body.get("text", "")).strip()[:MAX_TTS_TEXT]
    if not text:
        return jsonify(error="empty text"), 400
    lang = script_language(text)
    tld = os.environ.get("TTS_TLD", "com") if lang == "en" else "com"
    buf = io.BytesIO()
    try:
        gTTS(text=text, lang=lang, tld=tld).write_to_fp(buf)
    except Exception as e:
        return jsonify(error=f"speech failed: {str(e)[:200]}"), 502
    return Response(buf.getvalue(), mimetype="audio/mpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/learn")
def learn():
    body = request.get_json(silent=True) or {}
    turns = [(str(t[0])[:MAX_TEXT], str(t[1])[:MAX_TEXT]) for t in (body.get("turns") or [])[-12:]
             if isinstance(t, (list, tuple)) and len(t) == 2]
    if not turns:
        return jsonify(facts=[])
    try:
        b = make_brain(BrowserMemory(body.get("memory")), "auto", None)
        facts = b.extract_facts(turns)
    except Exception as e:
        return jsonify(error=str(e).splitlines()[0][:300]), 502
    return jsonify(facts=facts[:10])


@app.post("/api/system-prompt")
def system_prompt():
    """The base instruction, for building a fine-tuning dataset in the browser."""
    return jsonify(prompt=brain_module.SYSTEM_PROMPT)


# Local development only: on Vercel the files in public/ are served directly.
@app.get("/")
@app.get("/<path:name>")
def static_files(name: str = "index.html"):
    return send_from_directory(ROOT / "public", name)


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    port = int(os.environ.get("PORT", "8000"))
    print(f"Open http://localhost:{port}")
    app.run(host="127.0.0.1", port=port, threaded=True)
