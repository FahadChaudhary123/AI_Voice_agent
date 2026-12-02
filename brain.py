"""Gemini as the agent's brain.

Speed measures:
  * replies are streamed, so speech can start on the first sentence
  * minimal "thinking" (Gemini 3 models think by default, which adds seconds)
  * a model that is overloaded (503), out of quota (429), timing out, or simply
    slow to start answering (FIRST_RESPONSE_SECONDS) is skipped for a cool-down
    period instead of being retried on every turn
"""
import json
import os
import queue
import threading
import time

from google import genai
from google.genai import types

from language import reply_instruction
from learning import LearningMemory

SYSTEM_PROMPT = (
    "You are a helpful voice assistant. Your replies are usually read aloud, so keep "
    "them conversational and concise (1-4 sentences) unless the user asks for detail. "
    "Avoid markdown, tables and long lists in spoken replies. If you are unsure, say so."
)

MAX_HISTORY_TURNS = 12
REQUEST_TIMEOUT_MS = 20_000
COOLDOWN_SECONDS = {"404": 3600, "429": 120, "default": 60}
# A model that hasn't started answering by then is abandoned for the next one
# (the last model in the list always gets the full REQUEST_TIMEOUT_MS).
FIRST_RESPONSE_SECONDS = float(os.getenv("FIRST_RESPONSE_SECONDS", "5"))


class SlowModel(Exception):
    pass


class GeminiBrain:
    def __init__(self, api_key: str, model: str, memory: LearningMemory,
                 use_vertex: bool = False, project: str = "", location: str = "us-central1",
                 fallback_models: list[str] | None = None, max_concurrent: int = 2):
        # attempts=1: no hidden SDK retries; we move to the next model instead.
        http = types.HttpOptions(timeout=REQUEST_TIMEOUT_MS,
                                 retry_options=types.HttpRetryOptions(attempts=1))
        if use_vertex:  # needed to call a model you fine-tuned on Vertex AI
            self.client = genai.Client(vertexai=True, project=project, location=location, http_options=http)
        else:
            self.client = genai.Client(api_key=api_key, http_options=http)
        self.model = model
        self.models = [model] + [m for m in (fallback_models or []) if m != model]
        self.last_model = model
        self._slots = threading.Semaphore(max(1, max_concurrent))
        self._cooldown: dict[str, float] = {}
        self._no_thinking_cfg: set[str] = set()  # models that reject thinking_level
        self.memory = memory
        self.language = "auto"  # en | ur | auto; set by the agent
        self.history: list[types.Content] = []

    # ---------- model selection ----------
    def _candidates(self) -> list[str]:
        now = time.time()
        ready = [m for m in self.models if self._cooldown.get(m, 0) <= now]
        return ready or list(self.models)  # everything cooling down: try anyway

    def _cool(self, model: str, err: Exception) -> None:
        msg = str(err)
        secs = next((v for k, v in COOLDOWN_SECONDS.items() if msg.startswith(k)), COOLDOWN_SECONDS["default"])
        self._cooldown[model] = time.time() + secs

    def _config(self, model: str, **kw) -> types.GenerateContentConfig:
        if model not in self._no_thinking_cfg:
            kw["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
        return types.GenerateContentConfig(**kw)

    def _thinking_rejected(self, model: str, err: Exception) -> bool:
        """First 400 from a model: assume it doesn't support thinking_level, retry without it."""
        if str(err).startswith("400") and model not in self._no_thinking_cfg:
            self._no_thinking_cfg.add(model)
            return True
        return False

    def _generate(self, contents, **cfg):
        errors = []
        with self._slots:
            for model in self._candidates():
                for _ in range(2):
                    try:
                        resp = self.client.models.generate_content(
                            model=model, contents=contents, config=self._config(model, **cfg))
                        self.last_model = model
                        return resp
                    except Exception as e:
                        if self._thinking_rejected(model, e):
                            continue
                        self._cool(model, e)
                        errors.append(f"{model}: {str(e).splitlines()[0][:120]}")
                        break
        raise RuntimeError("all models failed:\n    " + "\n    ".join(errors))

    def _stream(self, model: str, contents, config, first_timeout: float | None):
        """Iterate a streamed reply; raise SlowModel if nothing arrives within first_timeout.

        The SDK stream runs in a worker thread so a slow model can be abandoned.
        """
        q: queue.Queue = queue.Queue()

        def worker():
            try:
                for chunk in self.client.models.generate_content_stream(
                        model=model, contents=contents, config=config):
                    if chunk.text:
                        q.put(("text", chunk.text))
                q.put(("end", None))
            except Exception as e:
                q.put(("error", e))

        threading.Thread(target=worker, daemon=True).start()
        try:
            kind, val = q.get(timeout=first_timeout)
        except queue.Empty:
            raise SlowModel(f"slow: no response within {first_timeout:.0f}s") from None
        while True:
            if kind == "text":
                yield val
            elif kind == "error":
                raise val
            else:
                return
            kind, val = q.get()

    # ---------- conversation ----------
    def _system_instruction(self, query: str) -> str:
        learned = self.memory.build_context(query)
        base = SYSTEM_PROMPT + " " + reply_instruction(self.language)
        return base + ("\n\n" + learned if learned else "")

    def remember(self, text: str, reply: str) -> None:
        self.history.extend([
            types.Content(role="user", parts=[types.Part(text=text)]),
            types.Content(role="model", parts=[types.Part(text=reply)]),
        ])
        self.history = self.history[-MAX_HISTORY_TURNS * 2:]

    def ask_stream(self, text: str, note: str | None = None):
        """Yield the reply in pieces as Gemini produces them.

        note: extra context for this turn only (e.g. both language readings of
        what the user said); not stored in the conversation history.
        """
        prompt = f"{text}\n\n{note}" if note else text
        contents = self.history + [types.Content(role="user", parts=[types.Part(text=prompt)])]
        cfg = dict(system_instruction=self._system_instruction(text), temperature=0.7)
        errors = []
        with self._slots:
            candidates = self._candidates()
            for i, model in enumerate(candidates):
                first_timeout = FIRST_RESPONSE_SECONDS if i < len(candidates) - 1 else None
                for _ in range(2):
                    parts: list[str] = []
                    try:
                        for piece in self._stream(model, contents, self._config(model, **cfg), first_timeout):
                            parts.append(piece)
                            yield piece
                        if not "".join(parts).strip():
                            raise RuntimeError("empty response")
                        self.last_model = model
                        self.remember(text, "".join(parts).strip())
                        return
                    except Exception as e:
                        if parts:  # failed mid-reply: keep what was said
                            self.last_model = model
                            self.remember(text, "".join(parts).strip())
                            return
                        if self._thinking_rejected(model, e):
                            continue
                        self._cool(model, e)
                        errors.append(f"{model}: {str(e).splitlines()[0][:120]}")
                        break
        raise RuntimeError("all models failed:\n    " + "\n    ".join(errors))

    def warm_up(self) -> None:
        """Background check at startup: find an overloaded main model before the user
        speaks (so the first question doesn't pay for the failure) and open the connection."""
        def probe():
            start = time.time()
            try:
                self._generate("Reply with: ok", max_output_tokens=5)
            except Exception:
                return
            if self.last_model == self.model and time.time() - start > FIRST_RESPONSE_SECONDS:
                self._cooldown[self.model] = time.time() + COOLDOWN_SECONDS["default"]
        threading.Thread(target=probe, daemon=True).start()

    def ask(self, text: str) -> str:
        return "".join(self.ask_stream(text)).strip()

    def reset(self) -> None:
        self.history.clear()

    def extract_facts(self, turns: list[tuple[str, str]]) -> list[str]:
        """Ask Gemini which durable facts/preferences the user revealed."""
        transcript = "\n".join(f"User: {u}\nAssistant: {a}" for u, a in turns)
        known = "\n".join(f"- {f}" for f in self.memory.facts()) or "(none)"
        prompt = (
            "From this conversation, extract lasting facts about the user or preferences for "
            "how the assistant should respond (name, location, interests, preferred answer "
            "style, recurring tasks, vocabulary they use). Skip one-off questions and anything "
            "already known. Write each as a short third-person statement, e.g. "
            "'The user prefers metric units'. Return a JSON array of strings, [] if none.\n\n"
            f"Already known:\n{known}\n\nConversation:\n{transcript}"
        )
        resp = self._generate(prompt, response_mime_type="application/json", temperature=0.2)
        try:
            facts = json.loads(resp.text or "[]")
            return [f for f in facts if isinstance(f, str) and f.strip()]
        except json.JSONDecodeError:
            return []
