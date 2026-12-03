"""Gemini as the agent's brain.

Speed measures:
  * replies are streamed, so speech can start on the first sentence
  * minimal "thinking" (Gemini 3 models think by default, which adds seconds)
  * live info: current date/time in the prompt, a weather tool, Google Search
    when the API key has quota for it (switched off for a while when it doesn't)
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

import tools
from language import reply_instruction, script_hint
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
SEARCH_RETRY_SECONDS = 1800   # after a Google Search quota error, try search again later
MAX_TOOL_HOPS = 3             # tool calls allowed per answer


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
        self._no_search_combo: set[str] = set()  # models rejecting search + function tools together
        self._search_off_until = 0.0
        self.live_search = True                  # offer Google Search (needs quota on the key)
        self.tools_enabled = True
        self.on_tool = None                      # callback(name, args) when a tool runs
        self.clock = tools.now_text              # date/time text for the prompt (the web app passes the visitor's)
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

    def _search_on(self, model: str) -> bool:
        return (self.live_search and time.time() >= self._search_off_until
                and model not in self._no_search_combo)

    def _config(self, model: str, use_tools: bool = False, **kw) -> types.GenerateContentConfig:
        if model not in self._no_thinking_cfg:
            kw["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
        if use_tools:
            kw["tools"] = [types.Tool(function_declarations=tools.DECLARATIONS)]
            if self._search_on(model):
                kw["tools"].append(types.Tool(google_search=types.GoogleSearch()))
            kw["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
        return types.GenerateContentConfig(**kw)

    def _degrade(self, model: str, err: Exception, used_search: bool) -> bool:
        """Turn off the optional feature that most likely caused an error, so the same
        model can be retried without it. False if there is nothing left to turn off."""
        msg = str(err)
        if used_search and msg.startswith("429"):
            # free-tier keys often have no Google Search quota; try again later
            self._search_off_until = time.time() + SEARCH_RETRY_SECONDS
            return True
        if msg.startswith("400"):
            if used_search and model not in self._no_search_combo:
                self._no_search_combo.add(model)  # search + function tools not allowed together
                return True
            if model not in self._no_thinking_cfg:
                self._no_thinking_cfg.add(model)
                return True
        return False

    def _generate(self, contents, **cfg):
        errors = []
        with self._slots:
            for model in self._candidates():
                while True:
                    try:
                        resp = self.client.models.generate_content(
                            model=model, contents=contents, config=self._config(model, **cfg))
                        self.last_model = model
                        return resp
                    except Exception as e:
                        if self._degrade(model, e, used_search=False):
                            continue
                        self._cool(model, e)
                        errors.append(f"{model}: {str(e).splitlines()[0][:120]}")
                        break
        raise RuntimeError("all models failed:\n    " + "\n    ".join(errors))

    def _stream(self, model: str, contents, config, first_timeout: float | None):
        """Iterate a streamed reply as ("text", str) / ("call", Part) items.

        Raises SlowModel if nothing arrives within first_timeout. The SDK stream
        runs in a worker thread so a slow model can be abandoned.
        """
        q: queue.Queue = queue.Queue()

        def worker():
            try:
                for chunk in self.client.models.generate_content_stream(
                        model=model, contents=contents, config=config):
                    cand = chunk.candidates[0] if chunk.candidates else None
                    for part in (cand.content.parts or []) if cand and cand.content else []:
                        if part.function_call:
                            q.put(("call", part))  # keep the whole Part: Gemini 3 needs its thought signature back
                        elif part.text and not part.thought:
                            q.put(("text", part.text))
                q.put(("end", None))
            except Exception as e:
                q.put(("error", e))

        threading.Thread(target=worker, daemon=True).start()
        try:
            kind, val = q.get(timeout=first_timeout)
        except queue.Empty:
            raise SlowModel(f"slow: no response within {first_timeout:.0f}s") from None
        while True:
            if kind in ("text", "call"):
                yield kind, val
            elif kind == "error":
                raise val
            else:
                return
            kind, val = q.get()

    # ---------- conversation ----------
    def _system_instruction(self, query: str) -> str:
        learned = self.memory.build_context(query)
        search = self.live_search and time.time() >= self._search_off_until
        live = ("For news, prices, scores and other recent information, use Google Search."
                if search else
                "You can't search the web right now, so for questions about recent events answer "
                "from your own knowledge and briefly mention it may be out of date. Only call "
                "the tools you have been given.")
        base = (SYSTEM_PROMPT + " " + reply_instruction(self.language)
                + f"\n\nCurrent local date and time: {self.clock()}. "
                "For weather questions, call get_weather. " + live)
        return base + ("\n\n" + learned if learned else "")

    def remember(self, text: str, reply: str) -> None:
        self.history.extend([
            types.Content(role="user", parts=[types.Part(text=text)]),
            types.Content(role="model", parts=[types.Part(text=reply)]),
        ])
        self.history = self.history[-MAX_HISTORY_TURNS * 2:]

    def _run_tool(self, part: types.Part) -> types.Part:
        call = part.function_call
        args = dict(call.args or {})
        if self.on_tool:
            self.on_tool(call.name, args)
        return types.Part.from_function_response(name=call.name, response=tools.run(call.name, args))

    def ask_stream(self, text: str, note: str | None = None):
        """Yield the reply in pieces as Gemini produces them.

        note: extra context for this turn only (e.g. both language readings of
        what the user said); not stored in the conversation history.
        If Gemini calls a tool (e.g. get_weather), it is run and the answer continues.
        """
        if note is None and self.language == "auto":
            note = script_hint(text)
        prompt = f"{text}\n\n{note}" if note else text
        contents = self.history + [types.Content(role="user", parts=[types.Part(text=prompt)])]
        cfg = dict(system_instruction=self._system_instruction(text), temperature=0.7)
        errors = []
        with self._slots:
            candidates = self._candidates()
            for i, model in enumerate(candidates):
                last = i == len(candidates) - 1
                while True:
                    parts: list[str] = []
                    convo = list(contents)
                    used_search = self.tools_enabled and self._search_on(model)
                    timeout = None if last else FIRST_RESPONSE_SECONDS
                    try:
                        for hop in range(MAX_TOOL_HOPS + 1):
                            use_tools = self.tools_enabled and hop < MAX_TOOL_HOPS
                            calls = []
                            for kind, val in self._stream(model, convo, self._config(model, use_tools, **cfg), timeout):
                                if kind == "text":
                                    parts.append(val)
                                    yield val
                                else:
                                    calls.append(val)
                            if not calls:
                                break
                            convo.append(types.Content(role="model", parts=calls))
                            convo.append(types.Content(role="user", parts=[self._run_tool(c) for c in calls]))
                            timeout = None  # this model is responding; don't abandon it mid-answer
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
                        if self._degrade(model, e, used_search):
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
