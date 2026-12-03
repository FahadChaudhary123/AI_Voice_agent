"""GeminiBrain with a fake client: fallback, cool-down, slow models, thinking config."""
import time
from types import SimpleNamespace

import pytest

import brain as brain_mod
from brain import GeminiBrain
from learning import LearningMemory


def _chunk(text=None, call=None):
    part = SimpleNamespace(text=text, thought=None, function_call=call)
    return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))], text=text)


class FakeModels:
    """behaviour[model] = list of actions, one per call:
    "ok:<text>" stream text in two chunks; "err:<msg>" raise; "slow" sleep; "die:<text>" fail mid-stream;
    "call:<city>" ask for get_weather(city)."""

    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls = []
        self.configs = []
        self.contents = []

    def _next(self, model, config):
        self.calls.append((model, getattr(config, "thinking_config", None) is not None))
        tools = getattr(config, "tools", None) or []
        self.configs.append({"search": any(t.google_search for t in tools), "functions": any(t.function_declarations for t in tools)})
        actions = self.behaviour[model]
        return actions.pop(0) if len(actions) > 1 else actions[0]

    def generate_content_stream(self, model, contents, config):
        self.contents.append(list(contents))
        action = self._next(model, config)
        kind, _, arg = action.partition(":")
        if kind == "err":
            raise Exception(arg)
        if kind == "slow":
            time.sleep(1.0)
        if kind == "die":
            yield _chunk(arg)
            raise Exception("503 UNAVAILABLE mid-stream")
        if kind == "call":
            yield _chunk(call=SimpleNamespace(name="get_weather", args={"city": arg}))
            return
        text = arg or "slow reply"
        yield _chunk(text[: len(text) // 2])
        yield _chunk(text[len(text) // 2:])

    def generate_content(self, model, contents, config):
        return SimpleNamespace(text="".join(c.text for c in self.generate_content_stream(model, contents, config)))


@pytest.fixture
def make_brain(tmp_path, monkeypatch):
    monkeypatch.setattr(brain_mod, "FIRST_RESPONSE_SECONDS", 0.3)

    def make(behaviour, models=("main", "fb1", "fb2")):
        b = GeminiBrain("key", models[0], LearningMemory(tmp_path), fallback_models=list(models[1:]))
        b.client = SimpleNamespace(models=FakeModels(behaviour))
        return b
    return make


def test_streams_and_remembers(make_brain):
    b = make_brain({"main": ["ok:Hello there"]})
    assert list(b.ask_stream("hi")) == ["Hello", " there"]
    assert b.last_model == "main"
    assert [c.parts[0].text for c in b.history] == ["hi", "Hello there"]


def test_falls_back_and_cools_down_failing_model(make_brain):
    b = make_brain({"main": ["err:503 UNAVAILABLE"], "fb1": ["ok:from fallback"]})
    assert b.ask("q1") == "from fallback"
    assert b.last_model == "fb1"
    b.ask("q2")
    # second question skips the cooling model entirely
    assert [m for m, _ in b.client.models.calls] == ["main", "fb1", "fb1"]


def test_quota_error_cools_longer(make_brain):
    b = make_brain({"main": ["err:429 RESOURCE_EXHAUSTED"], "fb1": ["ok:x"]})
    b.ask("q")
    assert b._cooldown["main"] - time.time() > 100


def test_slow_model_abandoned(make_brain):
    b = make_brain({"main": ["slow"], "fb1": ["ok:quick answer"]})
    start = time.time()
    assert b.ask("q") == "quick answer"
    assert time.time() - start < 0.9  # didn't wait for the slow model
    assert "main" in b._cooldown


def test_last_model_gets_full_wait(make_brain):
    b = make_brain({"main": ["slow"]}, models=("main",))
    assert b.ask("q") == "slow reply"


def test_thinking_config_rejected_retries_without(make_brain):
    b = make_brain({"main": ["err:400 INVALID_ARGUMENT", "ok:fine"]})
    b.live_search = False
    assert b.ask("q") == "fine"
    assert b.client.models.calls == [("main", True), ("main", False)]
    assert "main" not in b._cooldown


def test_mid_stream_failure_keeps_partial(make_brain):
    b = make_brain({"main": ["die:Partial answer"]})
    assert b.ask("q") == "Partial answer"
    assert b.history[-1].parts[0].text == "Partial answer"


def test_all_models_fail(make_brain):
    b = make_brain({"main": ["err:503 a"], "fb1": ["err:503 b"], "fb2": ["err:404 c"]})
    with pytest.raises(RuntimeError, match="all models failed"):
        b.ask("q")
    assert b.history == []


def test_system_instruction_includes_language_and_learning(make_brain):
    b = make_brain({"main": ["ok:x"]})
    b.memory.add_fact("my name is Ali")
    b.language = "ur"
    sysi = b._system_instruction("hello")
    assert "Urdu script" in sysi and "my name is Ali" in sysi


# ---------- live info ----------
def test_weather_tool_call_runs_and_answer_continues(make_brain, monkeypatch):
    import tools
    monkeypatch.setitem(tools.FUNCTIONS, "get_weather", lambda city: {"place": city, "now": {"temperature_c": 21}})
    seen = []
    b = make_brain({"main": ["call:Lahore", "ok:It is 21 degrees in Lahore."]})
    b.on_tool = lambda name, args: seen.append((name, args))
    assert b.ask("weather in Lahore?") == "It is 21 degrees in Lahore."
    assert seen == [("get_weather", {"city": "Lahore"})]
    second_request = b.client.models.contents[1]
    assert second_request[-1].parts[0].function_response.response["now"]["temperature_c"] == 21
    assert len(b.history) == 2  # tool traffic isn't kept in history


def test_search_quota_error_turns_search_off_not_the_model(make_brain):
    b = make_brain({"main": ["err:429 RESOURCE_EXHAUSTED", "ok:answer without search"]})
    assert b.ask("news?") == "answer without search"
    assert b.client.models.configs[0]["search"] and not b.client.models.configs[1]["search"]
    assert "main" not in b._cooldown and b._search_off_until > time.time() + 1000
    b.ask("again")  # search stays off for a while: no wasted request
    assert not b.client.models.configs[2]["search"]


def test_search_and_functions_combination_rejected(make_brain):
    b = make_brain({"main": ["err:400 tools combination unsupported", "ok:fine"]})
    assert b.ask("q") == "fine"
    assert "main" in b._no_search_combo and b.client.models.configs[1]["functions"]


def test_system_prompt_has_current_date(make_brain):
    b = make_brain({"main": ["ok:x"]})
    assert time.strftime("%Y") in b._system_instruction("what day is it")


def test_auto_mode_adds_english_hint_to_latin_text(make_brain):
    b = make_brain({"main": ["ok:Your name is Fahad"]})
    b.language = "auto"
    b.ask("What is my name?")
    b.ask("میرا نام کیا ہے؟")
    first, second = (c[-1].parts[0].text for c in b.client.models.contents)
    assert "reply in English" in first
    assert second == "میرا نام کیا ہے؟"
    assert b.history[0].parts[0].text == "What is my name?"  # the hint isn't kept in history
