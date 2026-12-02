"""GeminiBrain with a fake client: fallback, cool-down, slow models, thinking config."""
import time
from types import SimpleNamespace

import pytest

import brain as brain_mod
from brain import GeminiBrain
from learning import LearningMemory


class FakeModels:
    """behaviour[model] = list of actions, one per call:
    "ok:<text>" stream text in two chunks; "err:<msg>" raise; "slow" sleep; "die:<text>" fail mid-stream."""

    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls = []

    def _next(self, model, config):
        self.calls.append((model, getattr(config, "thinking_config", None) is not None))
        actions = self.behaviour[model]
        return actions.pop(0) if len(actions) > 1 else actions[0]

    def generate_content_stream(self, model, contents, config):
        action = self._next(model, config)
        kind, _, arg = action.partition(":")
        if kind == "err":
            raise Exception(arg)
        if kind == "slow":
            time.sleep(1.0)
        if kind == "die":
            yield SimpleNamespace(text=arg)
            raise Exception("503 UNAVAILABLE mid-stream")
        text = arg or "slow reply"
        yield SimpleNamespace(text=text[: len(text) // 2])
        yield SimpleNamespace(text=text[len(text) // 2:])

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
