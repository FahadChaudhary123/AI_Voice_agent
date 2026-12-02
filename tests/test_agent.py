"""VoiceAgent flow with fake brain / speech devices."""
import threading
import time

import pytest

import agent as agent_mod
import config as config_mod


class FakeBrain:
    def __init__(self, api_key, model, memory, *a, **k):
        self.memory, self.model, self.last_model = memory, model, model
        self.language = "auto"
        self.asked: list[str] = []
        self.remembered: list[tuple[str, str]] = []

    def ask_stream(self, text, note=None):
        self.asked.append(text)
        self.notes = getattr(self, "notes", []) + [note]
        yield f"Answer to {text}."

    def remember(self, text, reply):
        self.remembered.append((text, reply))

    def warm_up(self): pass
    def reset(self): pass
    def extract_facts(self, turns): return []


class FakeTTS:
    def __init__(self, *a, **k):
        self.enabled, self.interrupted, self.current_text = True, False, ""
        self.said: list[str] = []
        self.interrupt_next = False

    def speak(self, text):
        self.said.append(text)

    def speak_stream(self, chunks, on_text=None, interrupt=None):
        text = "".join(chunks)
        self.said.append(text)
        self.interrupted = self.interrupt_next
        return text

    def playback_level(self):
        return 0.0


class FakeSTT:
    def __init__(self, language, silence, *a):
        self.language, self.last_language = language, "en"
        self.alternatives: dict[str, str] = {}
        self.threshold = 400.0
        self.heard: list[str] = []
        self.initial_frames_seen = []

    def calibrate(self): pass

    def listen_utterance(self, initial_frames=None, **k):
        self.initial_frames_seen.append(initial_frames)
        return self.heard.pop(0)


class FakeMonitor:
    def __init__(self, *a, **k):
        self.triggered = threading.Event()
        self.frames = ["user-audio"]

    def start(self): return self
    def stop(self): pass


@pytest.fixture
def agent(tmp_path, monkeypatch):
    real_load = config_mod.load_config

    def load():
        c = real_load()
        c.data_dir, c.wake_word, c.follow_up_seconds = tmp_path, "hey assistant", 8
        c.language, c.barge_in, c.auto_learn_every = "auto", True, 0
        return c
    monkeypatch.setattr(agent_mod, "load_config", load)
    monkeypatch.setattr(agent_mod, "GeminiBrain", FakeBrain)
    monkeypatch.setattr(agent_mod, "TextToSpeech", FakeTTS)
    monkeypatch.setattr(agent_mod, "SpeechToText", FakeSTT)
    monkeypatch.setattr(agent_mod, "BargeInMonitor", FakeMonitor)
    return agent_mod.VoiceAgent("text")


# ---------- voice commands ----------
@pytest.mark.parametrize("phrase,mode", [
    ("switch to push to talk mode", "ptt"), ("Switch to continuous mode.", "continuous"),
    ("go to text mode", "text"), ("switch to hands-free", "continuous")])
def test_voice_mode_switch(agent, phrase, mode):
    agent.handle(phrase, spoken=True)
    assert agent.mode == mode


@pytest.mark.parametrize("phrase,lang", [("switch to urdu", "ur"), ("speak english", "en"), ("use auto language", "auto")])
def test_voice_language_switch(agent, phrase, lang):
    agent.handle(phrase, spoken=True)
    assert agent.brain.language == lang and agent.stt.language == lang


def test_learning_commands(agent):
    agent.handle("Remember that I live in Lahore", spoken=True)
    assert agent.memory.facts() == ["I live in Lahore"]
    agent.handle("What is 15% of 2400?", spoken=False)
    agent.handle("correction, it is 360", spoken=True)
    assert agent.memory.data["examples"][0]["assistant"] == "it is 360"
    agent.handle("good answer", spoken=True)
    assert agent.memory.data["examples"][0]["source"] == "liked"
    agent.handle("forget Lahore", spoken=True)
    assert agent.memory.facts() == []


def test_typed_commands_are_not_voice_commands(agent):
    agent.handle("remember that this is just a question", spoken=False)
    assert agent.brain.asked == ["remember that this is just a question"]


def test_quit_by_voice(agent):
    agent.handle("goodbye", spoken=True)
    assert agent.running is False


# ---------- wake word ----------
def _continuous(agent):
    agent.switch_mode("continuous", announce=False)
    agent.continuous_step()  # calibrates, then listens once


def test_ignores_speech_without_wake_word(agent):
    agent.stt.heard = ["what's the weather"]
    _continuous(agent)
    assert agent.brain.asked == []


def test_wake_word_with_request(agent):
    agent.stt.heard = ["hey assistant what's the weather"]
    _continuous(agent)
    assert agent.brain.asked == ["what's the weather"]


def test_wake_word_alone_then_request(agent):
    agent.stt.heard = ["hey assistant", "what's the weather"]
    _continuous(agent)
    assert agent.tts.said == ["Yes?"]
    agent.continuous_step()
    assert agent.brain.asked == ["what's the weather"]


def test_follow_up_window(agent):
    agent.stt.heard = ["hey assistant tell me a joke", "another one", "and one more"]
    _continuous(agent)
    agent.continuous_step()
    assert agent.brain.asked == ["tell me a joke", "another one"]
    agent.awake_until = time.time() - 1  # window expired
    agent.continuous_step()
    assert len(agent.brain.asked) == 2


def test_wake_word_found_in_other_language_alternative(agent):
    agent.stt.heard = ["ہے اسسٹنٹ موسم"]
    agent.stt.alternatives = {"ur": "ہے اسسٹنٹ موسم", "en": "hey assistant the weather"}
    _continuous(agent)
    assert agent.brain.asked == ["the weather"]


def test_wake_word_off(agent):
    agent.command("/wake off")
    agent.stt.heard = ["what's the weather"]
    _continuous(agent)
    assert agent.brain.asked == ["what's the weather"]


# ---------- barge-in ----------
def test_barge_in_hands_audio_to_next_listen(agent):
    agent.stt.heard = ["hey assistant tell me a long story", "actually stop"]
    agent.tts.interrupt_next = True
    _continuous(agent)
    assert agent.pending_frames == ["user-audio"]
    assert agent.brain.remembered[-1][1].endswith("[interrupted by the user]")
    agent.tts.interrupt_next = False
    agent.continuous_step()  # no wake word needed: still in the conversation
    assert agent.stt.initial_frames_seen[-1] == ["user-audio"]
    assert agent.brain.asked[-1] == "actually stop"


def test_no_barge_in_monitor_in_text_mode(agent, monkeypatch):
    started = []
    monkeypatch.setattr(agent_mod, "BargeInMonitor", lambda *a, **k: started.append(1))
    agent.handle("hello", spoken=False)
    assert started == []


def test_auto_language_passes_both_readings(agent):
    agent.command("/wake off")
    agent.stt.heard = ["کین یو ٹیل می اباؤٹ دا ویدر"]
    agent.stt.alternatives = {"ur": "کین یو ٹیل می اباؤٹ دا ویدر", "en": "can you tell me about the weather"}
    _continuous(agent)
    assert 'as English: "can you tell me about the weather"' in agent.brain.notes[-1]


def test_voice_command_found_in_other_reading(agent):
    agent.command("/wake off")
    agent.stt.heard = ["سوئچ ٹو ٹیکسٹ موڈ"]
    agent.stt.alternatives = {"ur": "سوئچ ٹو ٹیکسٹ موڈ", "en": "switch to text mode"}
    _continuous(agent)
    assert agent.mode == "text" and agent.brain.asked == []
