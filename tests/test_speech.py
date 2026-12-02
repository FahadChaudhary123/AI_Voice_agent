"""TTS sentence streaming and the barge-in echo detector (no audio devices needed)."""
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import tts as tts_mod
from stt import EchoGate, is_echo
from tts import TextToSpeech, _clean_for_speech, _take_chunk

FIXTURE = Path(__file__).parent / "fixtures" / "echo_trace.json"


# ---------- sentence splitting ----------
def test_first_chunk_is_short_for_fast_start():
    assert _take_chunk("Sure, here it is. More text", first=True) == ("Sure, here it is.", " More text")
    assert _take_chunk("Hi! More text", first=True) is None  # too short alone: wait for more


def test_later_chunks_wait_for_longer_text():
    assert _take_chunk("Yes. No.", first=False) is None
    piece, rest = _take_chunk("This sentence is long enough to be spoken now. Next", first=False)
    assert piece.endswith("now.") and rest == " Next"


def test_urdu_full_stop_splits():
    piece, rest = _take_chunk("پاکستان کا سب سے بڑا شہر کراچی ہے۔ لاہور", first=True)
    assert piece.endswith("۔") and rest.strip() == "لاہور"


def test_long_text_without_punctuation_is_split():
    piece, rest = _take_chunk("word " * 60, first=False)
    assert len(piece) <= 221 and rest


def test_clean_for_speech():
    assert _clean_for_speech("**Bold** and [a link](http://x) `code`") == "Bold and a link code"


# ---------- speak_stream with fake synthesis/playback ----------
class FakeTTS(TextToSpeech):
    def __init__(self):
        self.tld, self.enabled = "com", True
        self._interrupt, self.interrupted, self.current_text = None, False, ""
        self._env, self._pygame = None, None
        self.played: list[str] = []
        self.on_play = None

    def _synthesize(self, text):
        return (text, None)

    def _remove(self, path):
        pass

    def _play(self, path, envelope=None):
        self.played.append(path.strip())
        if self.on_play:
            self.on_play(len(self.played))
        if self._interrupt is not None and self._interrupt.is_set():
            self.interrupted = True


def test_speak_stream_plays_sentences_in_order():
    t = FakeTTS()
    full = t.speak_stream(iter(["Hello there. ", "This is the second sentence ", "of the reply. End"]))
    assert full == "Hello there. This is the second sentence of the reply. End"
    assert t.played == ["Hello there.", "This is the second sentence of the reply.", "End"]


def test_speak_stream_stops_on_interrupt():
    t = FakeTTS()
    stop = threading.Event()
    t.on_play = lambda n: stop.set()  # user talks during the first sentence
    text = "First sentence is here. " + "Second sentence keeps going on and on. " * 5
    t.speak_stream(iter([text]), interrupt=stop)
    assert t.interrupted and len(t.played) == 1


def test_speak_stream_reraises_source_error_when_nothing_said():
    def broken():
        raise RuntimeError("all models failed")
        yield ""
    with pytest.raises(RuntimeError):
        FakeTTS().speak_stream(broken())


# ---------- echo detection ----------
def test_is_echo():
    agent = "To sleep better, keep a consistent schedule every night."
    assert is_echo("", agent)
    assert is_echo("keep a consistent schedule", agent)
    assert not is_echo("what is the capital of Pakistan", agent)
    assert not is_echo("رکو، لاہور کا موسم کیسا ہے", agent)


def _replay(gate, trace, inject=None, at=0):
    """Feed (mic, playback) levels; inject a voice envelope from block `at`. Returns flag positions."""
    flags = []
    for i, (mic, pb) in enumerate(trace):
        if inject is not None and at <= i < at + len(inject):
            mic = float(np.hypot(mic, inject[i - at]))
        if gate.update(mic, pb):
            flags.append(i)
            gate.reset()
    return flags


def test_echo_gain_stays_low_on_echo_cancelling_mic():
    """Recorded on a laptop mic array with echo cancellation: bursts must not inflate gain."""
    data = json.loads(FIXTURE.read_text())
    gate = EchoGate(floor=data["floor"])
    _replay(gate, data["trace"])
    assert gate.gain is not None and gate.gain < 0.05


def test_voice_during_playback_is_flagged_quickly():
    data = json.loads(FIXTURE.read_text())
    trace = data["trace"]
    rng = np.random.default_rng(0)
    voice = 2000 * (0.6 + 0.8 * rng.random(70))  # ~2 s of speech at a normal level
    voice[20:24] = 50                            # a short pause between words
    quiet_spot = 650  # a stretch of the trace with no echo bursts
    gate = EchoGate(floor=data["floor"])
    _replay(gate, trace[:quiet_spot])            # learn gain on the earlier echo
    flags = _replay(gate, trace[quiet_spot:quiet_spot + 70], inject=voice, at=0)
    assert flags and flags[0] <= 20              # flagged within ~600 ms


def test_gate_without_echo_cancellation_ignores_steady_echo():
    """Plain mic + speakers: echo is a steady fraction of playback; only louder speech counts."""
    rng = np.random.default_rng(1)
    playback = 5000 * (0.5 + rng.random(400))
    echo = 0.3 * playback
    gate = EchoGate(floor=600)
    assert _replay(gate, list(zip(echo, playback))) == []
    voice = np.full(40, 6000.0)
    assert _replay(gate, list(zip(echo[:40], playback[:40])), inject=voice)
