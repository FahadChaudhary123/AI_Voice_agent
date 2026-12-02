"""WhisperEngine logic with a fake model (no download, no CPU-heavy inference)."""
from types import SimpleNamespace

import numpy as np

from whisper_engine import WhisperEngine


class FakeWhisper:
    """results[language or None] = (text, detected_language, all_probs, no_speech_prob)"""

    def __init__(self, results):
        self.results, self.calls = results, []

    def transcribe(self, audio, language=None, **kw):
        self.calls.append(language)
        text, detected, probs, no_speech = self.results[language]
        segs = [SimpleNamespace(text=" " + text, no_speech_prob=no_speech)] if text else []
        return iter(segs), SimpleNamespace(language=detected, all_language_probs=probs)


def engine(results):
    e = WhisperEngine("tiny")
    e._model = FakeWhisper(results)
    e._ready.set()
    return e


PCM = np.zeros(16000, np.int16)


def test_fixed_language_single_pass():
    e = engine({"en": ("What is the time?", "en", None, 0.1)})
    assert e.transcribe(PCM, "en") == ("What is the time?", "en")
    assert e._model.calls == ["en"]


def test_auto_english_detected_directly():
    e = engine({None: ("hello there", "en", [("en", 0.9)], 0.1)})
    assert e.transcribe(PCM, "auto") == ("hello there", "en")
    assert e._model.calls == [None]


def test_auto_hindi_detection_becomes_urdu():
    e = engine({None: ("आज मौसम कैसा है", "hi", [("hi", 0.6), ("ur", 0.2), ("en", 0.1)], 0.1),
                "ur": ("آج موسم کیسا ہے", "ur", None, 0.1)})
    assert e.transcribe(PCM, "auto") == ("آج موسم کیسا ہے", "ur")
    assert e._model.calls == [None, "ur"]


def test_auto_other_language_falls_back_to_english_when_likelier():
    e = engine({None: ("hallo", "de", [("de", 0.5), ("en", 0.4), ("ur", 0.05)], 0.1),
                "en": ("hello", "en", None, 0.1)})
    assert e.transcribe(PCM, "auto") == ("hello", "en")


def test_no_speech_segments_dropped():
    e = engine({"en": ("ghost words", "en", None, 0.9)})
    assert e.transcribe(PCM, "en") == ("", "en")


def test_invented_phrases_only_dropped_when_strict():
    e = engine({"en": ("Thank you.", "en", None, 0.2)})
    assert e.transcribe(PCM, "en", strict=True)[0] == ""
    assert e.transcribe(PCM, "en", strict=False)[0] == "Thank you."


def test_load_failure_reported():
    e = WhisperEngine("tiny")
    e._error, _ = RuntimeError("no disk space"), e._ready.set()
    try:
        e.model
    except RuntimeError as err:
        assert "no disk space" in str(err)
    else:
        raise AssertionError("expected an error")
