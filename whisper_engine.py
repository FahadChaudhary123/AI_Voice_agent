"""Offline speech recognition with Whisper (faster-whisper, runs on the CPU).

Enable with STT_ENGINE=whisper. The model downloads once into models/ the first
time it is used; after that recognition needs no internet and no audio leaves
the computer. (Gemini and gTTS still need the internet.)

Two Whisper quirks are handled here:
  * Spoken Urdu is often detected as Hindi and written in Devanagari script.
    In auto mode only English and Urdu are allowed: Hindi probability counts
    towards Urdu and the phrase is re-transcribed as Urdu.
  * On silence or noise Whisper can invent phrases such as "Thank you."
    Its voice-activity filter and no-speech score drop most of those. When
    checking for an interruption (strict=True), the usual invented phrases are
    dropped too; in normal listening they are kept, since people do say "thank you".
"""
import os
import re
import threading
from pathlib import Path

import numpy as np

MODELS_DIR = Path(__file__).resolve().parent / "models"
NO_SPEECH_LIMIT = 0.6
_HALLUCINATIONS = {
    "thank you", "thanks for watching", "thank you for watching", "you", "thank you very much",
    "please subscribe", "subtitles by the amara org community", "شکریہ",
}
_NORMALISE = re.compile(r"[^\w\s]", re.UNICODE)


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


class WhisperEngine:
    def __init__(self, size: str = "small"):
        self.size = size
        self._model = None
        self._error: Exception | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()

    def load_async(self) -> None:
        """Start loading (and if needed downloading) the model in the background."""
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        with self._lock:
            if self._model is not None or self._error is not None:
                return
            try:
                os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
                os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # harmless on Windows
                from faster_whisper import WhisperModel
                self._model = WhisperModel(self.size, device="cpu", compute_type="int8",
                                           download_root=str(MODELS_DIR), cpu_threads=os.cpu_count() or 4)
            except Exception as e:
                self._error = e
            finally:
                self._ready.set()

    @property
    def model(self):
        if not self._ready.is_set():
            self._load()
        if self._error is not None:
            raise RuntimeError(f"Whisper model '{self.size}' could not be loaded: {self._error}")
        return self._model

    def _run(self, audio: np.ndarray, language: str | None):
        segments, info = self.model.transcribe(
            audio, language=language, beam_size=1, vad_filter=True,
            condition_on_previous_text=False, without_timestamps=True)
        segments = list(segments)  # transcription happens while iterating
        text = " ".join(s.text.strip() for s in segments if s.no_speech_prob < NO_SPEECH_LIMIT).strip()
        return text, info

    def transcribe(self, pcm: np.ndarray, language: str = "auto", strict: bool = False) -> tuple[str, str]:
        """pcm: 16 kHz mono int16. language: en | ur | auto. Returns (text, language).
        strict: also drop Whisper's typical invented phrases (used for interruption checks)."""
        audio = pcm.astype(np.float32) / 32768.0
        if language in ("en", "ur"):
            text, _ = self._run(audio, language)
            return self._clean(text, strict), language
        text, info = self._run(audio, None)
        lang = info.language
        if lang not in ("en", "ur"):
            probs = dict(info.all_language_probs or [])
            p_en = probs.get("en", 0.0)
            p_ur = probs.get("ur", 0.0) + probs.get("hi", 0.0)  # Hindi and Urdu sound alike
            lang = "en" if p_en > p_ur else "ur"
            text, _ = self._run(audio, lang)
        return self._clean(text, strict), lang

    @staticmethod
    def _clean(text: str, strict: bool) -> str:
        if strict and _NORMALISE.sub("", text).strip().lower() in _HALLUCINATIONS:
            return ""
        return text
