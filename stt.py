"""Speech-to-text: microphone capture (sounddevice) + recognition.

Recognition engine (STT_ENGINE): "google" (SpeechRecognition's free Google Web
Speech API, needs internet) or "whisper" (offline, see whisper_engine.py).

sounddevice is used instead of PyAudio because it installs cleanly on every
platform/Python version. Audio is handed to SpeechRecognition as raw PCM.

Also contains the barge-in (interrupt by voice) detector: while the agent is
talking, the microphone also hears the agent itself. EchoGate learns how loud
that echo is relative to what is being played, and only reports an interruption
when the mic is much louder than the echo alone would be.
"""
import collections
import os
import traceback
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import sounddevice as sd
import speech_recognition as sr

from language import STT_CODES, pick_transcript

SAMPLE_RATE = 16000
BLOCK_SECONDS = 0.03  # 30 ms frames
BLOCK = int(SAMPLE_RATE * BLOCK_SECONDS)
PRE_ROLL_BLOCKS = int(0.4 / BLOCK_SECONDS)  # audio kept from just before speech starts


class STTError(Exception):
    pass


def _rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))


class SpeechToText:
    def __init__(self, language: str = "en", silence_seconds: float = 0.7,
                 engine: str = "google", whisper_model: str = "small"):
        self.language = language          # en | ur | auto
        self.engine = engine              # google | whisper
        self.whisper = None
        if engine == "whisper":
            from whisper_engine import WhisperEngine
            self.whisper = WhisperEngine(whisper_model)
            self.whisper.load_async()     # load while the user gets ready
        self.last_language = "en" if language == "auto" else language
        self.alternatives: dict[str, str] = {}  # per-language text of the last phrase
        self.silence_seconds = silence_seconds
        self.recognizer = sr.Recognizer()
        self.ambient = 300.0  # updated by calibrate()
        self.level = 0.0      # latest microphone level (for a level meter)
        self._pool = ThreadPoolExecutor(max_workers=2)

    # ---------- helpers ----------
    @property
    def threshold(self) -> float:
        return max(self.ambient * 2.5, 400.0)

    def _to_audio(self, frames: list[np.ndarray]) -> sr.AudioData:
        pcm = np.concatenate(frames).astype(np.int16).tobytes()
        return sr.AudioData(pcm, SAMPLE_RATE, 2)

    def _recognize(self, audio: sr.AudioData, lang: str) -> tuple[str, float | None]:
        try:
            res = self.recognizer.recognize_google(audio, language=STT_CODES[lang], show_all=True)
        except sr.UnknownValueError:  # raised for "no speech" even with show_all=True
            return "", None
        except sr.RequestError as e:
            raise STTError(f"Speech service unavailable: {e}") from e
        if not isinstance(res, dict) or not res.get("alternative"):
            return "", None
        top = res["alternative"][0]
        return top.get("transcript", ""), top.get("confidence")

    def readings(self, audio: sr.AudioData, strict: bool = False) -> list[str]:
        """Every non-empty recognition of the audio (one per language for Google in
        auto mode). Used to check whether an interruption is real."""
        if self.whisper:
            text, _ = self.whisper.transcribe(np.frombuffer(audio.get_raw_data(), np.int16),
                                              self.language, strict=strict)
            return [text] if text else []
        langs = ["en", "ur"] if self.language == "auto" else [self.language]
        return [t for t, _ in (self._recognize(audio, lang) for lang in langs) if t]

    def transcribe(self, audio: sr.AudioData) -> str:
        if self.whisper:
            text, lang = self.whisper.transcribe(np.frombuffer(audio.get_raw_data(), np.int16), self.language)
            self.alternatives = {lang: text} if text else {}
            if text:
                self.last_language = lang
            return text
        langs = ["en", "ur"] if self.language == "auto" else [self.language]
        futures = {lang: self._pool.submit(self._recognize, audio, lang) for lang in langs}
        results = {lang: f.result() for lang, f in futures.items()}
        self.alternatives = {lang: r[0] for lang, r in results.items() if r[0]}
        text, lang = pick_transcript(results, self.last_language)
        if text:
            self.last_language = lang
        return text

    # ---------- calibration ----------
    def calibrate(self, seconds: float = 1.0) -> None:
        """Measure background noise so speech detection works in this room."""
        frames = sd.rec(int(SAMPLE_RATE * seconds), samplerate=SAMPLE_RATE, channels=1, dtype="int16")
        sd.wait()
        self.ambient = max(_rms(frames), 50.0)

    # ---------- continuous mode ----------
    def listen_utterance(self, max_seconds: float = 30.0, stop_event: threading.Event | None = None,
                         initial_frames: list[np.ndarray] | None = None) -> str:
        """Block until one phrase is spoken (voice-activity detection), return its text.

        initial_frames: audio already captured (e.g. the start of a barge-in);
        recording continues from there as if speech is in progress.
        """
        pre_roll = collections.deque(maxlen=PRE_ROLL_BLOCKS)
        frames: list[np.ndarray] = list(initial_frames or [])
        speaking = bool(frames)
        silent_blocks = 0
        voiced_blocks = 5 if speaking else 0
        silence_limit = int(self.silence_seconds / BLOCK_SECONDS)
        max_blocks = int(max_seconds / BLOCK_SECONDS)

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=BLOCK) as stream:
            while True:
                if stop_event is not None and stop_event.is_set():
                    return ""
                block, _ = stream.read(BLOCK)
                block = block[:, 0].copy()
                level = _rms(block)
                self.level = level

                if not speaking:
                    pre_roll.append(block)
                    if level > self.threshold:
                        speaking = True
                        frames.extend(pre_roll)
                        voiced_blocks = 1
                    else:
                        # slowly adapt to changing background noise
                        self.ambient = 0.97 * self.ambient + 0.03 * max(level, 50.0)
                    continue

                frames.append(block)
                if level > self.threshold:
                    voiced_blocks += 1
                    silent_blocks = 0
                else:
                    silent_blocks += 1

                if silent_blocks >= silence_limit or len(frames) >= max_blocks:
                    if voiced_blocks < 5:  # < ~150 ms of voice: a click/cough, ignore
                        frames.clear(); pre_roll.clear()
                        speaking = False; silent_blocks = 0; voiced_blocks = 0
                        continue
                    break

        return self.transcribe(self._to_audio(frames))

    # ---------- push-to-talk mode ----------
    def record_push_to_talk(self, max_seconds: float = 60.0, stop_event: threading.Event | None = None) -> str:
        """Record from now until the user presses Enter (or stop_event is set), then transcribe."""
        frames: list[np.ndarray] = []
        max_blocks = int(max_seconds / BLOCK_SECONDS)

        def callback(indata, _frames, _time, _status):
            if len(frames) < max_blocks:
                frames.append(indata[:, 0].copy())
                self.level = _rms(frames[-1])

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                            blocksize=BLOCK, callback=callback):
            if stop_event is not None:
                stop_event.wait(max_seconds)
            else:
                input("  🔴 Recording... press Enter to stop.")

        if not frames or len(frames) < 5:
            return ""
        return self.transcribe(self._to_audio(frames))


_TOKEN = re.compile(r"\w+", re.UNICODE)


def is_echo(heard: str, agent_text: str) -> bool:
    """True if a snippet recognised during playback is just the agent's own words."""
    words = _TOKEN.findall(heard.lower())
    if not words:
        return True  # nothing intelligible: noise or garbled echo
    spoken = set(_TOKEN.findall(agent_text.lower()))
    return sum(w in spoken for w in words) / len(words) >= 0.6


class EchoGate:
    """Step 1 of barge-in: spots *possible* user speech while the agent is talking.

    update(mic_level, playback_level) is called every 30 ms. A candidate is
    reported when most of the last `window` blocks were louder than the limit.
    The limit is the room's speech level, raised by the expected echo
    (gain × playback level) when there is no hardware echo cancellation.
    Candidates are then checked by speech recognition (BargeInMonitor), because
    on laptops with built-in echo cancellation the echo comes in short bursts
    that are as loud as a real voice.
    """

    def __init__(self, floor: float, ratio: float = 3.0, window: int = 20, need: int = 12,
                 learn_blocks: int = 30):
        self.floor = floor        # mic level that counts as speech in silence
        self.ratio = ratio        # how much louder than the expected echo the user must be
        self.window = window      # 20 × 30 ms = 600 ms
        self.need = need          # blocks within the window that must be loud
        self.learn_blocks = learn_blocks
        self.gain: float | None = None
        self._samples: list[float] = []
        self._recent: collections.deque[bool] = collections.deque(maxlen=window)

    def reset(self) -> None:
        self._recent.clear()

    def update(self, mic: float, playback: float) -> bool:
        audible = playback > 200
        if audible and self.gain is None:
            self._samples.append(mic / playback)
            if len(self._samples) >= self.learn_blocks:
                # low percentile: echo-cancelling mics give short loud bursts while
                # adapting, which must not inflate the expected echo level
                self.gain = float(np.percentile(self._samples, 25))
            return False  # still learning what the echo sounds like (first ~1 s ever)
        limit = self.floor
        if audible and self.gain is not None:
            limit = max(self.floor, self.ratio * self.gain * playback)
        self._recent.append(mic > limit)
        return sum(self._recent) >= self.need


class BargeInMonitor:
    """Listens while the agent speaks; sets `triggered` when the user starts talking.

    Step 1: EchoGate flags a loud stretch. Step 2: after ~1 s more audio, that
    stretch is sent to speech recognition; if it is empty or matches what the
    agent is saying, it was echo and playback continues. Otherwise `triggered`
    is set and `frames` holds the user's audio so far, so the agent can keep
    recording without losing the start of the sentence.
    """

    VERIFY_AFTER_BLOCKS = int(0.5 / BLOCK_SECONDS)

    def __init__(self, stt: SpeechToText, playback_level, gate: EchoGate, agent_text=lambda: "",
                 on_candidate=lambda: None, on_reject=lambda: None):
        self.stt = stt
        self.on_candidate = on_candidate      # e.g. lower the agent's volume right away
        self.on_reject = on_reject            # it was echo: restore volume
        self.playback_level = playback_level  # callable -> float | None
        self.agent_text = agent_text          # callable -> what the agent has said so far
        self.gate = gate
        self.triggered = threading.Event()
        self.frames: list[np.ndarray] = []
        self.heard = ""                       # what the interruption was recognised as
        self.rejected: list[str] = []         # candidates judged to be echo (for diagnostics)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "BargeInMonitor":
        self.gate.reset()  # don't carry loudness from the previous reply
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def _read(self, stream) -> np.ndarray:
        """One 30 ms block from the mic (tests override this to mix in a voice)."""
        block, _ = stream.read(BLOCK)
        return block[:, 0].copy()

    def _verify(self, frames: list[np.ndarray]) -> str | None:
        """The recognised text if this is the user talking, None if it was echo."""
        try:
            readings = self.stt.readings(self.stt._to_audio(frames), strict=True)
        except Exception:  # STTError, or Whisper failing to load
            return None
        for text in readings:
            if not is_echo(text, self.agent_text()):
                return text
            self.rejected.append(text)
        return None

    def _run(self) -> None:
        recent = collections.deque(maxlen=PRE_ROLL_BLOCKS + self.gate.window)
        candidate: list[np.ndarray] | None = None
        verify_at = 0
        verifying = None  # Future of the speech-recognition check
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=BLOCK) as stream:
                while not self._stop.is_set():
                    block = self._read(stream)
                    if self.triggered.is_set():
                        self.frames.append(block)  # keep recording until handed over
                        continue
                    recent.append(block)
                    if candidate is not None:
                        candidate.append(block)
                        if verifying is None and len(candidate) >= verify_at:
                            verifying = self.stt._pool.submit(self._verify, list(candidate))
                        if verifying is not None and verifying.done():
                            heard = verifying.result()
                            if heard:
                                self.heard = heard
                                self.frames = candidate
                                self.triggered.set()
                            else:
                                self.gate.reset()
                                self.on_reject()
                            candidate, verifying = None, None
                        continue
                    playback = self.playback_level()
                    if playback is None:
                        continue  # playback level unknown: barge-in unavailable
                    if self.gate.update(_rms(block), playback):
                        candidate = list(recent)
                        self.on_candidate()
                        verify_at = len(candidate) + self.VERIFY_AFTER_BLOCKS
        except Exception as e:
            print(f"\n  [barge-in monitor stopped: {type(e).__name__}: {e}]")
            if os.getenv("VOICE_AGENT_DEBUG"):
                traceback.print_exc()
