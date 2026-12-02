"""Text-to-speech with gTTS, played via pygame (fallback: Windows MCI / system player).

The voice (English or Urdu) is chosen per sentence from the script it is written in.
While a clip plays, playback_level() reports how loud it is right now, which the
barge-in detector uses to tell the agent's own voice apart from the user's.

speak_stream() starts talking as soon as the first sentence of a reply arrives:
one thread reads the Gemini stream and converts each sentence to audio, while
the main thread plays the sentences already converted.
"""
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from gtts import gTTS

from language import script_language

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

MIN_FIRST_CHUNK = 12    # chars; small first piece = speech starts sooner
MIN_CHUNK = 40          # later pieces are longer = fewer gTTS requests
MAX_CHUNK = 220         # force a split at a comma/space if no sentence end
_SENTENCE_END = re.compile(r"[.!?;:\u06d4\u061f](?=\s)|\n")  # includes Urdu ۔ and ؟
ENV_BLOCK_S = 0.03


def _clean_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " (code omitted) ", text, flags=re.S)
    text = re.sub(r"[*_`#>|]", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # markdown links -> label
    return re.sub(r"\s+", " ", text).strip()


def _take_chunk(buf: str, first: bool) -> tuple[str, str] | None:
    """Split one speakable piece off the front of buf, or None if not ready yet."""
    min_len = MIN_FIRST_CHUNK if first else MIN_CHUNK
    for m in _SENTENCE_END.finditer(buf):
        if m.end() >= min_len:
            return buf[:m.end()], buf[m.end():]
    if len(buf) > MAX_CHUNK:
        cut = max(buf.rfind(", ", 0, MAX_CHUNK), buf.rfind(" ", 0, MAX_CHUNK))
        if cut > 0:
            return buf[:cut + 1], buf[cut + 1:]
    return None


class TextToSpeech:
    def __init__(self, tld: str = "com"):
        self.tld = tld  # accent for the English voice
        self.enabled = True
        self._interrupt: threading.Event | None = None
        self.interrupted = False
        self.current_text = ""
        self._env: np.ndarray | None = None  # loudness of the clip now playing, per 30 ms
        self._pygame = None
        try:
            import pygame
            pygame.mixer.init()
            self._pygame = pygame
        except Exception:
            self._pygame = None

    # ---------- synthesis ----------
    def _synthesize(self, text: str) -> tuple[str, np.ndarray | None] | None:
        text = _clean_for_speech(text)
        if not text:
            return None
        fd, path = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        try:
            lang = script_language(text)
            gTTS(text=text, lang=lang, tld=self.tld if lang == "en" else "com").save(path)
            return path, self._envelope(path)
        except Exception as e:
            print(f"\n  [TTS error: {e}]")
            self._remove(path)
            return None

    def _envelope(self, path: str) -> np.ndarray | None:
        """Loudness of the clip per 30 ms block (int16 scale), for echo estimation."""
        if not self._pygame:
            return None
        try:
            freq, _size, _channels = self._pygame.mixer.get_init()
            samples = self._pygame.sndarray.array(self._pygame.mixer.Sound(path)).astype(np.float32)
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            block = int(freq * ENV_BLOCK_S)
            n = len(samples) // block
            if n == 0:
                return None
            return np.sqrt((samples[:n * block].reshape(n, block) ** 2).mean(axis=1))
        except Exception:
            return None

    def playback_level(self) -> float | None:
        """How loud the agent's audio is around this moment; 0 between clips, None if unknown."""
        if not self._pygame:
            return None
        env = self._env
        if env is None:
            return 0.0
        pos = self._pygame.mixer.music.get_pos() / 1000.0
        if pos < 0:
            return 0.0
        # widen the window: the mic hears the speaker slightly late, plus room echo
        i0, i1 = int((pos - 0.3) / ENV_BLOCK_S), int((pos + 0.1) / ENV_BLOCK_S) + 1
        window = env[max(0, i0):max(0, i1)]
        return float(window.max()) if len(window) else 0.0

    @staticmethod
    def _remove(path: str) -> None:
        try:
            os.remove(path)
        except OSError:
            pass

    # ---------- simple, whole-text speech ----------
    def speak(self, text: str) -> None:
        if not self.enabled:
            return
        clip = self._synthesize(text)
        if not clip:
            return
        path = clip[0]
        try:
            self._play(*clip)
        except KeyboardInterrupt:
            self.stop()
            print("  (speech interrupted)")
        finally:
            self._remove(path)

    # ---------- streaming speech ----------
    def speak_stream(self, chunks, on_text=None, interrupt: threading.Event | None = None) -> str:
        """Speak text pieces as they arrive. Returns the full text.

        on_text(piece) is called for each piece (e.g. to print it live).
        If `interrupt` gets set (user started talking), speech stops at once and
        self.interrupted is True. Errors from the chunk source are re-raised
        after playback finishes.
        """
        self.interrupted = False
        self.current_text = ""   # what the agent has said so far (barge-in echo check)
        self._interrupt = interrupt or threading.Event()  # cancel() can set it too
        audio_q: queue.Queue = queue.Queue()
        full: list[str] = []
        errors: list[BaseException] = []
        cancel = threading.Event()

        def producer():
            buf, first = "", True
            try:
                for piece in chunks:
                    if cancel.is_set():
                        return
                    full.append(piece)
                    self.current_text += piece
                    if on_text:
                        on_text(piece)
                    buf += piece
                    while (split := _take_chunk(buf, first)) is not None:
                        sentence, buf = split
                        if cancel.is_set():
                            return
                        if (clip := self._synthesize(sentence)):
                            audio_q.put(clip)
                            first = False
                if buf.strip() and not cancel.is_set() and (clip := self._synthesize(buf)):
                    audio_q.put(clip)
            except BaseException as e:
                errors.append(e)
            finally:
                audio_q.put(None)

        worker = threading.Thread(target=producer, daemon=True)
        worker.start()
        def drain():  # delete clips made but not played
            while True:
                try:
                    c = audio_q.get_nowait()
                except queue.Empty:
                    break
                if c:
                    self._remove(c[0])

        try:
            while (clip := audio_q.get()) is not None:
                try:
                    if self.enabled:
                        self._play(*clip)
                finally:
                    self._remove(clip[0])
                if self.interrupted:
                    cancel.set()
                    drain()
                    return "".join(full)
        except KeyboardInterrupt:
            cancel.set()
            self.stop()
            print("\n  (speech interrupted)")
            drain()
            return "".join(full)
        finally:
            self._interrupt = None
        worker.join(timeout=1)
        if errors and not full:
            raise errors[0]
        return "".join(full)

    # ---------- playback ----------
    def cancel(self) -> None:
        """Stop the reply being spoken now (e.g. a Stop button)."""
        if self._interrupt is not None:
            self._interrupt.set()
        self.stop()

    def duck(self, on: bool) -> None:
        """Lower the volume while checking whether the user is talking over the agent."""
        if self._pygame:
            self._pygame.mixer.music.set_volume(0.25 if on else 1.0)

    def stop(self) -> None:
        if self._pygame:
            self._pygame.mixer.music.stop()

    def _play(self, path: str, envelope: np.ndarray | None = None) -> None:
        if self._pygame:
            music = self._pygame.mixer.music
            music.load(path)
            self._env = envelope
            music.play()
            try:
                while music.get_busy():
                    if self._interrupt is not None and self._interrupt.is_set():
                        music.stop()
                        self.interrupted = True
                        break
                    time.sleep(0.02)
            finally:
                self._env = None
                music.unload()
                music.set_volume(1.0)
            return
        if sys.platform == "win32":
            import ctypes
            mci = ctypes.windll.winmm.mciSendStringW
            mci(f'open "{path}" type mpegvideo alias gtts_clip', None, 0, None)
            mci("play gtts_clip wait", None, 0, None)
            mci("close gtts_clip", None, 0, None)
        elif sys.platform == "darwin":
            subprocess.run(["afplay", path], check=False)
        else:
            subprocess.run(["mpg123", "-q", path], check=False)
