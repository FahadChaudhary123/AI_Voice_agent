"""Voice AI agent: SpeechRecognition (STT) -> Gemini (brain) -> gTTS (TTS).

Modes:
  text        type messages
  ptt         push-to-talk: press Enter to start and stop recording
  continuous  hands-free: listens all the time, detects when you speak

Run:  python agent.py [--mode text|ptt|continuous]
"""
import argparse
import re
import sys
import threading
import time

from brain import SYSTEM_PROMPT, GeminiBrain
from config import load_config
from language import LANGS, NAMES as LANG_NAMES, both_readings_note
from learning import LearningMemory
from stt import BargeInMonitor, EchoGate, SpeechToText, STTError
from tts import TextToSpeech
from ui import ConsoleUI
from wake import WakeWord

MODES = ("text", "ptt", "continuous")
MODE_NAMES = {"text": "text mode", "ptt": "push-to-talk mode", "continuous": "continuous listening mode"}

HELP = """
Commands (type them in any mode; voice equivalents in brackets):
  /mode text|ptt|continuous   switch mode          ["switch to text / push to talk / continuous mode"]
  /remember <fact>            teach a fact         ["remember that ..."]
  /forget <words>             delete matching facts ["forget ..."]
  /correct <better answer>    fix the last answer, learned for similar questions  ["correction ..."]
  /good                       mark the last answer as a good example  ["good answer"]
  /facts                      list what it has learned
  /export [--all]             write a fine-tuning dataset (data/finetune_dataset.jsonl)
  /lang en|ur|auto            reply language       ["switch to Urdu / English / auto language"]
  /wake <phrase>|off          set or turn off the wake word for continuous mode
  /bargein on|off             interrupt the agent by talking over it (continuous mode)
  /mute, /unmute              turn spoken replies off/on
  /reset                      clear conversation history (keeps learning)
  /help, /quit                ["goodbye" / "stop listening" also quits]
In continuous mode press Ctrl+C to go back to text mode. If a wake word is set,
start with it ("hey assistant, what's the time?"); follow-ups right after a reply don't need it.
"""

# voice command patterns (applied to recognized speech, lower-cased)
VOICE_MODE = re.compile(r"^(switch|change|go) to (text|typing|push[ -]?to[ -]?talk|continuous|hands[ -]?free)( mode)?$")
VOICE_REMEMBER = re.compile(r"^(please )?remember (that )?(?P<fact>.+)$", re.I)
VOICE_FORGET = re.compile(r"^(please )?forget (that |about )?(?P<what>.+)$", re.I)
VOICE_CORRECT = re.compile(r"^correction[,:]?\s+(?P<answer>.+)$", re.I)
VOICE_GOOD = re.compile(r"^(good|great|perfect|nice) (answer|job|response)\.?$", re.I)
VOICE_LANG = re.compile(r"^(switch to|speak|use|talk in|change language to) (urdu|english|auto|automatic)( language| mode)?$")
VOICE_QUIT = re.compile(r"^(goodbye|good bye|bye|stop listening|exit|quit)\.?$", re.I)


class VoiceAgent:
    def __init__(self, mode: str, ui=None):
        self.ui = ui or ConsoleUI()
        self.cfg = load_config()
        self.mode = mode if mode in MODES else self.cfg.default_mode
        if self.mode not in MODES:
            self.mode = "text"
        self.memory = LearningMemory(self.cfg.data_dir)
        self.brain = GeminiBrain(self.cfg.api_key, self.cfg.model, self.memory,
                                 self.cfg.use_vertex, self.cfg.gcp_project, self.cfg.gcp_location,
                                 self.cfg.fallback_models, self.cfg.max_concurrent_llm_calls)
        self.brain.language = self.cfg.language
        self.brain.live_search = self.cfg.live_search
        self.brain.on_tool = self._on_tool
        self.tts = TextToSpeech(self.cfg.tts_tld)
        self.stt = SpeechToText(self.cfg.language, self.cfg.silence_seconds,
                                self.cfg.stt_engine, self.cfg.whisper_model)
        self.wake = WakeWord(self.cfg.wake_word)
        self.barge_in = self.cfg.barge_in
        self.echo_gate: EchoGate | None = None
        self.awake_until = 0.0          # follow-up window: no wake word needed until then
        self.pending_frames = None      # audio of a barge-in, continued by the next listen
        self.running = True
        self.last_turn: tuple[str, str] | None = None
        self.recent_turns: list[tuple[str, str]] = []
        self._calibrated = False
        self._reported_model = self.cfg.model

    # ---------- output ----------
    def _speaking(self) -> bool:
        return self.tts.enabled and (self.mode != "text" or self.cfg.speak_in_text_mode)

    def say(self, text: str, force_voice: bool = False) -> None:
        self.ui.say(text)
        if self._speaking() or force_voice:
            self.ui.status("speaking")
            self.tts.speak(text)
            self.ui.status("idle")

    def _on_tool(self, name: str, args: dict) -> None:
        self.ui.tool(name, args)

    def info(self, text: str) -> None:
        self.ui.info(text)

    def banner(self) -> str:
        stt = "Google" if self.cfg.stt_engine == "google" else f"offline Whisper {self.cfg.whisper_model}"
        return (f"Voice AI agent ready ({self.cfg.model}, language: {LANG_NAMES[self.cfg.language]}, "
                f"speech recognition: {stt}).")

    # ---------- main loop ----------
    def run(self) -> None:
        self.brain.warm_up()
        print(self.banner() + " Type /help for commands.")
        learned = len(self.memory.facts()), len(self.memory.data["examples"])
        if any(learned):
            self.info(f"Loaded {learned[0]} learned facts and {learned[1]} learned examples.")
        self.switch_mode(self.mode, announce=False)

        while self.running:
            try:
                if self.mode == "text":
                    self.text_step()
                elif self.mode == "ptt":
                    self.ptt_step()
                else:
                    self.continuous_step()
            except KeyboardInterrupt:
                if self.mode == "continuous":
                    print()
                    self.switch_mode("text")
                else:
                    print("\nGoodbye.")
                    self.running = False
            except EOFError:
                self.running = False
            except STTError as e:
                self.info(str(e))
        self.info("Session ended. What I learned is saved in data/memory.json.")

    def text_step(self) -> None:
        line = input("\nYou> ").strip()
        if line:
            self.handle(line, spoken=False)

    def ptt_step(self) -> None:
        line = input("\n[Push-to-talk] Press Enter to talk, or type a message/command: ").strip()
        if line:
            self.handle(line, spoken=False)
            return
        self.ptt_record()

    def ptt_record(self, stop_event: threading.Event | None = None) -> None:
        """Record until Enter (console) or until stop_event is set (window), then answer."""
        self.ui.status("recording")
        try:
            text = self.stt.record_push_to_talk(stop_event=stop_event)
        finally:
            self.ui.status("idle")
        if not text:
            self.info("Didn't catch that. Try again.")
            return
        self.ui.user(text, voice=True)
        self.handle(text, spoken=True)

    def continuous_step(self, stop_event: threading.Event | None = None) -> None:
        if not self._calibrated:
            self.info("Calibrating for background noise. Stay quiet for a second...")
            self.stt.calibrate()
            self._calibrated = True
            floor = self.stt.threshold * 1.5
            if self.echo_gate is None:
                self.echo_gate = EchoGate(floor=floor)
            else:
                self.echo_gate.floor = floor
            how = f"Say '{self.wake.phrase}' first" if self.wake.enabled else "Just speak"
            keys = " (Ctrl+C for text mode, say 'goodbye' to quit)" if getattr(self.ui, "console", False) else ""
            self.info(f"Listening. {how}.{keys}")
        frames, self.pending_frames = self.pending_frames, None
        self.ui.status("listening")
        try:
            text = self.stt.listen_utterance(initial_frames=frames, stop_event=stop_event)
        finally:
            self.ui.status("idle")
        if not text:
            return
        if self.wake.enabled and time.time() > self.awake_until:
            text = self._strip_wake_word(text)
            if text is None:
                return
            if not text:  # only the wake word was said
                self.say("Yes?")
                self.awake_until = time.time() + self.cfg.follow_up_seconds
                return
        self.ui.user(text, voice=True)
        self.handle(text, spoken=True)
        self.awake_until = time.time() + self.cfg.follow_up_seconds

    def _strip_wake_word(self, text: str) -> str | None:
        """The request after the wake word; "" if only the wake word; None if absent."""
        candidates = [text] + [t for t in self.stt.alternatives.values() if t != text]
        for cand in candidates:
            heard, rest = self.wake.match(cand)
            if heard:
                return rest
        self.info(f"(heard \"{text}\" without the wake word; ignoring)")
        return None

    # ---------- mode switching ----------
    def switch_mode(self, mode: str, announce: bool = True) -> None:
        self.mode = mode
        if mode == "continuous":
            self._calibrated = False
        self.ui.mode_changed(mode)
        msg = f"Switched to {MODE_NAMES[mode]}."
        if announce:
            self.say(msg)
        else:
            self.info(f"Mode: {MODE_NAMES[mode]}")

    # ---------- input handling ----------
    def handle(self, text: str, spoken: bool) -> None:
        if text.startswith("/"):
            self.command(text)
            return
        if spoken:
            # a command may only be recognisable in the other language's reading
            for reading in [text] + [t for t in self.stt.alternatives.values() if t != text]:
                if self.voice_command(reading):
                    return
        note = None
        if spoken and self.stt.language == "auto":
            note = both_readings_note(text, self.stt.alternatives)
        self.converse(text, note)

    def converse(self, text: str, note: str | None = None) -> None:
        started = False

        def show(piece: str) -> None:
            nonlocal started
            if not started:
                started = True
                self.ui.status("speaking" if self._speaking() else "idle")
            self.ui.agent_piece(piece)

        self.ui.status("thinking")
        self.ui.agent_start()
        monitor = None
        try:
            stream = self.brain.ask_stream(text, note)
            if self._speaking():  # speak sentence by sentence while Gemini is still writing
                if self.mode == "continuous" and self.barge_in and self.echo_gate is not None:
                    monitor = BargeInMonitor(self.stt, self.tts.playback_level, self.echo_gate,
                                             agent_text=lambda: self.tts.current_text).start()
                reply = self.tts.speak_stream(stream, on_text=show,
                                              interrupt=monitor.triggered if monitor else None)
            else:
                reply = "".join(show(p) or p for p in stream)
        except Exception as e:  # network / quota / safety errors
            self.ui.agent_end()
            self.info(f"Gemini error: {e}")
            return
        finally:
            if monitor:
                monitor.stop()
            self.ui.status("idle")
        self.ui.agent_end()
        reply = reply.strip()
        if not reply:
            return
        if self.tts.interrupted and monitor:
            self.info("(interrupted, listening)")
            self.pending_frames = monitor.frames  # carry on recording what the user is saying
            self.brain.remember(text, reply + " [interrupted by the user]")
        if self.brain.last_model != self._reported_model:  # say so only when the model changes
            if self.brain.last_model == self.brain.model:
                self.info(f"(back to {self.brain.model})")
            else:
                self.info(f"({self.brain.model} is unavailable or slow; using {self.brain.last_model} for now)")
            self._reported_model = self.brain.last_model
        self.last_turn = (text, reply)
        self.memory.log_turn(text, reply, self.mode)
        self.recent_turns.append((text, reply))
        self.maybe_auto_learn()

    def maybe_auto_learn(self) -> None:
        n = self.cfg.auto_learn_every
        if n <= 0 or len(self.recent_turns) < n:
            return
        turns, self.recent_turns = self.recent_turns, []

        def work():
            try:
                for fact in self.brain.extract_facts(turns):
                    if self.memory.add_fact(fact, source="auto"):
                        self.info(f"Learned: {fact}")
            except Exception:
                pass  # background learning is best-effort
        threading.Thread(target=work, daemon=True).start()

    def voice_command(self, text: str) -> bool:
        t = text.strip().lower().rstrip(".!")
        if m := VOICE_MODE.match(t):
            target = m.group(2)
            mode = "text" if target in ("text", "typing") else \
                   "continuous" if target.startswith(("continuous", "hands")) else "ptt"
            self.switch_mode(mode)
            return True
        if m := VOICE_LANG.match(t):
            lang = {"urdu": "ur", "english": "en"}.get(m.group(2), "auto")
            self.command(f"/lang {lang}")
            return True
        if VOICE_QUIT.match(t):
            self.say("Goodbye!")
            self.running = False
            return True
        if VOICE_GOOD.match(t):
            self.command("/good")
            return True
        if m := VOICE_CORRECT.match(text.strip()):
            self.command("/correct " + m.group("answer"))
            return True
        if m := VOICE_REMEMBER.match(text.strip()):
            self.command("/remember " + m.group("fact"))
            return True
        if m := VOICE_FORGET.match(text.strip()):
            self.command("/forget " + m.group("what"))
            return True
        return False

    def command(self, line: str) -> None:
        cmd, _, arg = line.partition(" ")
        cmd, arg = cmd.lower(), arg.strip()

        if cmd in ("/quit", "/exit"):
            self.running = False
        elif cmd == "/help":
            self.ui.block(HELP)
        elif cmd == "/mode":
            if arg in MODES:
                self.switch_mode(arg)
            else:
                self.info("Usage: /mode text|ptt|continuous")
        elif cmd == "/remember":
            if not arg:
                self.info("Usage: /remember <fact>")
            elif self.memory.add_fact(arg):
                self.say(f"Got it, I'll remember that {arg}.")
            else:
                self.say("I already know that.")
        elif cmd == "/forget":
            removed = self.memory.forget(arg) if arg else []
            self.say(f"Forgot {len(removed)} item(s)." if removed else "I couldn't find anything matching that.")
            for r in removed:
                self.info(f"removed: {r}")
        elif cmd == "/correct":
            if not self.last_turn:
                self.info("Nothing to correct yet.")
            elif not arg:
                self.info("Usage: /correct <the answer you wanted>")
            else:
                self.memory.add_example(self.last_turn[0], arg, source="correction")
                self.last_turn = (self.last_turn[0], arg)
                self.say("Thanks, I've learned the better answer for questions like that.")
        elif cmd == "/good":
            if self.last_turn:
                self.memory.add_example(*self.last_turn, source="liked")
                self.say("Great, I'll keep answering like that.")
            else:
                self.info("Nothing to rate yet.")
        elif cmd == "/facts":
            facts = self.memory.facts()
            exs = self.memory.data["examples"]
            lines = [f"Learned facts ({len(facts)}):"] + [f"  - {f}" for f in facts]
            lines += [f"Learned examples ({len(exs)}):"]
            lines += [f"  [{e['source']}] {e['user'][:60]!r} -> {e['assistant'][:60]!r}" for e in exs]
            self.ui.block("\n".join(lines))
        elif cmd == "/export":
            out = self.cfg.data_dir / "finetune_dataset.jsonl"
            n = self.memory.export_jsonl(out, SYSTEM_PROMPT, include_log=(arg == "--all"))
            self.info(f"Wrote {n} training examples to {out}")
            if n < 100:
                self.info("Vertex AI recommends at least 100 examples for a useful tune.")
        elif cmd == "/lang":
            if arg not in LANGS:
                self.info(f"Usage: /lang en|ur|auto (now: {self.brain.language})")
                return
            self.brain.language = arg
            self.stt.language = arg
            self.stt.last_language = "en" if arg == "auto" else arg
            msgs = {"en": "Okay, I'll speak English.", "ur": "ٹھیک ہے، اب میں اردو میں بات کروں گا۔",
                    "auto": "Okay, I'll reply in whichever language you use."}
            self.say(msgs[arg])
        elif cmd == "/wake":
            self.wake.set("" if arg.lower() in ("", "off", "none") else arg)
            self.info(f"Wake word: '{self.wake.phrase}'" if self.wake.enabled else "Wake word off: I'll respond to everything.")
        elif cmd == "/bargein":
            if arg in ("on", "off"):
                self.barge_in = arg == "on"
            self.info(f"Interrupt by voice: {'on' if self.barge_in else 'off'}")
        elif cmd == "/mute":
            self.tts.enabled = False
            self.info("Spoken replies off.")
        elif cmd == "/unmute":
            self.tts.enabled = True
            self.info("Spoken replies on.")
        elif cmd == "/reset":
            self.brain.reset()
            self.last_turn = None
            self.info("Conversation cleared (learned memory kept).")
        else:
            self.info(f"Unknown command {cmd}. Type /help.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Voice AI agent (SpeechRecognition + Gemini + gTTS)")
    parser.add_argument("--mode", choices=MODES, help="start mode (default from .env, else text)")
    args = parser.parse_args()
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    VoiceAgent(args.mode or "").run()


if __name__ == "__main__":
    main()
