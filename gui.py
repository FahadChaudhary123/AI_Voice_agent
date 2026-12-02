"""Desktop window for the voice agent (Tkinter, built into Python).

Run:  python gui.py      (or run_gui.bat)

The agent runs on a worker thread; it reports back through WindowUI, which
queues events that the Tk main loop applies. Tk draws Urdu letters correctly
but lays words out left to right, so Urdu messages are wrapped here and each
line's word order is reversed for display (see rtl_line).
"""
import ctypes
import queue
import re
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
from tkinter import messagebox, ttk

from language import script_language

BG = "#F4F5F7"
USER_BG = "#DCEBFF"
AGENT_BG = "#FFFFFF"
ACCENT = "#2563EB"
MUTED = "#6B7280"
STATUS = {  # state -> (dot colour, text)
    "idle": ("#9CA3AF", "Ready"),
    "listening": ("#16A34A", "Listening"),
    "recording": ("#DC2626", "Recording - release to send"),
    "thinking": ("#F59E0B", "Thinking"),
    "speaking": (ACCENT, "Speaking"),
}
MODES = [("text", "Text"), ("ptt", "Push-to-talk"), ("continuous", "Continuous")]
LANGS = [("auto", "Auto (English + Urdu)"), ("en", "English"), ("ur", "Urdu")]

_LTR_TOKEN = re.compile(r"[A-Za-z0-9]")
_RTL_CHAR = re.compile(r"[؀-ۿ]")


def rtl_line(line: str) -> str:
    """Reorder one Urdu line for Tk, which draws words left to right.

    Word order is reversed; runs of English words/numbers keep their own order.
    Letters inside words are untouched, so Windows still joins them correctly.
    """
    tokens = line.split(" ")[::-1]
    out, run = [], []
    for tok in tokens:
        if _LTR_TOKEN.search(tok) and not _RTL_CHAR.search(tok):
            run.append(tok)
            continue
        out.extend(reversed(run))
        run = []
        out.append(tok)
    out.extend(reversed(run))
    return " ".join(out)


def wrap_words(text: str, font: tkfont.Font, width: int) -> list[str]:
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            trial = f"{line} {word}".strip()
            if line and font.measure(trial) > width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return lines


class WindowUI:
    """Same methods as ui.ConsoleUI; safe to call from any thread."""

    def __init__(self, events: queue.Queue):
        self.events = events

    def user(self, text, voice): self.events.put(("user", text, voice))
    def agent_start(self): self.events.put(("agent_start",))
    def agent_piece(self, text): self.events.put(("agent_piece", text))
    def agent_end(self): self.events.put(("agent_end",))
    def say(self, text): self.events.put(("say", text))
    def info(self, text): self.events.put(("info", text))
    def block(self, text): self.events.put(("info", text))
    def status(self, state): self.events.put(("status", state))
    def mode_changed(self, mode): self.events.put(("mode", mode))

    def tool(self, name, args):
        if name == "get_weather":
            self.events.put(("status_note", f"Checking the weather for {args.get('city', '?')}"))


class App:
    def __init__(self):
        if sys.platform == "win32":
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on scaled displays
            except Exception:
                pass
        self.root = tk.Tk()
        self.root.title("Voice AI agent")
        self.root.geometry("620x760")
        self.root.minsize(460, 520)
        self.root.configure(bg=BG)

        self.events: queue.Queue = queue.Queue()
        self.jobs: queue.Queue = queue.Queue()
        self.listen_stop = threading.Event()
        self.ptt_stop: threading.Event | None = None
        self.messages: list[dict] = []   # {"role": user|agent|info, "text": str, "voice": bool}
        self.streaming = False
        self.deferred: list[tuple] = []  # events held back while a reply streams in
        self.state = "idle"

        self.body_font = tkfont.Font(family="Segoe UI", size=11)
        self.urdu_font = tkfont.Font(family="Segoe UI", size=14)
        self.small_font = tkfont.Font(family="Segoe UI", size=9)
        self.bold_font = tkfont.Font(family="Segoe UI", size=9, weight="bold")

        from agent import VoiceAgent  # imported here so a config error can be shown in a dialog
        try:
            self.agent = VoiceAgent("", ui=WindowUI(self.events))
        except SystemExit as e:
            messagebox.showerror("Voice AI agent", str(e))
            raise
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        threading.Thread(target=self._worker, daemon=True).start()
        self.agent.brain.warm_up()
        self.add_message("info", self.agent.banner() + " Type a message or /help.")
        n_facts, n_ex = len(self.agent.memory.facts()), len(self.agent.memory.data["examples"])
        if n_facts or n_ex:
            self.add_message("info", f"Loaded {n_facts} learned facts and {n_ex} learned examples.")
        self.agent.switch_mode(self.agent.mode, announce=False)
        self.root.after(50, self._poll)
        self.root.after(100, self._meter)

    # ---------- layout ----------
    def _build(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, font=self.body_font)
        style.configure("Mode.Toolbutton", padding=(12, 6), font=self.body_font, background="#E5E7EB")
        style.map("Mode.Toolbutton", background=[("selected", ACCENT), ("active", "#D1D5DB")],
                  foreground=[("selected", "white")])
        style.configure("TCheckbutton", background=BG, font=self.body_font)
        style.configure("Accent.TButton", font=self.body_font, padding=(14, 6))
        style.configure("Talk.TButton", font=("Segoe UI", 12, "bold"), padding=(10, 14))

        top = ttk.Frame(self.root, padding=(12, 10, 12, 4))
        top.pack(fill="x")
        self.mode_var = tk.StringVar(value=self.agent.mode)
        for value, label in MODES:
            ttk.Radiobutton(top, text=label, value=value, variable=self.mode_var, style="Mode.Toolbutton",
                            command=self._mode_clicked).pack(side="left", padx=(0, 4))
        self.lang_var = tk.StringVar(value=dict(LANGS)[self.agent.brain.language])
        lang = ttk.Combobox(top, values=[l for _, l in LANGS], textvariable=self.lang_var,
                            state="readonly", width=20, font=self.body_font)
        lang.pack(side="right")
        lang.bind("<<ComboboxSelected>>", self._lang_selected)

        bar = ttk.Frame(self.root, padding=(12, 2, 12, 6))
        bar.pack(fill="x")
        self.dot = tk.Canvas(bar, width=14, height=14, bg=BG, highlightthickness=0)
        self.dot.pack(side="left")
        self.dot_id = self.dot.create_oval(2, 2, 12, 12, fill=STATUS["idle"][0], outline="")
        self.status_label = ttk.Label(bar, text="Ready", foreground=MUTED)
        self.status_label.pack(side="left", padx=(6, 10))
        self.meter = tk.Canvas(bar, width=120, height=8, bg="#E5E7EB", highlightthickness=0)
        self.meter.pack(side="left")
        self.meter_bar = self.meter.create_rectangle(0, 0, 0, 8, fill="#16A34A", outline="")
        self.mute_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Mute voice", variable=self.mute_var, command=self._mute).pack(side="right")
        ttk.Button(bar, text="Stop speaking", command=self.agent.tts.cancel).pack(side="right", padx=8)

        bottom = ttk.Frame(self.root, padding=12)
        bottom.pack(fill="x", side="bottom")
        self.talk_btn = ttk.Button(bottom, text="Hold to talk", style="Talk.TButton")
        self.talk_btn.bind("<ButtonPress-1>", self._talk_down)
        self.talk_btn.bind("<ButtonRelease-1>", self._talk_up)
        self.entry_row = ttk.Frame(bottom)
        self.entry_row.pack(fill="x", side="bottom")
        self.entry = tk.Entry(self.entry_row, font=self.body_font, relief="solid", bd=1)
        self.entry.pack(side="left", fill="x", expand=True, ipady=6)
        self.entry.bind("<Return>", self._send)
        ttk.Button(self.entry_row, text="Send", style="Accent.TButton", command=self._send).pack(side="left", padx=(8, 0))
        chat_frame = ttk.Frame(self.root, padding=(12, 0, 12, 0))
        chat_frame.pack(fill="both", expand=True)
        self.chat = tk.Text(chat_frame, wrap="word", state="disabled", relief="flat", bg=BG,
                            font=self.body_font, padx=6, pady=6, spacing1=2, spacing3=2, cursor="arrow",
                            height=1, width=1)  # size comes from the window, not the widget
        scroll = ttk.Scrollbar(chat_frame, command=self.chat.yview)
        self.chat.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.chat.pack(side="left", fill="both", expand=True)
        self.chat.tag_configure("who", font=self.bold_font, foreground=MUTED, spacing1=10)
        self.chat.tag_configure("who_user", justify="right")
        self.chat.tag_configure("user", background=USER_BG, lmargin1=90, lmargin2=90, rmargin=6, justify="right")
        self.chat.tag_configure("agent", background=AGENT_BG, lmargin1=6, lmargin2=6, rmargin=90)
        self.chat.tag_configure("urdu", font=self.urdu_font, justify="right", wrap="none")
        self.chat.tag_configure("info", font=self.small_font, foreground=MUTED, justify="center",
                                spacing1=6, spacing3=6)
        self.chat.bind("<Configure>", self._resized)
        self._last_width = 0

        self.entry.focus_set()
        self._show_mode(self.agent.mode)

    # ---------- worker thread ----------
    def submit(self, fn):
        self.jobs.put(fn)
        self.listen_stop.set()  # stop listening so the job runs right away

    def _worker(self):
        while self.agent.running:
            try:
                job = self.jobs.get(timeout=0.1)
            except queue.Empty:
                if self.agent.mode == "continuous":
                    self.listen_stop.clear()
                    if self.jobs.empty():
                        self._safely(lambda: self.agent.continuous_step(stop_event=self.listen_stop))
                continue
            self._safely(job)
        self.events.put(("closed",))

    def _safely(self, fn):
        try:
            fn()
        except Exception as e:
            self.events.put(("info", f"Error: {e}"))
            self.events.put(("status", "idle"))

    # ---------- user actions ----------
    def _send(self, _event=None):
        text = self.entry.get().strip()
        if not text:
            return "break"
        self.entry.delete(0, "end")
        if not text.startswith("/"):
            self.add_message("user", text)
        self.submit(lambda: self.agent.handle(text, spoken=False))
        return "break"

    def _mode_clicked(self):
        mode = self.mode_var.get()
        self.submit(lambda: self.agent.switch_mode(mode, announce=False))

    def _lang_selected(self, _event=None):
        code = next(c for c, l in LANGS if l == self.lang_var.get())
        self.submit(lambda: self.agent.command(f"/lang {code}"))

    def _mute(self):
        self.agent.tts.enabled = not self.mute_var.get()
        if self.mute_var.get():
            self.agent.tts.cancel()

    def _talk_down(self, _event):
        if self.ptt_stop is not None:
            return
        self.ptt_stop = threading.Event()
        stop = self.ptt_stop
        self.submit(lambda: self.agent.ptt_record(stop_event=stop))

    def _talk_up(self, _event):
        if self.ptt_stop is not None:
            self.ptt_stop.set()
            self.ptt_stop = None

    def close(self):
        self.agent.running = False
        self.listen_stop.set()
        if self.ptt_stop:
            self.ptt_stop.set()
        self.agent.tts.cancel()
        self.root.destroy()

    # ---------- events from the agent ----------
    def _poll(self):
        try:
            while True:
                ev = self.events.get_nowait()
                if self.streaming and ev[0] in ("info", "say", "user"):
                    self.deferred.append(ev)  # don't break the message being written
                    continue
                self._apply(ev)
        except queue.Empty:
            pass
        self.root.after(50, self._poll)

    def _apply(self, ev):
        kind = ev[0]
        if kind == "user":
            self.add_message("user", ev[1], voice=ev[2])
        elif kind == "say":
            self.add_message("agent", ev[1])
        elif kind == "info":
            self.add_message("info", ev[1])
        elif kind == "agent_start":
            self.add_message("agent", "")
            self.streaming = True
        elif kind == "agent_piece":
            self.messages[-1]["text"] += ev[1]
            self._rerender_last()
        elif kind == "agent_end":
            self.streaming = False
            if self.messages and self.messages[-1]["role"] == "agent" and not self.messages[-1]["text"].strip():
                self.messages.pop()
                self._render_all()
            for held in self.deferred:
                self._apply(held)
            self.deferred.clear()
        elif kind == "status":
            self.state = ev[1]
            colour, text = STATUS.get(ev[1], STATUS["idle"])
            if ev[1] == "listening" and self.agent.wake.enabled and time_now() > self.agent.awake_until:
                text = f"Listening - say \"{self.agent.wake.phrase}\""
            self.dot.itemconfigure(self.dot_id, fill=colour)
            self.status_label.configure(text=text)
        elif kind == "status_note":
            self.status_label.configure(text=ev[1])
        elif kind == "mode":
            self.mode_var.set(ev[1])
            self._show_mode(ev[1])
        elif kind == "closed":  # the agent stopped (e.g. the user said "goodbye")
            self.root.after(1500, self.root.destroy)

    def _show_mode(self, mode):
        if mode == "ptt":
            self.talk_btn.pack(fill="x", side="top", pady=(0, 10), before=self.entry_row)
        else:
            self.talk_btn.pack_forget()

    def _meter(self):
        live = self.state in ("listening", "recording")
        level = self.agent.stt.level if live else 0.0
        frac = min(1.0, max(0.0, (level - 50) / 3000)) ** 0.5 if level > 50 else 0.0
        self.meter.coords(self.meter_bar, 0, 0, int(120 * frac), 8)
        self.root.after(80, self._meter)

    # ---------- chat rendering ----------
    def add_message(self, role, text, voice=False):
        self.messages.append({"role": role, "text": text, "voice": voice})
        self._insert(len(self.messages) - 1)
        self.chat.see("end")

    def _text_width(self) -> int:
        return max(200, self.chat.winfo_width() - 6 * 2 - 90 - 20)

    def _insert(self, i):
        m = self.messages[i]
        self.chat.configure(state="normal")
        self.chat.mark_set(f"msg{i}", "end-1c")
        self.chat.mark_gravity(f"msg{i}", "left")
        if m["role"] == "info":
            self.chat.insert("end", m["text"] + "\n", "info")
        else:
            who = ("You" + (" (voice)" if m["voice"] else "")) if m["role"] == "user" else "Agent"
            self.chat.insert("end", who + "\n", ("who", "who_user") if m["role"] == "user" else "who")
            body = m["text"] or "…"
            if script_language(body) == "ur":
                lines = wrap_words(body, self.urdu_font, self._text_width())
                self.chat.insert("end", "\n".join(rtl_line(l) for l in lines) + "\n", (m["role"], "urdu"))
            else:
                self.chat.insert("end", body + "\n", m["role"])
        self.chat.configure(state="disabled")

    def _rerender_last(self):
        i = len(self.messages) - 1
        self.chat.configure(state="normal")
        self.chat.delete(f"msg{i}", "end-1c")
        self.chat.configure(state="disabled")
        self._insert(i)
        self.chat.see("end")

    def _render_all(self):
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        for i in range(len(self.messages)):
            self._insert(i)
        self.chat.see("end")

    def _resized(self, event):
        if abs(event.width - self._last_width) > 8:
            self._last_width = event.width
            self.root.after_cancel(getattr(self, "_resize_job", "")) if getattr(self, "_resize_job", None) else None
            self._resize_job = self.root.after(150, self._render_all)

    def run(self):
        self.root.mainloop()


def time_now() -> float:
    import time
    return time.time()


def main():
    App().run()


if __name__ == "__main__":
    main()
