// Voice assistant: browser side.
// Listening uses the browser's speech recognition (Chrome / Edge); thinking and
// the voice come from the server (/api/chat = Gemini, /api/tts = gTTS).
// Learned memory is kept in this browser's localStorage and sent with each request.
"use strict";

const $ = (id) => document.getElementById(id);
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
const STT_CODES = { en: "en-US", ur: "ur-PK" };
const LANG_NAMES = { en: "English", ur: "Urdu", auto: "English + Urdu" };
const AUTO_LEARN_EVERY = 6;
const FOLLOW_UP_MS = 8000;
const MAX_HISTORY = 24;
const ECHO_GRACE_MS = 6000;  // after speaking, transcripts matching our own words are ignored this long

// ---------------------------------------------------------------- storage
const store = {
  get(key, fallback) {
    try { const v = localStorage.getItem("va." + key); return v === null ? fallback : JSON.parse(v); }
    catch { return fallback; }
  },
  set(key, value) { try { localStorage.setItem("va." + key, JSON.stringify(value)); } catch { /* private mode */ } },
};

const settings = Object.assign(
  { mode: "text", language: "auto", muted: false, wakeOn: false, wakePhrase: "hey assistant" },
  store.get("settings", {}));
const memory = Object.assign({ facts: [], examples: [] }, store.get("memory", {}));
let accessCode = store.get("code", "");

const state = {
  history: [],          // [{role: "user"|"model", text}]
  recentTurns: [],      // [[user, assistant]] since the last auto-learn
  turnsSinceLearn: 0,
  lastExchange: null,   // {user, assistant, el}
  lastLang: "en",       // language used last, for listening in auto mode
  busy: false,          // waiting for Gemini
  abort: null,
  followUpUntil: 0,
};

// ---------------------------------------------------------------- text helpers
const ARABIC = /[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]/g;
const LATIN = /[A-Za-z]/g;
function scriptLanguage(text) {
  return (text.match(ARABIC) || []).length > (text.match(LATIN) || []).length ? "ur" : "en";
}
const TOKEN = /[\p{L}\p{N}']+/gu;
const STOP = new Set("the a an is are to of and or in on for it i you me my what how do does can please that this".split(" "));
const tokens = (t) => new Set((t.toLowerCase().match(TOKEN) || []).filter((w) => !STOP.has(w)));

function charRatio(a, b) {  // 1 - normalised edit distance
  a = a.toLowerCase(); b = b.toLowerCase();
  if (!a.length && !b.length) return 1;
  let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    prev = cur;
  }
  return 1 - prev[b.length] / Math.max(a.length, b.length);
}
function similarity(a, b) {
  const ta = tokens(a), tb = tokens(b);
  const inter = [...ta].filter((w) => tb.has(w)).length;
  const union = new Set([...ta, ...tb]).size;
  return 0.7 * (union ? inter / union : 0) + 0.3 * charRatio(a.slice(0, 200), b.slice(0, 200));
}

// The agent's own words heard back through the mic are not an interruption.
function isEcho(heard, agentText) {
  const words = heard.toLowerCase().match(TOKEN) || [];
  if (!words.length) return true;
  const spoken = new Set(agentText.toLowerCase().match(TOKEN) || []);
  return words.filter((w) => spoken.has(w)).length / words.length >= 0.6;
}

function wakeMatch(text) {
  const words = (s) => s.toLowerCase().match(/[\p{L}\p{N}']+/gu) || [];
  const phrase = words(settings.wakePhrase).join(" ");
  if (!phrase) return { heard: true, rest: text.trim() };
  const heardWords = words(text);
  const k = phrase.split(" ").length;
  let best = 0, bestN = 0;
  for (let n = Math.max(1, k - 1); n <= k + 1 && n <= heardWords.length; n++) {
    const score = charRatio(heardWords.slice(0, n).join(" "), phrase);
    if (score > best) { best = score; bestN = n; }
  }
  if (best < 0.75) return { heard: false, rest: "" };
  const pieces = [...text.matchAll(/[\p{L}\p{N}']+/gu)];
  const end = pieces[bestN - 1].index + pieces[bestN - 1][0].length;
  return { heard: true, rest: text.slice(end).replace(/^[\s,.!?;:-]+/, "").trim() };
}

function clockText() {
  const d = new Date();
  const off = -d.getTimezoneOffset() / 60;
  const s = d.toLocaleString("en-GB", { weekday: "long", day: "2-digit", month: "long", year: "numeric",
    hour: "2-digit", minute: "2-digit", hour12: true });
  return `${s} (UTC${off >= 0 ? "+" : ""}${off})`;
}

// ---------------------------------------------------------------- server calls
async function api(path, body, signal) {
  const res = await fetch(path, {
    method: "POST", signal,
    headers: { "Content-Type": "application/json", "X-Access-Code": accessCode },
    body: JSON.stringify(body || {}),
  });
  if (res.status === 401) {
    await askForCode();
    return api(path, body, signal);
  }
  return res;
}

let codePromise = null;
function askForCode(wrong = false) {
  if (codePromise) return codePromise;
  const dlg = $("codeDialog");
  $("codeError").hidden = !accessCode && !wrong;
  codePromise = new Promise((resolve) => {
    $("codeForm").onsubmit = async (e) => {
      e.preventDefault();
      accessCode = $("codeInput").value.trim();
      const res = await fetch("/api/ping", { method: "POST", headers: { "X-Access-Code": accessCode } });
      if (res.status === 401) { $("codeError").hidden = false; $("codeInput").select(); return; }
      store.set("code", accessCode);
      dlg.close(); codePromise = null; resolve();
    };
  });
  dlg.showModal();
  return codePromise;
}

// ---------------------------------------------------------------- speaking
const MIN_FIRST_CHUNK = 12, MIN_CHUNK = 40, MAX_CHUNK = 220;
function takeChunk(buf, first) {
  const min = first ? MIN_FIRST_CHUNK : MIN_CHUNK;
  const re = /[.!?;:۔؟](?=\s)|\n/g;
  let m;
  while ((m = re.exec(buf))) {
    const end = m.index + m[0].length;
    if (end >= min) return [buf.slice(0, end), buf.slice(end)];
  }
  if (buf.length > MAX_CHUNK) {
    const cut = Math.max(buf.lastIndexOf(", ", MAX_CHUNK), buf.lastIndexOf(" ", MAX_CHUNK));
    if (cut > 0) return [buf.slice(0, cut + 1), buf.slice(cut + 1)];
  }
  return null;
}
const cleanForSpeech = (t) => t.replace(/```[\s\S]*?```/g, " (code omitted) ").replace(/[*_`#>|]/g, "")
  .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/\s+/g, " ").trim();

const speaker = {
  audio: new Audio(),
  buf: "", first: true, queue: [], playing: false, gen: 0, spoken: "", prevSpoken: "", endedAt: 0,
  begin() { this.cancel(); this.buf = ""; this.first = true; if (this.spoken) this.prevSpoken = this.spoken; this.spoken = ""; },
  // What the mic may still be hearing of our own voice: the browser delivers a transcript
  // a moment after the audio stops, so the echo check must outlast playback.
  get echoText() { return this.prevSpoken + " " + this.spoken; },
  get recentlySpoke() { return this.active || Date.now() - this.endedAt < ECHO_GRACE_MS; },
  feed(piece) {
    if (settings.muted) return;
    this.buf += piece;
    let c;
    while ((c = takeChunk(this.buf, this.first))) { this.buf = c[1]; this.first = false; this.enqueue(c[0]); }
  },
  end() { if (!settings.muted && this.buf.trim()) this.enqueue(this.buf); this.buf = ""; },
  say(text) { this.begin(); this.feed(text); this.end(); },
  enqueue(text) {
    text = cleanForSpeech(text);
    if (!text) return;
    const gen = this.gen;
    const audioUrl = api("/api/tts", { text })
      .then((r) => (r.ok ? r.blob() : Promise.reject(new Error("voice unavailable"))))
      .then((b) => URL.createObjectURL(b));
    audioUrl.catch(() => {});
    this.queue.push({ text, audioUrl, gen });
    if (!this.playing) this.next();
  },
  async next() {
    const item = this.queue.shift();
    if (!item) { this.playing = false; this.endedAt = Date.now(); updateStatus(); onSpeechDone(); return; }
    this.playing = true; updateStatus();
    let url;
    try { url = await item.audioUrl; } catch { if (item.gen === this.gen) this.next(); return; }
    if (item.gen !== this.gen) { URL.revokeObjectURL(url); return; }
    this.spoken += " " + item.text;
    this.audio.src = url;
    this.audio.onended = this.audio.onerror = () => { URL.revokeObjectURL(url); if (item.gen === this.gen) this.next(); };
    try { await this.audio.play(); } catch { URL.revokeObjectURL(url); if (item.gen === this.gen) this.next(); }
  },
  cancel() {
    this.gen++; this.queue = []; this.buf = "";
    this.audio.pause(); this.audio.removeAttribute("src");
    if (this.playing) { this.playing = false; this.endedAt = Date.now(); updateStatus(); }
  },
  get active() { return this.playing || this.queue.length > 0; },
};

// Browsers only allow sound after the first click/tap; play nothing once to unlock it.
document.addEventListener("pointerdown", () => {
  const a = speaker.audio;
  a.src = "data:audio/mp3;base64,SUQzBAAAAAAAI1RTU0UAAAAPAAADTGF2ZjU4Ljc2LjEwMAAAAAAAAAAAAAAA//tQAAAAAAAAAAAAAAAAAAAAAAAASW5mbwAAAA8AAAACAAACcQCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA//////////////////////////////////////////////////////////////////8AAAAATGF2YzU4LjEzAAAAAAAAAAAAAAAAJAAAAAAAAAAAAnGMHkkIAAAAAAAAAAAAAAAAAAAA";
  a.play().catch(() => {}).finally(() => { if (!speaker.playing) a.removeAttribute("src"); });
}, { once: true });

function onSpeechDone() {
  if (settings.mode === "continuous" && settings.wakeOn) state.followUpUntil = Date.now() + FOLLOW_UP_MS;
  // Drop whatever the recogniser half-heard of our own voice, so it can't come back as "you said".
  if (live) setTimeout(() => { if (live && !speaker.active) restartLive(); }, 300);
}

// ---------------------------------------------------------------- chat view
const chat = $("chat");
const thread = $("thread");
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}
function el(tag, cls, ...children) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  e.append(...children);
  return e;
}
function scrollDown() { thread.scrollTop = thread.scrollHeight; }
function updateWelcome() { $("welcome").hidden = chat.children.length > 0; }

function addMsg(kind, text = "", { voice = false } = {}) {
  const msg = el("div", "msg " + kind);
  const body = el("div", "body");
  if (kind === "user") {
    const bubble = el("div", "bubble");
    if (voice) bubble.append(el("div", "via", icon("mic"), "Voice"));
    bubble.append(body);
    msg.append(bubble);
  } else if (kind === "agent") {
    msg.append(el("div", "avatar", icon("wave")), el("div", "content", body));
  } else {
    msg.append(body);
  }
  chat.append(msg);
  setText(msg, text);
  updateWelcome();
  return msg;
}
function setText(msg, text) {
  msg.querySelector(".body").textContent = text;
  msg.querySelector(".body").dir = text && scriptLanguage(text) === "ur" ? "rtl" : "ltr";  // only the text runs right to left, not the layout
  scrollDown();
}
const info = (text, cls = "") => addMsg(("info " + cls).trim(), text);
function agentSay(text) { addMsg("agent", text); speaker.say(text); }

function addActions(msg, exchange) {
  const good = el("button", "", icon("thumb"), "Good answer");
  good.type = "button"; good.title = "Save this answer so I answer like this next time";
  good.onclick = () => {
    addExample(exchange.user, exchange.assistant, "liked");
    good.classList.add("done"); good.lastChild.textContent = "Saved";
  };
  const fix = el("button", "", icon("pencil"), "Correct");
  fix.type = "button"; fix.title = "Teach me a better answer";
  fix.onclick = () => {
    const better = prompt("What should the answer have been?", exchange.assistant);
    if (better && better.trim()) {
      correct(exchange, better.trim());
      setText(msg, better.trim());
      fix.classList.add("done"); fix.lastChild.textContent = "Corrected";
    }
  };
  (msg.querySelector(".content") || msg).append(el("div", "actions", good, fix));
}

// ---------------------------------------------------------------- memory
function saveMemory() { store.set("memory", memory); renderMemory(); }
function addFact(text, source = "user") {
  text = text.trim().replace(/\.$/, "");
  if (!text || memory.facts.some((f) => similarity(f.text, text) > 0.8)) return false;
  memory.facts.push({ text, source, ts: Date.now() / 1000 });
  saveMemory(); return true;
}
function forget(query) {
  const q = query.toLowerCase();
  const removed = memory.facts.filter((f) => f.text.toLowerCase().includes(q) || similarity(f.text, query) > 0.6);
  memory.facts = memory.facts.filter((f) => !removed.includes(f));
  saveMemory(); return removed.map((f) => f.text);
}
function addExample(user, assistant, source) {
  memory.examples = memory.examples.filter((e) => similarity(e.user, user) < 0.9);
  memory.examples.push({ user, assistant, source, ts: Date.now() / 1000 });
  saveMemory();
}
function correct(exchange, better) {
  addExample(exchange.user, better, "correction");
  const h = state.history;
  if (h.length && h[h.length - 1].role === "model" && h[h.length - 1].text === exchange.assistant) h[h.length - 1].text = better;
  exchange.assistant = better;
}
function renderMemory() {
  const list = $("factList"); list.replaceChildren();
  if (!memory.facts.length) {
    const li = document.createElement("li"); li.className = "empty"; li.textContent = "Nothing yet. Say \"remember that…\".";
    list.append(li);
  }
  memory.facts.forEach((f, i) => {
    const span = el("span", "", f.text); span.dir = "auto";
    if (f.source === "auto") span.append(el("span", "tag", "learned"));
    const del = el("button", "", icon("x")); del.type = "button"; del.title = "Forget this";
    del.onclick = () => { memory.facts.splice(i, 1); saveMemory(); };
    list.append(el("li", "", span, del));
  });
  const n = memory.examples.length;
  $("exampleCount").textContent = n ? `${n} saved answer${n === 1 ? "" : "s"}.` : "No saved answers yet.";
}

async function autoLearn() {
  const turns = state.recentTurns.splice(0);
  try {
    const res = await api("/api/learn", { turns, memory });
    if (!res.ok) return;
    const { facts = [] } = await res.json();
    const added = facts.filter((f) => addFact(f, "auto"));
    if (added.length) info("Learned: " + added.join("; "));
  } catch { /* learning is best-effort */ }
}

async function exportDataset() {
  if (!memory.examples.length) { info("No saved answers to export yet. Use Good answer or Correct first."); return; }
  let system = "You are a helpful voice assistant.";
  try { const r = await api("/api/system-prompt"); if (r.ok) system = (await r.json()).prompt; } catch { /* use default */ }
  const lines = memory.examples.map((e) => JSON.stringify({
    systemInstruction: { role: "system", parts: [{ text: system }] },
    contents: [{ role: "user", parts: [{ text: e.user }] }, { role: "model", parts: [{ text: e.assistant }] }],
  }));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "application/jsonl" }));
  a.download = "tuning_dataset.jsonl"; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  info(`Downloaded ${lines.length} example${lines.length === 1 ? "" : "s"} in Vertex AI tuning format.`);
}

// ---------------------------------------------------------------- talking to Gemini
async function converse(text, voice) {
  speaker.begin();
  state.busy = true; updateStatus();
  const msgEl = addMsg("agent", "");
  const controller = new AbortController();
  state.abort = controller;
  let reply = "", failed = null;
  try {
    const res = await api("/api/chat", {
      text, history: state.history.slice(-MAX_HISTORY), memory,
      language: settings.language, clock: clockText(),
    }, controller.signal);
    if (!res.ok) {
      let msg = `server error ${res.status}`;
      try { msg = (await res.json()).error || msg; } catch { /* not JSON */ }
      throw new Error(msg);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      pending += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = pending.indexOf("\n")) >= 0) {
        const line = pending.slice(0, nl); pending = pending.slice(nl + 1);
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        if (ev.type === "text") { reply += ev.text; setText(msgEl, reply); speaker.feed(ev.text); }
        else if (ev.type === "tool" && ev.name === "get_weather") {
          msgEl.querySelector(".content").prepend(el("div", "tool", icon("cloud"), `Checking the weather for ${ev.args.city || "?"}…`));
        } else if (ev.type === "error") failed = ev.message;
      }
    }
  } catch (e) {
    if (e.name === "AbortError") failed = reply ? null : "stopped";
    else failed = e.message || String(e);
  }
  state.busy = false; state.abort = null;
  msgEl.querySelector(".tool")?.remove();
  if (!reply.trim()) {
    msgEl.remove();
    if (failed !== "stopped") addMsg("info error", `Couldn't get an answer: ${failed || "empty reply"}. Try again in a moment.`);
    updateStatus();
    return;
  }
  speaker.end();
  reply = reply.trim();
  const exchange = { user: text, assistant: reply };
  addActions(msgEl, exchange);
  state.lastExchange = exchange;
  state.history.push({ role: "user", text }, { role: "model", text: reply });
  state.history = state.history.slice(-MAX_HISTORY);
  if (settings.language === "auto") setLastLang(scriptLanguage(reply));
  state.recentTurns.push([text, reply]);
  if (++state.turnsSinceLearn >= AUTO_LEARN_EVERY) { state.turnsSinceLearn = 0; autoLearn(); }
  updateStatus();
  if (!speaker.active) onSpeechDone();
}

// ---------------------------------------------------------------- commands
const VOICE = {
  mode: /^(switch|change|go) to (text|typing|push[ -]?to[ -]?talk|continuous|hands[ -]?free)( mode)?$/,
  lang: /^(switch to|speak|use|talk in|change language to) (urdu|english|auto|automatic)( language| mode)?$/,
  quit: /^(goodbye|good bye|bye|stop listening|exit|quit)$/,
  good: /^(good|great|perfect|nice) (answer|job|response)$/,
  correct: /^correction[,:]?\s+(.+)$/i,
  remember: /^(please )?remember (that )?(.+)$/i,
  forget: /^(please )?forget (that |about )?(.+)$/i,
};
const modeFromWords = (w) => (w.startsWith("text") || w === "typing" ? "text" : w.startsWith("push") ? "ptt" : "continuous");

function voiceCommand(text) {
  const t = text.toLowerCase().replace(/[.!?،۔]+$/, "").trim();
  let m;
  if ((m = VOICE.mode.exec(t))) { setMode(modeFromWords(m[2])); return true; }
  if ((m = VOICE.lang.exec(t))) { setLanguage(m[2].startsWith("auto") ? "auto" : m[2] === "urdu" ? "ur" : "en", true); return true; }
  if (VOICE.quit.test(t)) { agentSay("Okay, I'll stop listening. Tap the voice button to talk again."); setMode("text", false); return true; }
  if (VOICE.good.test(t)) { markGood(); return true; }
  if ((m = VOICE.correct.exec(text.trim()))) { applyCorrection(m[1]); return true; }
  if ((m = VOICE.remember.exec(text.trim()))) { remember(m[3]); return true; }
  if ((m = VOICE.forget.exec(text.trim()))) { forgetSay(m[3]); return true; }
  return false;
}
function markGood() {
  if (!state.lastExchange) { agentSay("There's no answer to save yet."); return; }
  addExample(state.lastExchange.user, state.lastExchange.assistant, "liked");
  agentSay("Thanks. I'll answer like that next time.");
}
function applyCorrection(better) {
  if (!state.lastExchange) { agentSay("There's no answer to correct yet."); return; }
  correct(state.lastExchange, better.trim());
  agentSay("Got it. I'll use that answer from now on.");
}
function remember(fact) { agentSay(addFact(fact) ? `I'll remember that ${fact.replace(/\.$/, "")}.` : "I already know that."); }
function forgetSay(what) {
  const removed = forget(what);
  agentSay(removed.length ? `Forgotten: ${removed.join("; ")}.` : `I didn't have anything about ${what}.`);
}

const HELP = `Commands (type them, or say the spoken version):
/mode continuous | text          ("switch to continuous", "stop listening")
/lang en | ur | auto             ("switch to Urdu")
/remember <fact>                 ("remember that I live in Lahore")
/forget <topic>                  ("forget my address")
/good                            ("good answer")
/correct <better answer>         ("correction, …")
/facts   /export   /reset   /mute   /unmute   /help`;

function slashCommand(line) {
  const [cmd, ...rest] = line.slice(1).split(" ");
  const arg = rest.join(" ").trim();
  switch (cmd.toLowerCase()) {
    case "help": info(HELP, "block"); break;
    case "mode": if (["text", "ptt", "continuous"].includes(arg)) setMode(arg); else info("Use /mode continuous or /mode text."); break;
    case "lang": if (["en", "ur", "auto"].includes(arg)) setLanguage(arg, true); else info("Use /lang en, /lang ur or /lang auto."); break;
    case "remember": arg ? remember(arg) : info("Usage: /remember <fact>"); break;
    case "forget": arg ? forgetSay(arg) : info("Usage: /forget <topic>"); break;
    case "good": markGood(); break;
    case "correct": arg ? applyCorrection(arg) : info("Usage: /correct <better answer>"); break;
    case "facts": info(memory.facts.length ? memory.facts.map((f) => "• " + f.text).join("\n") : "I haven't learned anything yet.", "block"); break;
    case "export": exportDataset(); break;
    case "reset": resetConversation(); break;
    case "mute": setMuted(true); break;
    case "unmute": setMuted(false); break;
    default: info(`Unknown command /${cmd}. Type /help.`);
  }
}

function handleInput(text, voice) {
  text = text.trim();
  if (!text) return;
  if (state.busy) return;
  if (settings.language === "auto" && !voice) setLastLang(scriptLanguage(text));
  addMsg("user", text, { voice });
  if (text.startsWith("/")) { slashCommand(text); return; }
  if (voiceCommand(text)) return;
  converse(text, voice);
}

function resetConversation() {
  stopAll();
  state.history = []; state.lastExchange = null; state.recentTurns = []; state.turnsSinceLearn = 0;
  chat.replaceChildren();
  updateWelcome();
  info("New conversation. What I've learned about you is kept.");
}

// ---------------------------------------------------------------- listening
let live = null;       // continuous recogniser
let liveInterim = "";  // words heard in voice chat that the browser hasn't finalised yet
let ptt = null;        // push-to-talk recogniser
let micBlocked = false;

function sttLang() {
  const lang = settings.language === "auto" ? state.lastLang : settings.language;
  return STT_CODES[lang];
}
function setLastLang(lang) {
  if (lang === state.lastLang) return;
  state.lastLang = lang;
  if (live) restartLive();
  updateHint();
}

function micError(e) {
  if (e.error === "not-allowed" || e.error === "service-not-allowed") {
    micBlocked = true;
    info("I can't use the microphone. Allow it in the browser's address bar, then try again.");
    setMode("text", false);
  } else if (e.error === "network") {
    info("Speech recognition needs an internet connection.");
  } else if (e.error === "language-not-supported") {
    info(`This browser can't recognise ${LANG_NAMES[settings.language === "auto" ? state.lastLang : settings.language]} speech.`);
  }
}

function startLive() {
  if (settings.mode !== "continuous" || state.micPaused || live || !SR) return;
  const r = new SR();
  r.lang = sttLang(); r.continuous = true; r.interimResults = true;
  r.onresult = (e) => {
    let interim = "";
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const res = e.results[i];
      if (res.isFinal) onHeard(res[0].transcript);
      else interim += res[0].transcript;
    }
    if (!speaker.active && !state.busy) { liveInterim = interim.trim(); $("interim").textContent = interim; }
    $("voiceSend").disabled = !liveInterim;
  };
  r.onerror = micError;
  r.onend = () => { if (live === r) { live = null; if (settings.mode === "continuous" && !micBlocked) setTimeout(startLive, 250); } updateStatus(); };
  try { r.start(); live = r; micBlocked = false; } catch { /* already starting */ }
  updateStatus();
}
function stopLive() {
  const r = live; live = null;
  if (r) { r.onend = null; try { r.abort(); } catch { /* ignore */ } }
  liveInterim = ""; $("interim").textContent = ""; $("voiceSend").disabled = true;
  updateStatus();
}
// Send button in voice chat: don't wait for the pause, send what was heard so far.
function sendLiveNow() {
  const text = liveInterim;
  if (!text || !live) return;
  restartLive();             // drops the unfinished phrase so it isn't sent twice
  onHeard(text);
}
function restartLive() { stopLive(); startLive(); }

function onHeard(text) {
  text = text.trim();
  liveInterim = ""; $("interim").textContent = ""; $("voiceSend").disabled = true;
  if (!text || state.busy) return;
  if (speaker.recentlySpoke && isEcho(text, speaker.echoText)) return;  // our own voice coming back through the mic
  if (speaker.active) {
    speaker.cancel();
    info("Interrupted");
  }
  if (settings.wakeOn && Date.now() > state.followUpUntil) {
    const { heard, rest } = wakeMatch(text);
    if (!heard) { $("interim").textContent = `Say "${settings.wakePhrase}" first.`; return; }
    if (!rest) { agentSay("Yes?"); return; }
    text = rest;
  }
  state.followUpUntil = 0;
  handleInput(text, true);
}

let pttTap = false;     // true when the mic was tapped (not held): a second tap sends
function setRecording(on) {
  $("textBar").classList.toggle("recording", on);
  $("recBar").hidden = !on;
  $("textInput").hidden = on;
  $("micBtn").classList.toggle("active", on);
  $("micBtn").title = on ? "Send what I said" : "Hold to talk, or tap to dictate";
  $("recCancel").hidden = !on;
  $("recSend").hidden = !on;
  if (on) { $("sendBtn").hidden = true; $("voiceBtn").hidden = true; } else syncComposer();
}
const recHint = () => (pttTap ? "Listening… tap send when you're done" : "Listening… release to send");
function pttStart() {
  if (ptt || !SR || state.busy || settings.mode === "continuous") return;
  speaker.cancel();
  const r = new SR();
  r.lang = sttLang(); r.continuous = true; r.interimResults = true;
  let heard = "";
  r.onresult = (e) => {
    heard = Array.from(e.results, (res) => res[0].transcript).join(" ").replace(/\s+/g, " ");
    $("recText").textContent = heard.trim() || recHint();
  };
  r.onerror = micError;
  r.onend = () => {
    ptt = null; pttTap = false; setRecording(false); updateStatus();
    if (heard.trim() && !r.cancelled) handleInput(heard, true);
  };
  try { r.start(); } catch { return; }
  ptt = r; pttTap = false;
  $("recText").textContent = recHint();
  setRecording(true);
  updateStatus();
}
function pttStop() { if (ptt) try { ptt.stop(); } catch { /* ignore */ } }
function pttCancel() { if (ptt) { ptt.cancelled = true; try { ptt.abort(); } catch { /* ignore */ } } }

// ---------------------------------------------------------------- status and controls
const STATUS_TEXT = { idle: "Ready", listening: "Listening", recording: "Recording", thinking: "Thinking", speaking: "Speaking", paused: "Microphone off" };
function updateStatus() {
  const voice = settings.mode === "continuous";
  const s = state.busy ? "thinking" : speaker.active ? "speaking" : ptt ? "recording" : live ? "listening"
    : voice && state.micPaused ? "paused" : "idle";
  document.body.dataset.status = s;
  $("statusText").textContent = STATUS_TEXT[s];
  $("stopBtn").hidden = !(state.busy || speaker.active);
  if (voice) {
    const lang = LANG_NAMES[settings.language === "auto" ? state.lastLang : settings.language];
    const wake = settings.wakeOn ? `Say "${settings.wakePhrase}", then your question` : `Listening in ${lang}`;
    $("liveHint").textContent = {
      listening: wake, speaking: "Speaking. Talk to interrupt", thinking: "Thinking",
      paused: "Microphone off. Tap the mic to talk", idle: "Starting the microphone",
    }[s] || wake;
  }
}
const updateHint = updateStatus;
function syncComposer() {
  const typed = $("textInput").value.trim() !== "";
  $("sendBtn").hidden = !typed;
  $("voiceBtn").hidden = typed;
}
function setMicPaused(on) {
  state.micPaused = on;
  $("micToggle").setAttribute("aria-pressed", String(on));
  $("micToggle").title = on ? "Turn on microphone" : "Turn off microphone";
  $("micToggle").querySelector("use").setAttribute("href", on ? "#i-mic-off" : "#i-mic");
  if (on) stopLive(); else startLive();
  updateStatus();
}

// "continuous" is the voice chat screen; "text" is the message box, whose mic button
// does push to talk. Voice never starts by itself: the browser needs a click first.
function setMode(mode, announce = true) {
  if (mode === "ptt") {
    mode = "text";
    if (announce) info("Hold the mic button, or the space bar, to talk.");
    announce = false;
  }
  if (mode === "continuous" && !SR) { info("Voice chat needs Chrome or Edge. Typing still works here."); mode = "text"; }
  const voice = mode === "continuous";
  settings.mode = mode;
  $("voicePanel").hidden = !voice;
  $("textBar").hidden = voice;
  document.querySelector(".fineprint").hidden = voice;
  pttCancel();
  state.micPaused = false;
  setMicPaused(false);
  if (voice) { micBlocked = false; startLive(); } else stopLive();
  updateStatus();
  if (announce) info(voice ? "Voice chat started" : "Voice chat ended");
}
function setLanguage(lang, announce = false) {
  settings.language = lang; store.set("settings", settings);
  $("langSelect").value = lang;
  if (lang !== "auto") state.lastLang = lang;
  if (live) restartLive();
  updateHint();
  if (announce) agentSay(lang === "ur" ? "ٹھیک ہے، اب میں اردو میں بات کروں گا۔" : `Language set to ${LANG_NAMES[lang]}.`);
}
function setMuted(on) {
  settings.muted = on; store.set("settings", settings);
  if (on) speaker.cancel();
  $("muteBtn").querySelector("use").setAttribute("href", on ? "#i-mute" : "#i-vol");
  $("muteBtn").setAttribute("aria-pressed", String(on));
  $("muteBtn").title = on ? "Unmute voice" : "Mute voice";
}
function stopAll() {
  state.abort?.abort();
  speaker.cancel();
  updateStatus();
}

// ---------------------------------------------------------------- wiring
$("voiceBtn").onclick = () => setMode("continuous");
$("endVoice").onclick = () => { stopAll(); setMode("text"); };
$("micToggle").onclick = () => setMicPaused(!state.micPaused);
$("voiceSend").onclick = sendLiveNow;
$("recCancel").onclick = pttCancel;
$("recSend").onclick = pttStop;
$("textInput").addEventListener("input", syncComposer);
$("langSelect").onchange = (e) => setLanguage(e.target.value);
$("muteBtn").onclick = () => setMuted(!settings.muted);
$("stopBtn").onclick = stopAll;
$("textBar").onsubmit = (e) => { e.preventDefault(); const t = $("textInput").value; $("textInput").value = ""; syncComposer(); handleInput(t, false); };

// Mic button: hold to talk and release to send, or tap once to start and tap again to send.
const TAP_MS = 350;
const mic = $("micBtn");
let pressedAt = 0, pressStopped = false;
mic.addEventListener("pointerdown", (e) => {
  if (e.button > 0) return;
  e.preventDefault();
  pressStopped = false;
  if (ptt) { pressStopped = true; pttStop(); return; }       // second tap sends
  mic.setPointerCapture(e.pointerId);
  pressedAt = Date.now();
  pttStart();
});
mic.addEventListener("pointerup", () => {
  if (pressStopped || !ptt) return;
  if (Date.now() - pressedAt < TAP_MS) { pttTap = true; $("recText").textContent = recHint(); }
  else pttStop();
});
mic.addEventListener("pointercancel", () => { if (!pttTap) pttStop(); });
mic.addEventListener("contextmenu", (e) => e.preventDefault());
mic.addEventListener("keydown", (e) => {                       // keyboard: Enter/Space toggles
  if (e.key !== "Enter" && e.key !== " ") return;
  e.preventDefault(); e.stopPropagation();
  if (e.repeat) return;
  if (ptt) pttStop(); else { pttStart(); pttTap = true; $("recText").textContent = recHint(); }
});
const typing = () => ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
document.addEventListener("keydown", (e) => {
  const free = settings.mode === "text" && !typing() && !document.activeElement?.closest("button");
  if (e.code === "Space" && free && !e.repeat) { e.preventDefault(); pttStart(); }
  if (e.key === "Escape") {
    if (drawer.classList.contains("open")) setDrawer(false);
    else if (ptt) pttCancel();
    else if (state.busy || speaker.active) stopAll();
    else if (settings.mode === "continuous") setMode("text");
  }
});
document.addEventListener("keyup", (e) => { if (e.code === "Space" && ptt && !pttTap) { e.preventDefault(); pttStop(); } });

const drawer = $("drawer");
function setDrawer(open) {
  drawer.classList.toggle("open", open);
  drawer.inert = !open;
  drawer.setAttribute("aria-hidden", String(!open));
  $("scrim").hidden = !open;
  $("menuBtn").setAttribute("aria-expanded", String(open));
  (open ? $("closeDrawer") : $("menuBtn")).focus();
}
$("menuBtn").onclick = () => setDrawer(!drawer.classList.contains("open"));
$("closeDrawer").onclick = () => setDrawer(false);
$("scrim").onclick = () => setDrawer(false);
document.querySelectorAll(".chip").forEach((c) => (c.onclick = () => handleInput(c.dataset.say, false)));
$("wakeOn").checked = settings.wakeOn;
$("wakePhrase").value = settings.wakePhrase;
$("wakeOn").onchange = (e) => { settings.wakeOn = e.target.checked; store.set("settings", settings); updateHint(); };
$("wakePhrase").onchange = (e) => { settings.wakePhrase = e.target.value.trim() || "hey assistant"; e.target.value = settings.wakePhrase; store.set("settings", settings); updateHint(); };
$("factForm").onsubmit = (e) => { e.preventDefault(); const t = $("factInput").value; $("factInput").value = ""; if (t.trim()) addFact(t); };
$("exportBtn").onclick = exportDataset;
$("resetBtn").onclick = () => { setDrawer(false); resetConversation(); };
$("clearBtn").onclick = () => {
  if (!confirm("Erase everything I've learned about you in this browser?")) return;
  memory.facts = []; memory.examples = []; saveMemory(); info("Memory erased.");
};

// ---------------------------------------------------------------- start
(async function start() {
  $("langSelect").value = settings.language;
  if (settings.language !== "auto") state.lastLang = settings.language;
  setMuted(settings.muted);
  renderMemory();
  if (!SR) ["micBtn", "voiceBtn"].forEach((id) => { $(id).disabled = true; $(id).title = "Voice needs Chrome or Edge"; });
  try {
    const res = await fetch("/api/ping", { method: "POST", headers: { "X-Access-Code": accessCode } });
    if (res.status === 401) await askForCode(Boolean(accessCode));
  } catch { info("Can't reach the server. Check your connection."); }
  // Never start listening on page load: voice starts only when the user presses a button.
  setMode("text", false);
  syncComposer();
})();
