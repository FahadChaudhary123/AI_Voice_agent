# Voice AI agent

Speech recognition (speech to text) → Gemini (the brain) → gTTS (text to speech), with three input modes and a learning system that picks up new patterns as you use it.

## Setup (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then put your GEMINI_API_KEY in .env
python agent.py             # or: python agent.py --mode continuous
```

After setup you can start it with `run.bat` (or `run.bat continuous`, `run.bat ptt`), or open the desktop window with `run_gui.bat`.

Get a key at https://aistudio.google.com/apikey. Speech recognition (Google Web Speech) and gTTS both need an internet connection.

## Desktop window

`run_gui.bat` (or `python gui.py`) opens a window instead of the terminal:
- Mode buttons, a language menu, **Stop speaking** and **Mute voice**.
- A status dot (Ready / Listening / Recording / Thinking / Speaking) and a microphone level meter.
- The chat, with Urdu shown right to left. Tk draws words left to right, so the window lays out Urdu lines itself.
- In push-to-talk mode, hold the **Hold to talk** button while you speak.
- Typing works in every mode, including commands such as `/facts`.

## Web version (browser and phone)

The same assistant also runs as a website, deployed on Vercel from this repo (every push to `main` redeploys it).
- Open it in **Chrome or Edge** (desktop or Android). Voice input uses the browser's speech recognition; other browsers get text mode only.
- Nothing listens until you press a button:
  - **Mic button** in the message box: hold it while you speak and release to send, or tap once to start, then press the send arrow (or ✕ to cancel). Holding the space bar does the same.
  - **Voice chat button** (the wave, shown while the box is empty): a hands-free conversation like the desktop's continuous mode. It sends by itself when you pause, or press **Send** to send straight away. Talk to interrupt. The mic button there turns the microphone off; **End** goes back to typing.
- Voice commands, the wake word (voice chat only), English/Urdu and learning work as in the desktop app.
- Each reply has **Good answer** and **Correct** buttons. What it learns is saved in that browser only. The settings menu shows it and can download it as a fine-tuning dataset.
- Auto language: the browser can only listen in one language at a time, so it listens in the language you used last. Say "switch to Urdu" or pick the language from the menu to change it.
- `api/index.py` is the server (Gemini through `brain.py`, voice through gTTS); `public/` is the page.

Vercel settings (Project → Settings → Environment Variables): `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_FALLBACK_MODELS`, and `ACCESS_CODE`. With `ACCESS_CODE` set, visitors must type the code once, so people who find the URL can't use up your Gemini quota.

Run it locally: `pip install flask`, then `python api/index.py` and open http://localhost:8000 (set `PORT` to use another port).

## Modes

| Mode | Start with | How it works |
|---|---|---|
| Text | `--mode text` | Type messages. Replies are printed (set `SPEAK_IN_TEXT_MODE=true` to also hear them). |
| Push-to-talk | `--mode ptt` | Press Enter to start recording and Enter again to stop. You can still type messages or commands at the prompt. |
| Continuous | `--mode continuous` | Hands-free. It measures room noise, then detects when you start and stop speaking. Press Ctrl+C to go back to text mode. |

Switch modes at any time with `/mode text|ptt|continuous`, or say "switch to text mode", "switch to push to talk" or "switch to continuous mode".

## Wake word (continuous mode)

In continuous mode the agent only answers speech that starts with the wake word (default "hey assistant"), for example "hey assistant, what's the weather?". Saying just "hey assistant" gets a "Yes?". For `FOLLOW_UP_SECONDS` after each reply (default 8), follow-up questions don't need the wake word. Change it with `WAKE_WORD=` in `.env` or `/wake <phrase>`, and turn it off with `/wake off` or an empty `WAKE_WORD=`.

## Interrupting the agent (continuous mode)

Start talking while the agent is speaking and it stops, then listens to the rest of what you say. You don't need to repeat yourself. It works with your laptop speakers; headphones aren't needed.

The microphone also hears the agent's own voice, so detection has two steps. First it spots loud audio that doesn't match how loud the agent is playing. Then it sends that snippet to speech recognition: if the words are the agent's own (echo), it keeps talking. Because of this check, it stops about 2–3 seconds after you start talking. Turn it off with `BARGE_IN=false` or `/bargein off`.

## English and Urdu

`LANGUAGE` in `.env`: `auto` (default), `en` or `ur`. Switch while running with `/lang`, or say "switch to Urdu" / "switch to English".

- **auto**: every phrase goes to the English and Urdu recognisers at the same time, and Gemini gets both readings. The Urdu recogniser often writes English speech in Urdu script, so Gemini decides which language you really spoke and answers in it.
- Typed Roman Urdu ("aap kaise hain") gets a reply in Urdu script.
- Each sentence is spoken with the English or Urdu gTTS voice, depending on its script.
- If you only ever speak one language, setting `en` or `ur` is the most accurate.

## Offline speech recognition (Whisper)

Set `STT_ENGINE=whisper` to recognise speech on your computer with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) instead of Google:

```powershell
pip install -r requirements-offline.txt
```

The model (`WHISPER_MODEL`) downloads once into `models/`. After that, no audio leaves your computer. Gemini and gTTS still need the internet.

It is slower than Google (about 1 s). Measured on a laptop CPU (Intel 11th gen, no GPU) with the `small` model: about 1.9 s per phrase with the language set (`LANGUAGE=en` or `ur`), and about 3.6 s on `auto`, because detecting the language runs the model twice.
- `small` (the default) handled Urdu far better than `base`, which heard Urdu as English, and was hardly slower. Use `small` or larger.
- Whisper often labels spoken Urdu as Hindi, so in auto mode the agent re-transcribes those phrases as Urdu.

Interrupting the agent also waits for Whisper, so it takes longer than with Google.

## Live information

- **Date and time:** included in every request, so "what day is it?" and "what time is it?" work.
- **Weather:** Gemini calls a built-in weather tool backed by [Open-Meteo](https://open-meteo.com). It's free, needs no key, and gives current conditions plus today's and tomorrow's forecast. Only the city name is sent.
- **Google Search** (news, prices, scores): offered to Gemini when `LIVE_SEARCH=true`. Free-tier keys often have no Search quota. In that case the agent turns search off for 30 minutes and answers from Gemini's own knowledge, saying it may be out of date. With billing enabled on your key, search works with no changes.

Add more tools in `tools.py`: write a function, add it to `FUNCTIONS`, and describe it in `DECLARATIONS`.

## How it learns

| Teach it | Type | Or say | What happens |
|---|---|---|---|
| A fact | `/remember I live in Lahore` | "remember that I live in Lahore" | Added to every prompt from then on |
| A better answer | `/correct <the answer you wanted>` | "correction, ..." | Saved as an example; similar questions get answered the same way |
| A good answer | `/good` | "good answer" | Saved as an example to copy |
| Remove something | `/forget Lahore` | "forget Lahore" | Deletes matching facts |
| Nothing | (just talk) | | Every `AUTO_LEARN_EVERY` turns, Gemini pulls lasting facts and preferences out of the conversation |

`/facts` shows everything it has learned. It is all saved in `data/memory.json`, and every exchange is logged to `data/conversations.jsonl`.

On each turn the agent picks the most similar learned examples and puts them in Gemini's system prompt as few-shot examples. That way it adapts right away, with no training step.

## Real fine-tuning (optional)

The Gemini Developer API (API keys) does not offer model tuning; Google Cloud Vertex AI does. To build what the agent learned into a tuned model:

1. `/export` writes `data/finetune_dataset.jsonl` from your corrections and liked answers. `/export --all` also includes the whole conversation log. Aim for at least 100 examples.
2. Upload it: `gcloud storage cp data/finetune_dataset.jsonl gs://YOUR_BUCKET/`
3. `python tune_vertex.py --project YOUR_PROJECT --bucket-uri gs://YOUR_BUCKET/finetune_dataset.jsonl`
4. Put the printed endpoint in `.env` as `GEMINI_MODEL`, and set `USE_VERTEX=true` and `GOOGLE_CLOUD_PROJECT`.

This needs a Google Cloud project with billing and `gcloud auth application-default login`.

## Files

- `agent.py`: main loop, the three modes, commands, voice commands, wake word
- `stt.py`: microphone capture (sounddevice), voice-activity detection, push-to-talk, recognition in English/Urdu, interrupt detection
- `brain.py`: Gemini chat with streaming, model fallback, and automatic fact extraction
- `tts.py`: gTTS synthesis sentence by sentence, and playback (pygame; falls back to Windows MCI)
- `language.py`, `wake.py`: language handling and wake-word matching
- `tools.py`: live-information tools Gemini can call (weather), and the current date/time
- `gui.py`, `ui.py`: the desktop window, and the console/window output interface
- `whisper_engine.py`: offline speech recognition
- `learning.py`: learned facts and examples, retrieval, dataset export
- `tune_vertex.py`: Vertex AI supervised fine-tuning job
- `config.py`: settings from `.env`
- `api/index.py`, `public/`, `vercel.json`: the web version (server, page, Vercel settings)

## Speed

Replies start speaking about 2 seconds after you stop talking:
- The reply is streamed, and each sentence is spoken as soon as it is ready.
- Gemini's "thinking" is set to minimal.
- A model that errors or doesn't start answering within `FIRST_RESPONSE_SECONDS` (default 5) is skipped for a minute and the next one in `GEMINI_FALLBACK_MODELS` is used. A quick check at startup finds a slow or failing model before you speak.

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

The tests use stand-ins for Gemini, the microphone and the speakers, so they run offline in about 20 seconds. The echo tests replay `tests/fixtures/echo_trace.json`, a recording of mic levels made while the agent talked through laptop speakers.

## Tuning tips

- Continuous mode cuts you off too early: raise `SILENCE_SECONDS` (for example 1.3).
- It responds to background noise: restart continuous mode in a quieter moment so it recalibrates.
- Press Ctrl+C while it is speaking to cut the reply short (in any mode).
- It interrupts itself or misses your interruptions: run with `VOICE_AGENT_DEBUG=1` to see errors from the interrupt detector, or turn it off with `/bargein off`.
