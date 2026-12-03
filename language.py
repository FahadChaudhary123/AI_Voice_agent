"""English / Urdu support.

LANGUAGE setting:
  en    English only
  ur    Urdu only
  auto  recognise both (two parallel requests), reply in whichever the user spoke
"""
import re

LANGS = ("en", "ur", "auto")
STT_CODES = {"en": "en-US", "ur": "ur-PK"}
NAMES = {"en": "English", "ur": "Urdu", "auto": "auto (English + Urdu)"}

_ARABIC_SCRIPT = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
_LATIN = re.compile(r"[A-Za-z]")


def script_language(text: str) -> str:
    """'ur' if the text is mostly Urdu (Arabic) script, else 'en'."""
    return "ur" if len(_ARABIC_SCRIPT.findall(text)) > len(_LATIN.findall(text)) else "en"


def reply_instruction(setting: str) -> str:
    if setting == "ur":
        return ("Always reply in Urdu, written in Urdu script (not Roman Urdu), "
                "because your reply is read aloud by an Urdu voice.")
    if setting == "auto":
        return ("Reply in the language the user used: English for English, Urdu for Urdu. "
                "If the user writes Urdu in Latin letters (Roman Urdu), reply in Urdu script. "
                "Write Urdu replies only in Urdu script, because they are read aloud by an Urdu voice.")
    return "Reply in English."


def script_hint(text: str) -> str | None:
    """In auto mode, a reminder for a typed message in English letters: Gemini otherwise
    sometimes answers simple English questions in Urdu (e.g. when the user's name is Urdu)."""
    if script_language(text) == "ur":
        return None
    return ("[The user wrote this in English letters. If it is English, reply in English. "
            "Only if it is Urdu written in English letters (Roman Urdu), reply in Urdu script.]")


def both_readings_note(chosen: str, alternatives: dict[str, str]) -> str | None:
    """In auto mode, tell Gemini every reading of the speech, so it can tell which
    language was really spoken (the Urdu recogniser writes English speech in Urdu
    script, e.g. 'کین یو ٹیل می' for 'can you tell me', often with high confidence)."""
    readings = {lang: t for lang, t in alternatives.items() if t and t != chosen}
    if not readings:
        return None
    others = "; ".join(f'as {NAMES[lang]}: "{t}"' for lang, t in readings.items())
    return (f"[Voice input. The speech recogniser also heard this {others}. Work out which "
            "reading matches what the user really said, answer that, and reply in the language "
            "the user actually spoke. English written in Urdu script is English.]")


def pick_transcript(results: dict[str, tuple[str, float | None]], preferred: str) -> tuple[str, str]:
    """Choose between per-language recognition results.

    results: {lang: (transcript, confidence or None)}. Google often omits the
    confidence, so a missing one counts as 0.7. The language used last gets a
    small bonus so the agent doesn't flip languages on an unclear phrase.
    Returns (text, lang), or ("", preferred) if nothing was recognised.
    """
    best, best_score = ("", preferred), -1.0
    for lang, (text, conf) in results.items():
        if not text.strip():
            continue
        score = (conf if conf is not None else 0.7) + (0.1 if lang == preferred else 0.0)
        if score > best_score:
            best, best_score = (text.strip(), lang), score
    return best
