"""Loads settings from environment variables / .env file."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    api_key: str
    model: str
    language: str          # en | ur | auto
    tts_tld: str
    default_mode: str
    speak_in_text_mode: bool
    auto_learn_every: int
    silence_seconds: float
    data_dir: Path
    use_vertex: bool = False
    gcp_project: str = ""
    gcp_location: str = "us-central1"
    fallback_models: list[str] = field(default_factory=list)
    max_concurrent_llm_calls: int = 2
    wake_word: str = ""
    follow_up_seconds: float = 8.0
    barge_in: bool = True
    live_search: bool = True
    stt_engine: str = "google"
    whisper_model: str = "small"


def _language() -> str:
    lang = os.getenv("LANGUAGE", "auto").strip().lower()
    return lang if lang in ("en", "ur", "auto") else "auto"


def _stt_engine() -> str:
    engine = os.getenv("STT_ENGINE", "google").strip().lower()
    if engine == "whisper":
        from whisper_engine import available
        if not available():
            print("  · STT_ENGINE=whisper but faster-whisper isn't installed "
                  "(pip install -r requirements-offline.txt). Using Google for now.")
            return "google"
    return engine if engine in ("google", "whisper") else "google"


def load_config() -> Config:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    use_vertex = _bool("USE_VERTEX", False)
    if not api_key and not use_vertex:
        raise SystemExit(
            "Missing GEMINI_API_KEY. Copy .env.example to .env and add your key "
            "(get one at https://aistudio.google.com/apikey)."
        )
    data_dir = BASE_DIR / "data"
    data_dir.mkdir(exist_ok=True)
    return Config(
        api_key=api_key,
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        language=_language(),
        tts_tld=os.getenv("TTS_TLD", "com"),
        default_mode=os.getenv("DEFAULT_MODE", "text").lower(),
        speak_in_text_mode=_bool("SPEAK_IN_TEXT_MODE", False),
        auto_learn_every=int(os.getenv("AUTO_LEARN_EVERY", "6")),
        silence_seconds=float(os.getenv("SILENCE_SECONDS", "0.7")),
        data_dir=data_dir,
        use_vertex=use_vertex,
        gcp_project=os.getenv("GOOGLE_CLOUD_PROJECT", ""),
        gcp_location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
        fallback_models=[m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()],
        max_concurrent_llm_calls=int(os.getenv("MAX_CONCURRENT_LLM_CALLS", "2")),
        wake_word=os.getenv("WAKE_WORD", "hey assistant").strip(),
        follow_up_seconds=float(os.getenv("FOLLOW_UP_SECONDS", "8")),
        barge_in=_bool("BARGE_IN", True),
        live_search=_bool("LIVE_SEARCH", True),
        stt_engine=_stt_engine(),
        whisper_model=os.getenv("WHISPER_MODEL", "small").strip(),
    )
