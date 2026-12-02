"""Wake word for continuous mode.

Speech recognition rarely spells a wake phrase exactly ("hey assistant" may come
back as "hi assistant" or "hey, assistant"), so matching is fuzzy and only looks
at the first few words.
"""
import re
from difflib import SequenceMatcher

_WORD = re.compile(r"[\w']+", re.UNICODE)
THRESHOLD = 0.75


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class WakeWord:
    def __init__(self, phrase: str):
        self.set(phrase)

    def set(self, phrase: str) -> None:
        self.phrase = " ".join(_words(phrase))

    @property
    def enabled(self) -> bool:
        return bool(self.phrase)

    def match(self, text: str) -> tuple[bool, str]:
        """(heard_wake_word, the rest of the sentence after it)."""
        if not self.enabled:
            return True, text.strip()
        words = _words(text)
        k = len(self.phrase.split())
        best_score, best_n = 0.0, 0
        for n in range(max(1, k - 1), k + 2):
            if n > len(words):
                break
            score = SequenceMatcher(None, " ".join(words[:n]), self.phrase).ratio()
            if score > best_score:
                best_score, best_n = score, n
        if best_score < THRESHOLD:
            return False, ""
        # Return the rest of the original text (keeps punctuation/casing).
        pieces = list(_WORD.finditer(text))
        rest = text[pieces[best_n - 1].end():] if best_n <= len(pieces) else ""
        return True, rest.lstrip(" ,.!?;:-").strip()
