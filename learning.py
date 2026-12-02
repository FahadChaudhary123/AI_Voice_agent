"""Learning memory: how the agent picks up new patterns over time.

Three sources of learning, all persisted in data/memory.json:
  * facts     - things the user told it to remember, plus facts/preferences
                Gemini auto-extracts from conversations every N turns.
  * examples  - (user, ideal answer) pairs from /correct and /good. The most
                relevant ones are injected as few-shot examples into every
                prompt, so the agent imitates them on similar questions.
  * log       - every exchange goes to data/conversations.jsonl.

export_jsonl() turns the curated examples into a Vertex AI supervised
fine-tuning dataset, so the same learning can be baked into model weights
(see tune_vertex.py).
"""
import json
import re
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path

_WORD = re.compile(r"[a-z0-9']+")
_STOP = {"the", "a", "an", "is", "are", "to", "of", "and", "or", "in", "on", "for", "it",
         "i", "you", "me", "my", "what", "how", "do", "does", "can", "please", "that", "this"}


def _tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def _similarity(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    jaccard = len(ta & tb) / len(ta | tb) if ta and tb else 0.0
    return 0.7 * jaccard + 0.3 * SequenceMatcher(None, a.lower(), b.lower()).ratio()


class LearningMemory:
    MAX_FACTS_IN_PROMPT = 40

    def __init__(self, data_dir: Path):
        self.path = data_dir / "memory.json"
        self.log_path = data_dir / "conversations.jsonl"
        self._lock = threading.Lock()
        self.data = {"facts": [], "examples": []}
        if self.path.exists():
            try:
                self.data.update(json.loads(self.path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                backup = self.path.with_suffix(".corrupt.json")
                self.path.replace(backup)
                print(f"  [memory file was corrupt; moved to {backup.name}]")

    # ---------- persistence ----------
    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def log_turn(self, user: str, assistant: str, mode: str) -> None:
        with self._lock, self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "mode": mode, "user": user,
                                "assistant": assistant}, ensure_ascii=False) + "\n")

    # ---------- facts ----------
    def add_fact(self, fact: str, source: str = "user") -> bool:
        fact = fact.strip().rstrip(".")
        if not fact:
            return False
        with self._lock:
            for existing in self.data["facts"]:
                if _similarity(existing["text"], fact) > 0.8:
                    return False  # already known
            self.data["facts"].append({"text": fact, "source": source, "ts": time.time()})
            self._save()
        return True

    def forget(self, query: str) -> list[str]:
        """Remove facts matching the query (substring or close match)."""
        with self._lock:
            keep, removed = [], []
            for f in self.data["facts"]:
                if query.lower() in f["text"].lower() or _similarity(f["text"], query) > 0.6:
                    removed.append(f["text"])
                else:
                    keep.append(f)
            self.data["facts"] = keep
            self._save()
        return removed

    def facts(self) -> list[str]:
        return [f["text"] for f in self.data["facts"]]

    # ---------- examples ----------
    def add_example(self, user: str, assistant: str, source: str) -> None:
        with self._lock:
            # A correction replaces any earlier example for the same question.
            self.data["examples"] = [e for e in self.data["examples"]
                                     if _similarity(e["user"], user) < 0.9]
            self.data["examples"].append({"user": user, "assistant": assistant,
                                          "source": source, "ts": time.time()})
            self._save()

    def relevant_examples(self, query: str, k: int = 4, min_score: float = 0.2) -> list[dict]:
        scored = [(_similarity(e["user"], query), e) for e in self.data["examples"]]
        scored = [s for s in scored if s[0] >= min_score]
        scored.sort(key=lambda s: s[0], reverse=True)
        return [e for _, e in scored[:k]]

    # ---------- prompt building ----------
    def build_context(self, query: str) -> str:
        parts = []
        facts = self.data["facts"][-self.MAX_FACTS_IN_PROMPT:]
        if facts:
            lines = [f'- The user told you: "{f["text"]}"' if f["source"] == "user"
                     else f"- {f['text']}" for f in facts]
            parts.append("Things you have learned about the user and their preferences "
                         "(apply them):\n" + "\n".join(lines))
        examples = self.relevant_examples(query)
        if examples:
            shots = "\n\n".join(f"User: {e['user']}\nIdeal answer: {e['assistant']}" for e in examples)
            parts.append("Learned examples. The user approved or corrected these answers. "
                         "When a question is similar, follow the same content, style and "
                         "length:\n\n" + shots)
        return "\n\n".join(parts)

    # ---------- fine-tuning export ----------
    def export_jsonl(self, out_path: Path, system_prompt: str, include_log: bool = False) -> int:
        """Write a Vertex AI Gemini supervised-tuning dataset. Returns row count."""
        rows = [(e["user"], e["assistant"]) for e in self.data["examples"]]
        if include_log and self.log_path.exists():
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                    rows.append((r["user"], r["assistant"]))
                except (json.JSONDecodeError, KeyError):
                    continue
        seen, count = set(), 0
        with out_path.open("w", encoding="utf-8") as f:
            for user, assistant in rows:
                if not user or not assistant or user in seen:
                    continue
                seen.add(user)
                f.write(json.dumps({
                    "systemInstruction": {"role": "system", "parts": [{"text": system_prompt}]},
                    "contents": [
                        {"role": "user", "parts": [{"text": user}]},
                        {"role": "model", "parts": [{"text": assistant}]},
                    ],
                }, ensure_ascii=False) + "\n")
                count += 1
        return count
