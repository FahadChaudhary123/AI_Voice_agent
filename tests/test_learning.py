import json

import pytest

from learning import LearningMemory


@pytest.fixture
def mem(tmp_path):
    return LearningMemory(tmp_path)


def test_facts_dedupe_and_persist(tmp_path, mem):
    assert mem.add_fact("my name is Ali")
    assert not mem.add_fact("My name is Ali.")  # near-duplicate
    assert mem.add_fact("The user prefers short answers", source="auto")
    assert LearningMemory(tmp_path).facts() == ["my name is Ali", "The user prefers short answers"]


def test_forget(mem):
    mem.add_fact("I live in Lahore")
    mem.add_fact("I like cricket")
    assert mem.forget("Lahore") == ["I live in Lahore"]
    assert mem.facts() == ["I like cricket"]


def test_correction_replaces_example_for_same_question(mem):
    mem.add_example("What is 15% of 2400?", "300", "liked")
    mem.add_example("What is 15% of 2400?", "360", "correction")
    assert [(e["assistant"], e["source"]) for e in mem.data["examples"]] == [("360", "correction")]


def test_relevant_examples_ranked(mem):
    mem.add_example("What is the capital of Pakistan?", "Islamabad.", "correction")
    mem.add_example("How do I bake bread?", "Use flour...", "liked")
    top = mem.relevant_examples("whats the capital city of pakistan")
    assert top and top[0]["assistant"] == "Islamabad."
    assert all(e["assistant"] != "Use flour..." for e in top)


def test_build_context_labels_user_facts(mem):
    mem.add_fact("my name is Ali")
    mem.add_fact("The user prefers metric units", source="auto")
    ctx = mem.build_context("hello")
    assert '- The user told you: "my name is Ali"' in ctx
    assert "- The user prefers metric units" in ctx


def test_export_vertex_format(tmp_path, mem):
    mem.add_example("Q1", "A1", "liked")
    mem.add_example("Q1", "A1", "liked")
    mem.log_turn("Q2", "A2", "text")
    out = tmp_path / "ds.jsonl"
    assert mem.export_jsonl(out, "SYS") == 1
    assert mem.export_jsonl(out, "SYS", include_log=True) == 2
    row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert row["systemInstruction"]["parts"][0]["text"] == "SYS"
    assert [c["role"] for c in row["contents"]] == ["user", "model"]


def test_corrupt_memory_file_is_backed_up(tmp_path):
    (tmp_path / "memory.json").write_text("{not json", encoding="utf-8")
    mem = LearningMemory(tmp_path)
    assert mem.facts() == []
    assert (tmp_path / "memory.corrupt.json").exists()
