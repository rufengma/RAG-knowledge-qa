"""Tests for src/chat_export.py — chat-history JSONL export."""

from __future__ import annotations

import json

from src.chat_export import history_to_jsonl


def test_empty_history_is_empty_string():
    assert history_to_jsonl([]) == ""


def test_single_turn_round_trips():
    history = [
        ("What is RAG?", "RAG combines retrieval with generation.",
         [("docs/rag.md", "chunk 0", 0.912), ("docs/faq.md", "chunk 2", 0.731)]),
    ]
    lines = history_to_jsonl(history).strip().split("\n")
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["turn"] == 1
    assert record["question"] == "What is RAG?"
    assert record["answer"] == "RAG combines retrieval with generation."
    assert record["sources"] == [
        {"source": "docs/rag.md", "location": "chunk 0", "score": 0.912},
        {"source": "docs/faq.md", "location": "chunk 2", "score": 0.731},
    ]


def test_turns_are_numbered_in_order():
    history = [
        ("First?", "First answer.", []),
        ("Second?", "Second answer.", [("docs/a.md", "chunk 1", 0.5)]),
    ]
    records = [json.loads(line) for line in history_to_jsonl(history).strip().split("\n")]
    assert [r["turn"] for r in records] == [1, 2]
    assert records[0]["sources"] == []
    assert records[1]["question"] == "Second?"


def test_unicode_is_not_escaped():
    history = [("什么是 RAG？", "检索增强生成。", [])]
    text = history_to_jsonl(history)
    assert "什么是 RAG？" in text
    assert "检索增强生成。" in text
    assert json.loads(text)["question"] == "什么是 RAG？"


def test_each_line_is_valid_json():
    history = [
        ("Q1", "A\nwith\nnewlines and \"quotes\".", [("s.md", "loc", 1.0)]),
        ("Q2", "A2", []),
    ]
    text = history_to_jsonl(history)
    assert text.endswith("\n")
    assert len(text.strip().split("\n")) == 2
    for line in text.strip().split("\n"):
        json.loads(line)  # must not raise
