"""Export the Streamlit chat history to JSONL (one turn per line).

The history kept in ``st.session_state`` is a list of
``(question, raw_answer, [(source, location, score), ...])`` tuples — the
raw answer (not the formatted sources block) is what gets sent back to the
LLM as context for follow-up questions, so that is what we export.

Keeping the serialization in a pure function (no Streamlit import) means the
format is unit-testable and stable: a consumer can read it back with
``json.loads`` per line, e.g. ``jq -c . chat_history.jsonl``.
"""

from __future__ import annotations

import json

# (question, answer, [(source, location, score), ...]) — same shape as
# app.py's st.session_state.history entries.
HistoryEntry = tuple[str, str, list[tuple[str, str, float]]]


def history_to_jsonl(history: list[HistoryEntry]) -> str:
    """Serialize chat history to JSONL: one object per turn.

    Each line is ``{"turn": n, "question": ..., "answer": ...,
    "sources": [{"source": ..., "location": ..., "score": ...}]}``.
    Empty history serializes to an empty string.
    """
    lines = []
    for i, (question, answer, sources) in enumerate(history, start=1):
        record = {
            "turn": i,
            "question": question,
            "answer": answer,
            "sources": [
                {"source": source, "location": location, "score": score}
                for source, location, score in sources
            ],
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")
