from __future__ import annotations

from typing import Any


def as_clean_string(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def compact_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    return str(text or "").strip()[:max_chars]


def learner_level(topic_stats: dict[str, Any]) -> str:
    attempts = int(topic_stats.get("attempts", 0) or 0)
    correct = int(topic_stats.get("correct_attempts", 0) or 0)

    if attempts < 2:
        return "unknown"

    ratio = correct / max(attempts, 1)

    if ratio < 0.4:
        return "weak"

    if ratio < 0.75:
        return "medium"

    return "strong"


def compact_context(
    items: list[dict],
    max_items: int = 3,
    max_chars_per_item: int = 500,
) -> list[dict]:
    compacted = []

    for item in items[:max_items]:
        text = str(item.get("text") or item.get("content") or "")
        metadata = item.get("metadata") or {}

        compacted.append(
            {
                "id": item.get("id") or metadata.get("id"),
                "title": item.get("title") or metadata.get("title"),
                "topic_id": item.get("topic_id") or metadata.get("topic_id"),
                "source": item.get("source") or metadata.get("source"),
                "text": compact_text(text, max_chars_per_item),
            }
        )

    return compacted


def compact_internal_task_context(internal: dict | None) -> dict:
    if not internal:
        return {}

    return {
        "expected_focus": internal.get("expected_focus"),
        "typical_errors": (internal.get("typical_errors") or [])[:3],
        "next_step_hint": internal.get("next_step_hint"),
        "solution_sketch_summary": internal.get("solution_sketch_summary"),
    }
