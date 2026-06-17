from __future__ import annotations

from typing import Any, Literal, TypedDict


class TutorGraphState(TypedDict, total=False):
    user_input: str
    observation: dict[str, Any]
    route: Literal["normal", "new_task", "off_topic"]

    active_task_id: str | None
    active_topic_id: str | None
    active_topic_label: str | None
    active_focus: str | None
    task: dict[str, Any] | None
    retrieved_context: list[dict[str, Any]]
    internal_task_context: dict[str, Any] | None

    assessment: dict[str, Any]
    plan: dict[str, Any]
    answer: str

    help_level: int
    last_error: str | None
    repeated_error_count: int
    misconceptions: list[str]
    last_answer: str | None
    safety_result: dict[str, Any] | None

    learner_id: str
    learner_profile: dict[str, Any]
    memory: dict[str, Any]

    debug: dict[str, Any]
