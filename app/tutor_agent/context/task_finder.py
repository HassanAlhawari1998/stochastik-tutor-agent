from __future__ import annotations

from typing import Any

from ..stores import RetrievalStore, TaskStore
from .context_utils import (
    join_query, looks_like_topic_id, task_nav_terms,
    task_query, task_ref_score, task_result, task_topic,
)

_SAME_TOPIC_TYPES    = {"same_topic_new_task", "different_task_same_topic", "continue_current_task"}
_EXCLUDE_ON_NEW_TASK = {"same_topic_new_task", "different_task_same_topic", "task_by_topic", "new_task_any"}


def find_task(
    task_store: TaskStore,
    *,
    topic_id: str | None,
    query: str,
    excluded_topics: list[str],
    excluded_task_ids: list[str],
    allow_random: bool,
) -> dict[str, Any] | None:
    return task_store.find_task(
        topic_id=topic_id,
        query=query,
        excluded_topics=excluded_topics,
        excluded_task_ids=excluded_task_ids,
        allow_random=allow_random,
    )


def activate_task(
    *,
    task: dict[str, Any],
    query: str,
    active_topic_label: str | None,
    active_focus: str | None,
    task_store: TaskStore,
    retrieval_store: RetrievalStore,
    debug: dict[str, Any],
) -> dict[str, Any]:
    task_id    = task.get("task_id") or task.get("id")
    topic      = task_topic(task)
    return task_result(
        task=task,
        task_id=task_id,
        task_topic_id=topic,
        retrieved=retrieval_store.search(query=task_query(task) or query, topic_id=topic, k=3),
        internal=task_store.get_internal_task_context(str(task_id)),
        active_topic_label=active_topic_label,
        active_focus=active_focus,
        debug=debug,
    )


def previous_task_context(
    *,
    state: dict[str, Any],
    observation: dict[str, Any],
    query: str,
    active_topic_label: str | None,
    task_store: TaskStore,
    retrieval_store: RetrievalStore,
    memory_store,
    debug: dict[str, Any],
) -> dict[str, Any]:
    from .context_utils import result

    learner_id      = state.get("learner_id") or "local_user"
    current_task_id = str(state.get("active_task_id") or "")
    refs            = memory_store.recent_task_refs(learner_id, limit=30) if memory_store else []
    query_terms     = task_nav_terms(
        observation.get("topic_hint"), observation.get("focus_hint"),
        observation.get("normalized_query"), state.get("user_input"),
    )

    candidates: list[tuple[int, int, dict, dict]] = []
    for idx, ref in enumerate(refs):
        task_id = str(ref.get("task_id") or "")
        if not task_id or task_id == current_task_id:
            continue
        task = task_store.get_task(task_id)
        if task:
            candidates.append((task_ref_score(task, ref, query_terms), idx, task, ref))

    selected = None
    if candidates:
        if query_terms:
            scored   = sorted(candidates, key=lambda x: (-x[0], x[1]))
            selected = scored[0] if scored[0][0] > 0 else None
        else:
            selected = sorted(candidates, key=lambda x: x[1])[0]

    debug_out = {
        **debug,
        "task_search": {
            **debug.get("task_search", {}),
            "recent_task_refs": [
                {"task_id": r.get("task_id"), "topic_id": r.get("topic_id"),
                 "focus": r.get("focus"), "active_topic_label": r.get("active_topic_label")}
                for r in refs[:8]
            ],
            "matched_recent_task_id": (selected[2].get("task_id") if selected else None),
        },
    }

    if selected is None:
        return result(
            active_task_id=None, active_topic_id=None,
            active_topic_label=active_topic_label, active_focus=None,
            debug=debug_out,
        )

    _, _, task, ref = selected
    return activate_task(
        task=task, query=query,
        active_topic_label=observation.get("topic_hint") or ref.get("active_topic_label") or active_topic_label,
        active_focus=ref.get("active_focus") or ref.get("focus"),
        task_store=task_store, retrieval_store=retrieval_store,
        debug=debug_out,
    )
