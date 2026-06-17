from __future__ import annotations

import re
from typing import Any

from ..state import TutorGraphState
from ..stores import MemoryStore, RetrievalStore, TaskStore
from .context_utils import (
    join_query, looks_like_topic_id, result,
    task_nav_terms, task_ref_score, task_topic,
)
from .task_finder import (
    _EXCLUDE_ON_NEW_TASK, _SAME_TOPIC_TYPES,
    activate_task, find_task, previous_task_context,
)
from .task_generator import generated_task_context


def new_task_context(
    state: TutorGraphState,
    observation: dict[str, Any],
    task_store: TaskStore,
    retrieval_store: RetrievalStore,
    model=None,
    memory_store: MemoryStore | None = None,
) -> dict[str, Any]:
    raw_topic_hint    = observation.get("topic_hint")
    task_request_type = observation.get("task_request_type") or "none"
    normalized_query  = observation.get("normalized_query")

    # Bei gleichem Thema wird topic_hint als Label behandelt, nicht als neues Thema.
    if task_request_type in _SAME_TOPIC_TYPES and raw_topic_hint:
        topic_hint = None
    else:
        topic_hint = raw_topic_hint

    active_topic_label = topic_hint or state.get("active_topic_label")
    same_topic         = task_request_type in _SAME_TOPIC_TYPES
    topic_hint_is_id   = looks_like_topic_id(topic_hint)

    topic_id = (
        str(topic_hint)                        if topic_hint_is_id
        else str(state.get("active_topic_id")) if same_topic and state.get("active_topic_id")
        else None                              if (topic_hint or active_topic_label)
        else state.get("active_topic_id")
    )

    new_topic_request = bool(
        topic_hint and (observation.get("turn_relation") == "new_topic" or task_request_type == "task_by_topic")
    )
    new_focus_request = bool(
        observation.get("focus_hint")
        and observation.get("turn_relation") in {"same_topic_new_focus", "new_topic"}
    )
    topic_label_anchor = None if topic_hint_is_id and observation.get("normalized_query") else active_topic_label
    # Fokus zuruecksetzen bei explizitem Themen- oder Aufgabenwechsel.
    focus_anchor       = None if (new_topic_request or new_focus_request or task_request_type == "task_by_topic") else state.get("active_focus")

    meaningful_anchor = join_query(
        observation.get("topic_hint"), active_topic_label,
        focus_anchor, observation.get("focus_hint"), normalized_query,
    )
    query = join_query(
        "" if topic_hint_is_id and observation.get("normalized_query") else topic_hint,
        topic_label_anchor, focus_anchor, observation.get("focus_hint"), normalized_query,
        "" if normalized_query else state.get("user_input", ""),
    )

    excluded          = observation.get("excluded_topics") or []
    excluded_task_ids = _build_excluded_task_ids(state, state.get("active_task_id"), task_request_type, memory_store)

    debug = {
        **state.get("debug", {}),
        "task_search": {
            "task_request_type":           task_request_type,
            "task_search_query":           query,
            "task_search_topic":           topic_id,
            "task_search_excluded_topics": excluded,
            "task_search_excluded_tasks":  excluded_task_ids,
            "task_search_allow_random":    not bool(meaningful_anchor),
        },
    }

    if task_request_type == "return_previous_task":
        return previous_task_context(
            state=state, observation=observation, query=query,
            active_topic_label=active_topic_label,
            task_store=task_store, retrieval_store=retrieval_store,
            memory_store=memory_store, debug=debug,
        )

    task = find_task(
        task_store, topic_id=topic_id, query=query,
        excluded_topics=excluded, excluded_task_ids=excluded_task_ids,
        allow_random=not bool(meaningful_anchor),
    )

    # Detect explicit task IDs in focus_hint or normalized_query.
    _id_pattern = re.compile(r"[A-Za-z]\d+[a-z]?")
    _focus_hint_str = str(observation.get("focus_hint") or "").strip()
    _norm_query_str = str(observation.get("normalized_query") or "").strip()
    _is_explicit_task_id = bool(
        _id_pattern.fullmatch(_focus_hint_str)
        or any(_id_pattern.fullmatch(t) for t in _norm_query_str.split())
    )

    focus_terms = {
        t for t in task_nav_terms(state.get("active_focus"), observation.get("focus_hint"))
        if t not in {"menge", "mengen"}
    }
    if task and task_request_type in {"same_topic_new_task", "different_task_same_topic"}             and focus_terms and not _is_explicit_task_id:
        if task_ref_score(task, {}, focus_terms) == 0:
            debug["task_search"]["rejected_stored_task_id"] = task.get("task_id") or task.get("id")
            debug["task_search"]["reject_reason"]           = "no_focus_overlap"
            task = None

    if task is None:
        return generated_task_context(
            state=state, query=query, topic_id=topic_id,
            active_topic_label=active_topic_label,
            active_focus=observation.get("focus_hint") or focus_anchor,
            task_store=task_store, retrieval_store=retrieval_store,
            model=model, debug=debug,
        )

    return activate_task(
        task=task, query=query,
        active_topic_label=active_topic_label,
        active_focus=observation.get("focus_hint") or focus_anchor,
        task_store=task_store, retrieval_store=retrieval_store,
        debug=debug,
    )

def active_task_context(
    state: TutorGraphState,
    observation: dict[str, Any],
    task_store: TaskStore,
    retrieval_store: RetrievalStore,
) -> dict[str, Any]:
    task_id    = state.get("active_task_id")
    task       = task_store.get_task(task_id)
    topic      = task_topic(task) if task else None
    relation   = observation.get("turn_relation")
    topic_hint = observation.get("topic_hint")
    focus_hint = observation.get("focus_hint")
    normalized = observation.get("normalized_query")

    active_topic_label = topic_hint if relation == "new_topic" else (state.get("active_topic_label") or topic_hint)
    active_focus       = state.get("active_focus")
    anchor_query       = join_query(active_topic_label, active_focus)

    q = join_query
    query = (
        q(topic_hint, focus_hint, normalized)              if relation == "new_topic" and topic_hint
        else q(active_topic_label, focus_hint, normalized) if relation == "same_topic_new_focus" and focus_hint
        else q(active_topic_label, active_focus, normalized) if relation in {"same_focus_feedback", "same_focus_solution"}
        else q(active_topic_label, focus_hint, normalized) if focus_hint
        else normalized or topic_hint                      if topic_hint
        else q(anchor_query, normalized)                   if normalized and anchor_query
        else anchor_query or state.get("user_input", "")
    )

    hinted_topic_id = topic_hint if looks_like_topic_id(topic_hint) else None
    retrieval_topic = (
        None if relation == "new_topic" and topic_hint and not hinted_topic_id
        else state.get("active_topic_id") or topic or hinted_topic_id
    )
    next_topic_id = (
        topic or hinted_topic_id
        or (None if relation == "new_topic" and topic_hint else state.get("active_topic_id"))
    )

    return result(
        task=task,
        retrieved_context=retrieval_store.search(query=query, topic_id=retrieval_topic, k=3),
        internal_task_context=task_store.get_internal_task_context(task_id),
        active_task_id=task_id,
        active_topic_id=next_topic_id,
        active_topic_label=active_topic_label,
        debug={
            **state.get("debug", {}),
            "context_query": {
                "query": query, "topic_filter": retrieval_topic,
                "turn_relation": relation, "focus_hint": focus_hint,
            },
        },
    )


def _build_excluded_task_ids(
    state: dict[str, Any],
    current_task_id: Any,
    task_request_type: str,
    memory_store,
) -> list[str]:
    excluded: list[str] = []
    if current_task_id and task_request_type in _EXCLUDE_ON_NEW_TASK:
        excluded.append(str(current_task_id))
    if task_request_type in _EXCLUDE_ON_NEW_TASK and memory_store is not None:
        learner_id  = state.get("learner_id") or "local_user"
        recent_refs = memory_store.recent_task_refs(learner_id, limit=15)
        for ref in recent_refs:
            tid = str(ref.get("task_id") or "")
            if tid and tid not in excluded:
                excluded.append(tid)
    return excluded
