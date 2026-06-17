from __future__ import annotations

from typing import Any

from ..state import TutorGraphState
from ..stores import MemoryStore
from ..utils import compact_context, compact_internal_task_context
from ..learner import build_adaptive_signals, build_learner_snapshot

_ACT_LEARNER_KEYS = (
    "estimated_level", "knowledge_score", "support_need",
    "confidence", "current_help_level", "known_misconceptions",
)


def _learner(state: TutorGraphState) -> dict[str, Any]:
    return build_learner_snapshot(
        learner_profile=state.get("learner_profile", {}),
        topic_id=state.get("active_topic_id"),
        fallback_help_level=state.get("help_level", 0),
        repeated_error_count=state.get("repeated_error_count", 0),
        fallback_misconceptions=state.get("misconceptions", []),
    )


def _dialog_frame(state: TutorGraphState, observation: dict[str, Any]) -> dict[str, Any]:
    return {
        "active_topic_label":    state.get("active_topic_label"),
        "active_topic_id":       state.get("active_topic_id") or "unknown",
        "active_focus":          state.get("active_focus"),
        "turn_relation":         observation.get("turn_relation"),
        "focus_hint":            observation.get("focus_hint"),
        "requested_help_type":   observation.get("requested_help_type"),
        "task_request_type":     observation.get("task_request_type"),
        "feedback_on_last_move": observation.get("feedback_on_last_move"),
    }


def build_plan_context(state: TutorGraphState, memory_store: MemoryStore) -> dict[str, Any]:
    task = state.get("task") or {}
    learner_id = state.get("learner_id") or "local_user"
    active_task_id = state.get("active_task_id")
    observation = state.get("observation", {})

    learner          = _learner(state)
    memory           = memory_store.get_plan_memory(learner_id, active_task_id)
    # Feedback des aktuellen Turns weitergeben, bevor die Memory aktualisiert wird.
    adaptive_signals = build_adaptive_signals(learner, memory, observation=observation)

    return {
        "current_input":         state.get("user_input", ""),
        "route":                 state.get("route"),
        "observation":           observation,
        "dialog_frame":          _dialog_frame(state, observation),
        "assessment":            state.get("assessment", {}),
        "active_task_id":        active_task_id,
        "active_topic_id":       state.get("active_topic_id") or "unknown",
        "active_topic_label":    state.get("active_topic_label"),
        "active_focus":          state.get("active_focus"),
        "task_text":             task.get("task_text") or task.get("text"),
        "task_available":        bool(task),
        "generated_task_status": (state.get("debug") or {}).get("generated_task"),
        "retrieved_context":     compact_context(state.get("retrieved_context", []), max_items=3, max_chars_per_item=500),
        "internal_task_context": compact_internal_task_context(state.get("internal_task_context")),
        "learner":               learner,
        "memory":                memory,
        "adaptive_signals":      adaptive_signals,
    }


def build_act_payload(state: TutorGraphState, memory_store: MemoryStore) -> dict[str, Any]:
    task = state.get("task") or {}
    learner = _learner(state)
    learner_id = state.get("learner_id") or "local_user"
    active_task_id = state.get("active_task_id")
    observation = state.get("observation", {})

    return {
        "student_input":         state.get("user_input"),
        "observation":           observation,
        "generated_task_status": (state.get("debug") or {}).get("generated_task"),
        "dialog_frame":          _dialog_frame(state, observation),
        "route":                 state.get("route"),
        "active_task_id":        active_task_id,
        "active_topic_label":    state.get("active_topic_label"),
        "active_focus":          state.get("active_focus"),
        "task_title":            task.get("title"),
        "task_topic_id":         task.get("topic_id") or task.get("topic"),
        "task_text":             task.get("task_text") or task.get("text"),
        "retrieved_context":     compact_context(state.get("retrieved_context", []), max_items=2, max_chars_per_item=400),
        "assessment":            state.get("assessment"),
        "plan":                  state.get("plan"),
        "learner":               {k: learner.get(k, [] if k == "known_misconceptions" else None) for k in _ACT_LEARNER_KEYS},
        "memory":                memory_store.get_act_memory(learner_id, active_task_id),
    }
