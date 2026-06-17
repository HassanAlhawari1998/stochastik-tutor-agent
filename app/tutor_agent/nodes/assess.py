from __future__ import annotations

from typing import Any

from ..prompting import ASSESS_PROMPT
from ..models import AssessmentResult
from ..state import TutorGraphState
from ..stores import MemoryStore
from ..utils import json_block


def make_assess_node(model, memory_store: MemoryStore | None = None):
    def assess_node(state: TutorGraphState) -> dict[str, Any]:
        learner_id = state.get("learner_id") or "local_user"
        memory     = memory_store.get_plan_memory(learner_id, state.get("active_task_id")) if memory_store else state.get("memory") or {}
        recent_turns = memory.get("recent_turns") or []
        payload = {
            "student_input":         state.get("user_input"),
            "observation":           state.get("observation"),
            "task":                  state.get("task"),
            "active_topic_label":    state.get("active_topic_label"),
            "active_focus":          state.get("active_focus"),
            "retrieved_context":     state.get("retrieved_context", []),
            "internal_task_context": state.get("internal_task_context"),
            "memory": {
                "last_tutor_move": recent_turns[-1] if recent_turns else None,
                "recent_turns":    recent_turns[-6:],
                "task_memory":     memory.get("task_memory", {}),
            },
            "last_error":            state.get("last_error"),
            "repeated_error_count":  state.get("repeated_error_count", 0),
            "known_misconceptions":  state.get("misconceptions", []),
        }
        assessment = model.with_structured_output(AssessmentResult).invoke([
            ("system", ASSESS_PROMPT),
            ("human", json_block(payload)),
        ]).model_dump()
        return {"assessment": assessment}

    return assess_node
