from __future__ import annotations

from typing import Any

from ..prompting import OBSERVE_PROMPT
from ..models import Observation
from ..state import TutorGraphState
from ..stores import MemoryStore
from ..utils import json_block


def make_observe_node(model, memory_store: MemoryStore | None = None):
    def observe_node(state: TutorGraphState) -> dict[str, Any]:
        learner_id = state.get("learner_id") or "local_user"
        memory = memory_store.get_act_memory(learner_id, state.get("active_task_id")) if memory_store else state.get("memory") or {}
        last_tutor_move = memory.get("last_tutor_move") or {}

        # Letzten Tutor-Fokus verwenden, wenn er vom aktiven Aufgabenfokus abweicht.
        last_tutor_focus = last_tutor_move.get("focus") or state.get("active_focus")
        last_answer = (last_tutor_move.get("answer_summary") or "")[:300]

        payload = {
            "student_input":      state.get("user_input", ""),
            "active_task_id":     state.get("active_task_id"),
            "active_topic_label": state.get("active_topic_label"),
            "active_focus":       state.get("active_focus"),
            "last_tutor_focus":   last_tutor_focus,
            "last_tutor_answer":  last_answer,
            "last_tutor_move":    last_tutor_move,
            "recent_turns":       memory.get("recent_turns", [])[-3:],
        }
        observation = model.with_structured_output(Observation).invoke([
            ("system", OBSERVE_PROMPT),
            ("human", json_block(payload)),
        ]).model_dump()
        return {"observation": observation}

    return observe_node
