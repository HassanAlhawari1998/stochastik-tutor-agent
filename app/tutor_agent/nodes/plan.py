from __future__ import annotations

from typing import Any

from ..prompting import build_plan_context
from ..planning.plan_rules import align_plan_with_context
from ..prompting import PLAN_PROMPT
from ..models import TutorPlan
from ..state import TutorGraphState
from ..stores import MemoryStore
from ..utils import json_block


def make_plan_node(model, memory_store: MemoryStore):
    def plan_node(state: TutorGraphState) -> dict[str, Any]:
        plan_context = build_plan_context(state, memory_store)
        plan = model.with_structured_output(TutorPlan).invoke([
            ("system", PLAN_PROMPT),
            ("human", json_block(plan_context)),
        ]).model_dump()
        aligned_plan = align_plan_with_context(plan, plan_context)
        updates: dict[str, Any] = {"plan": aligned_plan}
        observation = state.get("observation") or {}

        if observation.get("topic_hint") and (
            observation.get("turn_relation") == "new_topic"
            or not state.get("active_topic_label")
        ):
            updates["active_topic_label"] = observation["topic_hint"]
        if aligned_plan.get("focus"):
            updates["active_focus"] = aligned_plan["focus"]

        return updates

    return plan_node
