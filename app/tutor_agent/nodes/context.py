from __future__ import annotations

from typing import Any

from ..models import Route, as_route
from ..state import TutorGraphState
from ..stores import MemoryStore, RetrievalStore, TaskStore
from ..context.context_utils import result
from ..context.context_resolver import active_task_context, new_task_context


def make_context_node(
    task_store: TaskStore,
    retrieval_store: RetrievalStore,
    model=None,
    memory_store: MemoryStore | None = None,
):
    def context_node(state: TutorGraphState) -> dict[str, Any]:
        observation = state.get("observation") or {}
        route = as_route(state.get("route"))

        if route is Route.OFF_TOPIC:
            return result()
        if route is Route.NEW_TASK:
            return new_task_context(
                state, observation, task_store, retrieval_store, model, memory_store
            )
        return active_task_context(state, observation, task_store, retrieval_store)

    return context_node
