from __future__ import annotations

from typing import Any

from ..state import TutorGraphState
from ..stores import MemoryStore


def make_memory_update_node(memory_store: MemoryStore):
    def memory_update_node(state: TutorGraphState) -> dict[str, Any]:
        memory = memory_store.record_turn(state)
        return {
            "memory": memory,
            "learner_profile": memory.get("learner_profile", {}),
        }

    return memory_update_node
