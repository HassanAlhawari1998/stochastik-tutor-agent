from __future__ import annotations

from ..prompting import build_act_payload
from ..prompting import TUTOR_SYSTEM_PROMPT
from ..state import TutorGraphState
from ..stores import MemoryStore
from ..utils import json_block


def make_act_node(model, memory_store: MemoryStore):
    def act_node(state: TutorGraphState) -> dict[str, str]:
        payload = build_act_payload(state, memory_store)
        response = model.invoke(
            [
                ("system", TUTOR_SYSTEM_PROMPT),
                ("human", json_block(payload)),
            ]
        )
        return {"answer": response.content}

    return act_node
