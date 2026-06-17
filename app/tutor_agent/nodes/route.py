from __future__ import annotations

from typing import Any

from ..models import ObservationKind, Route, as_observation_kind
from ..state import TutorGraphState


def route_node(state: TutorGraphState) -> dict[str, Any]:
    kind = as_observation_kind(state.get("observation", {}).get("kind"))

    if kind is ObservationKind.OFF_TOPIC:
        route = Route.OFF_TOPIC
    elif kind is ObservationKind.NEW_TASK_REQUEST:
        route = Route.NEW_TASK
    else:
        route = Route.NORMAL

    return {"route": route.value}


