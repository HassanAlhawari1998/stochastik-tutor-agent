from __future__ import annotations

from typing import Any

from ..models import AssessmentStatus, as_assessment_status
from ..state import TutorGraphState

_CORRECT   = {AssessmentStatus.CORRECT, AssessmentStatus.MOSTLY_CORRECT}
_NEEDS_WORK = {AssessmentStatus.INCORRECT, AssessmentStatus.PARTIALLY_CORRECT}

_FADING_CORRECT_THRESHOLD = 2


def reflect_node(state: TutorGraphState) -> dict[str, Any]:
    assessment  = state.get("assessment", {})
    status      = as_assessment_status(assessment.get("status"))
    error       = assessment.get("detected_error")
    repeated    = int(state.get("repeated_error_count", 0))
    help_level  = int(state.get("help_level", 0))
    misconceptions = list(state.get("misconceptions", []))

    # Needs work.
    if status in _NEEDS_WORK:
        previous_error = state.get("last_error")
        if error and (
            error == previous_error
            or assessment.get("repeated_error")
            or (repeated > 0 and not previous_error)
        ):
            repeated += 1
        else:
            repeated = 1 if error else repeated + 1

        if error and error not in misconceptions:
            misconceptions.append(error)

        if repeated >= 2:
            help_level = min(help_level + 1, 3)

    # Correct contribution.
    elif status in _CORRECT:
        repeated = 0
        error    = None

        recent_turns = _recent_turns_from_state(state)
        consecutive_correct = _count_consecutive_correct(recent_turns)

        if consecutive_correct >= _FADING_CORRECT_THRESHOLD and help_level > 0:
            help_level = max(help_level - 1, 0)

        current_focus = state.get("active_focus")
        if current_focus and error is None:
            misconceptions = _prune_resolved_misconceptions(
                misconceptions, current_focus, assessment
            )

    else:
        pass

    return {
        "repeated_error_count": repeated,
        "last_error":           error,
        "misconceptions":       misconceptions,
        "help_level":           help_level,
    }


def _recent_turns_from_state(state: TutorGraphState) -> list[dict]:
    """Read recent turns from memory if available."""
    memory = state.get("memory") or {}
    if isinstance(memory, dict):
        return memory.get("recent_turns") or []
    return []


def _count_consecutive_correct(recent_turns: list[dict]) -> int:
    """Count uninterrupted correct or mostly correct recent turns."""
    count = 0
    for turn in reversed(recent_turns):
        if turn.get("status") in {"correct", "mostly_correct"}:
            count += 1
        elif turn.get("status") in {"incorrect", "partially_correct"}:
            break
    return count


def _prune_resolved_misconceptions(
    misconceptions: list[str],
    current_focus: str,
    assessment: dict,
) -> list[str]:
    """Remove misconceptions for a focus after a confirmed correct turn."""
    if not misconceptions:
        return misconceptions
    if assessment.get("detected_error"):
        return misconceptions

    solution_alignment = assessment.get("solution_alignment") or ""
    if not solution_alignment:
        return misconceptions

    focus_lower = current_focus.lower()
    pruned = [
        m for m in misconceptions
        if focus_lower not in m.lower()
    ]
    return pruned
