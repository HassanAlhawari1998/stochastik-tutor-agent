from __future__ import annotations

from typing import Any

from ..models import (
    AssessmentStatus,
    ObservationKind,
    PlanMode,
    as_assessment_status,
    as_observation_kind,
    as_plan_mode,
)

_STALLED_GRANULARITY_THRESHOLD = 3

_GRANULARITY_LADDER = [
    "whole_concept", "one_term", "one_symbol",
    "one_formula_part", "one_step", "one_error", "one_question",
]


def _append_avoid(existing: str | None, addition: str) -> str:
    if not existing:
        return addition
    if addition in existing:
        return existing
    return f"{existing}; {addition}"


def _step_down_granularity(current: str | None) -> str | None:
    if current is None:
        return "one_step"
    try:
        idx = _GRANULARITY_LADDER.index(current)
        return _GRANULARITY_LADDER[min(idx + 1, len(_GRANULARITY_LADDER) - 1)]
    except ValueError:
        return "one_step"


def align_plan_with_context(
    plan: dict[str, Any],
    plan_context: dict[str, Any],
) -> dict[str, Any]:
    aligned      = dict(plan)
    observation  = plan_context.get("observation") or {}
    assessment   = plan_context.get("assessment") or {}
    dialog_frame = plan_context.get("dialog_frame") or {}
    adaptive     = plan_context.get("adaptive_signals") or {}

    observation_kind  = as_observation_kind(observation.get("kind"))
    assessment_status = as_assessment_status(assessment.get("status"))
    plan_mode         = as_plan_mode(aligned.get("mode"))
    turn_relation     = observation.get("turn_relation")
    active_focus      = dialog_frame.get("active_focus") or plan_context.get("active_focus")
    focus_hint        = observation.get("focus_hint")
    stalled           = adaptive.get("stalled_turns_at_focus", 0)
    exhausted         = adaptive.get("exhausted_moves") or []

    # Plan am aktuellen Fokus ausrichten.
    if observation_kind is ObservationKind.STUCK_REQUEST and not assessment.get("detected_error"):
        if plan_mode is PlanMode.CORRECT_MISCONCEPTION:
            aligned["mode"]  = PlanMode.GUIDE_WITHOUT_SOLVING.value
            aligned["focus"] = (
                assessment.get("feedback_focus") or "Verstaendnisproblem oder fehlender Ansatz"
            )
            aligned["avoid"] = _append_avoid(
                aligned.get("avoid"),
                "keine Fehlannahme korrigieren, wenn keine Fehlannahme erkannt wurde",
            )

    if turn_relation == "same_focus_feedback" and active_focus and not assessment.get("feedback_focus"):
        aligned["focus"] = active_focus

    if (
        turn_relation == "same_topic_new_focus"
        and focus_hint
        and assessment_status is not AssessmentStatus.INCORRECT
    ):
        aligned["focus"] = focus_hint

    # Tutorzuege vermeiden, die beim aktuellen Fokus nicht geholfen haben.
    if exhausted and aligned.get("teaching_move") in exhausted:
        aligned["avoid"] = _append_avoid(
            aligned.get("avoid"),
            f"nicht: {', '.join(exhausted)} (hat beim aktuellen Fokus nicht geholfen)",
        )
        aligned.pop("teaching_move", None)

    # Force a different answer form after explicit negative feedback.
    feedback_now = observation.get("feedback_on_last_move")
    if feedback_now == "not_helpful":
        current_mode  = aligned.get("mode")
        current_shape = aligned.get("response_shape")
        current_repr  = aligned.get("representation")

        if current_mode != PlanMode.MINI_EXAMPLE.value:
            aligned["mode"] = PlanMode.MINI_EXAMPLE.value
        else:
            aligned["mode"] = PlanMode.EXPLAIN_CONCEPT.value

        if current_shape in ("diagnostic_question", "socratic_hint", None):
            aligned["response_shape"] = "worked_micro_example"
        elif current_shape == "worked_micro_example":
            aligned["response_shape"] = "direct_explanation"

        if current_repr in ("words", None):
            aligned["representation"] = "everyday_analogy"
        elif current_repr == "everyday_analogy":
            aligned["representation"] = "concrete_numbers"

        if aligned.get("guidance_level") in ("low", "medium"):
            aligned["guidance_level"] = "high"

        aligned["avoid"] = _append_avoid(
            aligned.get("avoid"),
            "nicht dieselbe Erklärung wiederholen — andere Form, anderer Zugang",
        )

    # Adjust guidance level.
    scaffolding = adaptive.get("scaffolding_direction")
    if scaffolding == "decrease" and aligned.get("guidance_level") == "high":
        aligned["guidance_level"] = "medium"
        aligned["avoid"] = _append_avoid(
            aligned.get("avoid"),
            "nicht zu stark fuehren — Student kommt voran, mehr Eigenarbeit foerdern",
        )
    elif scaffolding == "increase" and aligned.get("guidance_level") == "low":
        aligned["guidance_level"] = "medium"

    # Kleinere Erklaereinheiten verwenden, wenn der aktuelle Fokus haengt.
    if stalled >= _STALLED_GRANULARITY_THRESHOLD and plan_mode not in {PlanMode.RECOMMEND_TASK, PlanMode.OFF_TOPIC}:
        current_granularity = aligned.get("granularity")
        if current_granularity in ("whole_concept", "one_term", None):
            aligned["granularity"] = _step_down_granularity(current_granularity)
            aligned["avoid"] = _append_avoid(
                aligned.get("avoid"),
                "nicht das ganze Konzept erklaeren — nur einen kleinen Schritt oder Begriff",
            )

    return aligned
