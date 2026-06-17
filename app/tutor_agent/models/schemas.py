from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal[
        "solution_attempt",
        "concept_question",
        "task_question",
        "example_request",
        "full_solution_request",
        "stuck_request",
        "new_task_request",
        "off_topic",
        "other",
    ]
    summary: str = ""
    topic_hint: str | None = None
    focus_hint: str | None = None
    normalized_query: str | None = None
    excluded_topics: list[str] = Field(default_factory=list)
    turn_relation: Literal[
        "new_topic",
        "same_topic_new_focus",
        "same_focus_feedback",
        "same_focus_solution",
        "same_topic_followup",
        "new_task",
        "off_topic",
        "unclear",
    ] = "unclear"
    feedback_on_last_move: Literal[
        "helpful",
        "not_helpful",
        "neutral",
        "unknown",
    ] = "unknown"
    requested_help_type: Literal[
        "hint",
        "explanation",
        "example",
        "check",
        "full_solution",
        "none",
    ] = "none"
    task_request_type: Literal[
        "new_task_any",
        "same_topic_new_task",
        "different_task_same_topic",
        "task_by_topic",
        "return_previous_task",
        "continue_current_task",
        "none",
    ] = "none"

    student_state: Literal[
        "frustrated",        # emotional blockiert, kurze Antworten, Abbruchgefahr
        "confused",          # inhaltlich verloren, weiß nicht wo anfangen
        "notation_problem",  # versteht den Stoff aber nicht die Symbole
        "needs_confirmation", # unsicher ob er richtig liegt, braucht Bestätigung
        "engaged",           # aktiv dabei, macht Fortschritte
        "disengaged",        # kurze/einsilbige Antworten, wenig Engagement
        "unknown",
    ] = "unknown"

    inferred_depth_need: Literal[
        "conceptual",    # braucht das Warum, nicht das Wie
        "procedural",    # braucht konkrete Schritte
        "symbolic",      # braucht Symbolerklärung
        "example_based", # braucht ein konkretes Beispiel zum Anfassen
        "confirmatory",  # braucht nur Bestätigung dass er richtig liegt
        "unknown",
    ] = "unknown"


class AssessmentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "correct",
        "mostly_correct",
        "partially_correct",
        "incorrect",
        "no_attempt",
        "not_applicable",
    ]
    is_solution_attempt: bool = False
    detected_error: str | None = None
    feedback_focus: str | None = None
    valid_parts: list[str] = Field(default_factory=list)
    missing_parts: list[str] = Field(default_factory=list)
    solution_alignment: str | None = None
    next_step_hint: str | None = None
    repeated_error: bool = False
    repeated_error_detail: str | None = None


class TutorPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal[
        "ask_question",
        "explain_concept",
        "confirm_and_extend",
        "give_feedback",
        "give_hint",
        "ask_back",
        "correct_misconception",
        "mini_example",
        "guide_without_solving",
        "recommend_task",
        "off_topic",
    ]
    focus: str
    strategy: str | None = None
    teaching_move: Literal[
        "definition",
        "example",
        "formula",
        "contrast",
        "micro_step",
        "diagnostic_question",
        "visual_description",
        "error_feedback",
        "hint",
        "encouragement",
    ] | None = None
    representation: Literal[
        "words",
        "symbols",
        "everyday_analogy",
        "concrete_numbers",
        "formula_parts",
        "task_context",
        "table",
        "visual_description",
        "none",
    ] | None = None
    granularity: Literal[
        "whole_concept",
        "one_term",
        "one_symbol",
        "one_formula_part",
        "one_step",
        "one_error",
        "one_question",
    ] | None = None
    response_shape: Literal[
        "targeted_feedback",
        "socratic_hint",
        "direct_explanation",
        "mini_step",
        "diagnostic_question",
        "worked_micro_example",
        "encouragement",
        "topic_redirect",
    ] | None = None
    guidance_level: Literal["low", "medium", "high"] | None = None
    avoid: str | None = None


class GeneratedPracticeTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_supported: bool = True
    task_id: str = ""
    title: str = ""
    topic_id: str | None = None
    topic_label: str | None = None
    focus: str = ""
    difficulty: Literal["basic", "medium", "advanced"] = "basic"
    task_text: str = ""
    target_concepts: list[str] = Field(default_factory=list)
    solutions: list[str] = Field(default_factory=list)
    typical_errors: list[str] = Field(default_factory=list)
    next_step_hint: str | None = None
    source_context_ids: list[str] = Field(default_factory=list)
    source: Literal["generated_from_course_context"] = "generated_from_course_context"
    generated: bool = True
