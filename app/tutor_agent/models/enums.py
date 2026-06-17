from __future__ import annotations
from enum import StrEnum

from app.tutor_agent.utils.enum_utils import _as_enum


class AssessmentStatus(StrEnum):
    CORRECT = "correct"
    MOSTLY_CORRECT = "mostly_correct"
    INCORRECT = "incorrect"
    PARTIALLY_CORRECT = "partially_correct"
    NO_ATTEMPT = "no_attempt"
    NOT_APPLICABLE = "not_applicable"


class ObservationKind(StrEnum):
    SOLUTION_ATTEMPT = "solution_attempt"
    CONCEPT_QUESTION = "concept_question"
    STUCK_REQUEST = "stuck_request"
    TASK_QUESTION = "task_question"
    EXAMPLE_REQUEST = "example_request"
    NEW_TASK_REQUEST = "new_task_request"
    FULL_SOLUTION_REQUEST = "full_solution_request"
    OFF_TOPIC = "off_topic"
    OTHER = "other"


class Route(StrEnum):
    NORMAL = "normal"
    NEW_TASK = "new_task"
    OFF_TOPIC = "off_topic"


class TutorOutcome(StrEnum):
    WORKED = "worked"
    NOT_WORKED = "not_worked"
    NOT_EVALUABLE = "not_evaluable"


class PlanMode(StrEnum):
    ASK_QUESTION = "ask_question"
    EXPLAIN_CONCEPT = "explain_concept"
    CONFIRM_AND_EXTEND = "confirm_and_extend"
    GIVE_FEEDBACK = "give_feedback"
    GIVE_HINT = "give_hint"
    ASK_BACK = "ask_back"
    CORRECT_MISCONCEPTION = "correct_misconception"
    MINI_EXAMPLE = "mini_example"
    GUIDE_WITHOUT_SOLVING = "guide_without_solving"
    RECOMMEND_TASK = "recommend_task"
    OFF_TOPIC = "off_topic"


def as_assessment_status(value) -> AssessmentStatus | None:
    return _as_enum(AssessmentStatus, value)


def as_observation_kind(value) -> ObservationKind | None:
    return _as_enum(ObservationKind, value)


def as_route(value) -> Route:
    return _as_enum(Route, value) or Route.NORMAL


def as_plan_mode(value) -> PlanMode | None:
    return _as_enum(PlanMode, value)