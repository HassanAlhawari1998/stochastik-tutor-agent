"""
Lernstands-Modellierung fuer den Tutor-Agenten.

Aus den bisherigen Beitraegen zu einem Thema wird eine einfache Erfolgsquote
gebildet. Sie dient als internes Steuerungssignal fuer den plan-Schritt und ist
bewusst kein validiertes Lernmass.
"""

from __future__ import annotations
from typing import Any

from ..models import AssessmentStatus, as_assessment_status


# ---------------------------------------------------------------------------
# Status-Mapping fuer bewertbare Beitraege.
# not_applicable wird bewusst NICHT abgebildet (Konzeptfragen, Loesungsbitten
# tragen nicht zur Erfolgsquote bei).
# ---------------------------------------------------------------------------
STATUS_SCORE: dict[AssessmentStatus, float] = {
    AssessmentStatus.CORRECT:           1.0,
    AssessmentStatus.MOSTLY_CORRECT:    0.85,
    AssessmentStatus.PARTIALLY_CORRECT: 0.5,
    AssessmentStatus.INCORRECT:         0.0,
    AssessmentStatus.NO_ATTEMPT:        0.15,
}


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def score_assessment_status(status: str | None) -> float | None:
    """Mappt einen Statuswert auf eine Zahl zwischen 0 und 1. Gibt None bei
    not_applicable oder unbekanntem Status zurueck (diese Beitraege werden
    nicht in die Erfolgsquote uebernommen)."""
    status_enum = as_assessment_status(status)
    return STATUS_SCORE.get(status_enum) if status_enum is not None else None


# ---------------------------------------------------------------------------
# Niveauschaetzung aus Erfolgsquote.
# ---------------------------------------------------------------------------
def estimate_level(score: float | None, attempts: int) -> str:
    """Drei Niveau-Stufen: basic / intermediate / advanced. unknown bei
    fehlenden Daten."""
    if attempts <= 0 or score is None:
        return "unknown"
    if score < 0.4:
        return "basic"
    if score < 0.75:
        return "intermediate"
    return "advanced"


# ---------------------------------------------------------------------------
# Unterstuetzungsbedarf.
#
# Einfache If-Then-Logik aus Erfolgsquote, repeated_error_count und
# current_help_level.
# ---------------------------------------------------------------------------
def estimate_support_need(
    knowledge_score: float | None = None,
    confidence: float = 0.0,
    current_help_level: int = 0,
    repeated_error_count: int = 0,
) -> str:
    """Bestimmt den Unterstuetzungsbedarf (high/medium/low). Die Eingabe
    knowledge_score wird hier als Erfolgsquote behandelt; der Parametername
    bleibt aus Kompatibilitaetsgruenden erhalten."""
    if current_help_level >= 2 or repeated_error_count >= 2:
        return "high"

    if knowledge_score is None:
        if current_help_level >= 1 or repeated_error_count >= 1 or confidence < 0.25:
            return "medium"
        return "low"

    if knowledge_score < 0.4:
        return "high"
    if knowledge_score < 0.7 or current_help_level >= 1 or repeated_error_count >= 1:
        return "medium"
    return "low"


# ---------------------------------------------------------------------------
# Themen-Update.
#
# Funktion heisst weiterhin update_knowledge_score, damit memory_store.py
# nicht angepasst werden muss. Sie schreibt jetzt eine einfache Erfolgsquote
# (success_rate) in den topic_state. Die alten Felder bayes_score,
# recency_score und confidence bleiben mit None erhalten.
# ---------------------------------------------------------------------------
def update_knowledge_score(
    topic_state: dict[str, Any],
    status: str | None,
    repeated_error_count: int = 0,
    help_level: int = 0,
) -> dict[str, Any]:
    """Aktualisiert die einfache Erfolgsquote pro Thema."""
    status_score = score_assessment_status(status)
    if status_score is None:
        return topic_state

    attempts  = int(topic_state.get("attempts", 0) or 0) + 1
    score_sum = float(topic_state.get("score_sum", 0.0) or 0.0) + status_score
    success_rate = score_sum / attempts if attempts > 0 else 0.0

    topic_state.update({
        "attempts":        attempts,
        "score_sum":       round(score_sum, 4),
        "success_rate":    round(success_rate, 4),
        "knowledge_score": round(success_rate, 4),  # Alias fuer Abwaertskompatibilitaet
        "estimated_level": estimate_level(success_rate, attempts),
        "bayes_score":     None,
        "recency_score":   None,
        "confidence":      None,
        "last_status":     status,
    })
    return topic_state


# ---------------------------------------------------------------------------
# Lernender-Snapshot fuer den plan-Prompt.
# ---------------------------------------------------------------------------
def build_learner_snapshot(
    learner_profile: dict[str, Any],
    topic_id: str | None,
    fallback_help_level: int = 0,
    repeated_error_count: int = 0,
    fallback_misconceptions: list[str] | None = None,
) -> dict[str, Any]:
    """Single source of truth fuer den lernerbezogenen Snapshot."""
    topic = topic_id or "unknown"
    topics = learner_profile.get("topics", {}) if isinstance(learner_profile, dict) else {}
    topic_state = topics.get(topic, {}) if isinstance(topics, dict) else {}

    attempts        = int(topic_state.get("attempts", 0) or 0)
    success_rate    = topic_state.get("success_rate")
    if success_rate is None:
        success_rate = topic_state.get("knowledge_score")

    current_help_level = int(topic_state.get("current_help_level", fallback_help_level) or 0)

    return {
        "topic_id":              topic,
        "attempts":              attempts,
        "correct_attempts":      int(topic_state.get("correct_attempts", 0) or 0),
        "success_rate":          success_rate,
        "knowledge_score":       success_rate,  # Alias
        "estimated_level":       topic_state.get("estimated_level") or estimate_level(success_rate, attempts),
        "support_need":          estimate_support_need(
            knowledge_score=success_rate,
            confidence=0.0,
            current_help_level=current_help_level,
            repeated_error_count=repeated_error_count,
        ),
        "current_help_level":    current_help_level,
        "repeated_error_count":  repeated_error_count,
        "known_misconceptions":  list(topic_state.get("known_misconceptions") or fallback_misconceptions or []),
        "bayes_score":           None,
        "recency_score":         None,
        "confidence":            None,
    }


# ---------------------------------------------------------------------------
# Adaptive Signale fuer den plan-Node.
#
# Nutzt Erfolgsquote und repeated_error_count. exhausted_moves,
# feedback_on_last_move und Scaffolding-Richtung werden mit einbezogen.
# ---------------------------------------------------------------------------
_ALL_MOVES = {
    "example", "definition", "formula", "contrast", "micro_step",
    "diagnostic_question", "visual_description", "error_feedback",
    "hint", "encouragement",
}


def _exhausted_moves(teaching_pattern: dict) -> list[str]:
    not_helpful = teaching_pattern.get("current_focus_not_helpful") or []
    return list({
        item.get("teaching_move", "")
        for item in not_helpful
        if item.get("teaching_move") and item.get("count", 0) >= 1
    })


def _scaffolding_direction(learner: dict, recent_turns: list[dict]) -> str:
    support_need = learner.get("support_need", "medium")
    help_level   = learner.get("current_help_level", 0)
    rep_errors   = learner.get("repeated_error_count", 0)

    recent_statuses = [t.get("status") for t in (recent_turns or [])[-3:]]
    correct_count = sum(1 for s in recent_statuses if s in {"correct", "mostly_correct"})
    failed_count  = sum(1 for s in recent_statuses if s in {"incorrect", "partially_correct"})

    if failed_count >= 2 or rep_errors >= 2 or support_need == "high":
        return "increase"
    if correct_count >= 2 and help_level > 0 and support_need == "low":
        return "decrease"
    return "maintain"


def _build_teaching_strategy(
    learner: dict,
    teaching_pattern: dict,
    exhausted: list[str],
    stalled: int,
    recent_turns: list[dict] | None = None,
    feedback_on_last_move: str | None = None,
    student_state: str | None = None,
    inferred_depth_need: str | None = None,
) -> str:
    """Liefert dem plan-Node eine kompakte Handlungsanweisung."""
    success_rate    = learner.get("success_rate")
    if success_rate is None:
        success_rate = 0.5
    support_need    = learner.get("support_need", "medium")
    estimated_level = learner.get("estimated_level", "intermediate")
    help_level      = learner.get("current_help_level", 0)
    misconceptions  = learner.get("known_misconceptions") or []

    parts: list[str] = []

    if feedback_on_last_move == "not_helpful":
        if exhausted:
            available = sorted(_ALL_MOVES - set(exhausted) - {"encouragement"})
            if available:
                pick = available[0]
                if support_need == "high" and "micro_step" in available:
                    pick = "micro_step"
                elif estimated_level == "advanced" and "diagnostic_question" in available:
                    pick = "diagnostic_question"
                parts.append(
                    f"SOFORTWECHSEL: Letzter Ansatz hat nicht geholfen. "
                    f"Verbraucht: {', '.join(exhausted)}. Jetzt: {pick}"
                )
            else:
                parts.append("SOFORTWECHSEL: Alle Ansaetze verbraucht. Diagnosefrage statt Erklaerung.")
        else:
            parts.append("SOFORTWECHSEL: Anderen Zugang waehlen, gleiche Form nicht wiederholen.")

    state_hints = {
        "frustrated":         "Student ist frustriert -- kurz anerkennen, EINEN kleinen Schritt.",
        "disengaged":         "Student desengagiert -- kurze, aktivierende Frage.",
        "notation_problem":   "Notationsproblem: Symbol erklaeren, nicht das Konzept dahinter.",
        "needs_confirmation": "Student braucht Bestaetigung -- klares Feedback und weiterfuehren.",
    }
    if student_state in state_hints:
        parts.append(state_hints[student_state])

    depth_map = {
        "conceptual":    "braucht das Warum, nicht nur die Formel.",
        "procedural":    "braucht konkrete Schritte.",
        "symbolic":      "braucht Symbolerklaerung.",
        "example_based": "lernt durch konkrete Beispiele.",
        "confirmatory":  "braucht nur kurze Bestaetigung.",
    }
    if inferred_depth_need in depth_map:
        parts.append(f"Erklaerbedarf: {depth_map[inferred_depth_need]}")

    if support_need == "high" or success_rate < 0.4:
        parts.append("Hoher Unterstuetzungsbedarf: einfache Sprache, ein Schritt, konkrete Werte.")
    elif estimated_level == "advanced" or success_rate >= 0.75:
        parts.append("Solides Wissen: Rueckfragen und Selbstpruefung bevorzugen.")
    elif stalled >= 3:
        parts.append(f"Nach {stalled} Turns ohne Fortschritt: kompletter Zugangswechsel, Diagnosefrage.")
    elif stalled >= 2:
        parts.append("Erklaerform wechseln: andere Darstellung, kleinere Granularitaet.")

    if misconceptions and stalled >= 1:
        mc = misconceptions[0] if len(misconceptions) == 1 else f"{len(misconceptions)} bekannte Fehlannahmen"
        parts.append(f"Fehlannahme gezielt aufgreifen: {mc}")

    if help_level >= 2:
        parts.append("Hilfsgrad bereits hoch -- konkreter fuehren, Loesung aber zurueckhalten.")

    if not parts:
        parts.append("Standard: diagnostische Frage oder kleiner Hinweis.")

    return " | ".join(parts)


def build_adaptive_signals(
    learner: dict,
    memory: dict,
    observation: dict | None = None,
) -> dict:
    """Liefert dem plan-Node die Steuerungssignale, auf die er sich in den
    Prompts stuetzt."""
    obs              = observation or {}
    teaching_pattern = memory.get("teaching_pattern") or {}
    recent_turns     = memory.get("recent_turns") or []
    task_memory      = memory.get("task_memory") or {}

    feedback_now      = obs.get("feedback_on_last_move")
    student_state_now = obs.get("student_state")
    depth_need_now    = obs.get("inferred_depth_need")

    exhausted = _exhausted_moves(teaching_pattern)

    open_focus = task_memory.get("open_focus")
    stalled_turns = 0
    for t in reversed(recent_turns):
        if t.get("focus") == open_focus and t.get("status") not in {"correct", "mostly_correct"}:
            stalled_turns += 1
        else:
            break

    pending = teaching_pattern.get("last_move_pending_feedback") or {}
    pending_move = pending.get("teaching_move")
    if pending_move and pending_move not in exhausted:
        if feedback_now == "not_helpful":
            exhausted = exhausted + [pending_move]
        elif stalled_turns >= 2:
            exhausted = exhausted + [pending_move]

    scaffolding = _scaffolding_direction(learner, recent_turns)
    if feedback_now == "not_helpful" and scaffolding == "maintain":
        scaffolding = "increase"
    elif feedback_now == "helpful" and scaffolding == "maintain":
        scaffolding = "decrease"

    teaching_strategy = _build_teaching_strategy(
        learner=learner,
        teaching_pattern=teaching_pattern,
        exhausted=exhausted,
        stalled=stalled_turns,
        recent_turns=recent_turns,
        feedback_on_last_move=feedback_now,
        student_state=student_state_now,
        inferred_depth_need=depth_need_now,
    )

    return {
        "exhausted_moves":        exhausted,
        "scaffolding_direction":  scaffolding,
        "stalled_turns_at_focus": stalled_turns,
        "feedback_on_last_move":  feedback_now,
        "help_level":             learner.get("current_help_level", 0),
        "teaching_strategy":      teaching_strategy,
        "success_rate":           learner.get("success_rate"),
        "support_need":           learner.get("support_need"),
        "note": (
            "teaching_strategy = wichtigstes Signal. "
            "support_need = Hilfsgrad-Tendenz. "
            "feedback_on_last_move = aktuelles Signal aus diesem Turn."
        ),
    }
