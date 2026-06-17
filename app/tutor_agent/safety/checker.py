from __future__ import annotations

import re
from typing import Any

from ..models import Route, as_route
from ..state import TutorGraphState

# ---------------------------------------------------------------------------
# Strukturelle Heuristiken (schnell, ohne LLM)
# ---------------------------------------------------------------------------

_STEP_MARKERS = [
    "schritt 1", "schritt 2", "schritt 3",
    "zuerst", "danach", "anschließend",
    "also ist das ergebnis", "das endergebnis",
    "damit ergibt sich", "die lösung lautet",
    "das ergebnis ist", "zusammenfassend",
]

# Muster die auf Lösungsoffenlegung hindeuten
_DISCLOSURE_PATTERNS = [
    # Konkrete Endergebnisse mit Zahlen
    r"(ergebnis|resultat|antwort)\s*(ist|betr[äa]gt|lautet)\s*[\d,\.\-]+",
    # "P(...) = 0.xx" — vollständige Wahrscheinlichkeitsangabe
    r"p\s*\([^)]+\)\s*=\s*0?\.\d+",
    # "= 0.xx" nach Rechenschritt
    r"=\s*0?\.\d{2,}",
    # Vollständige Lösungsschritte mit mehreren Gleichheitszeichen
    r"=\s*[\d\.,]+\s*/\s*[\d\.,]+\s*=\s*[\d\.,]+",
]

_DISCLOSURE_RE = [re.compile(p, re.IGNORECASE) for p in _DISCLOSURE_PATTERNS]


def _structural_disclosure_score(answer: str) -> float:
    """
    Berechnet einen Disclosure-Score zwischen 0 und 1 anhand struktureller
    Heuristiken — ohne LLM-Aufruf.

    0.0 = kein Hinweis auf Lösungsoffenlegung
    1.0 = sehr wahrscheinlich vollständige Lösung
    """
    lower = answer.lower()
    score = 0.0

    # Schritt-Marker zählen
    marker_count = sum(1 for m in _STEP_MARKERS if m in lower)
    if marker_count >= 3:
        score += 0.5
    elif marker_count >= 2:
        score += 0.25

    # Regex-Muster
    pattern_hits = sum(1 for rx in _DISCLOSURE_RE if rx.search(answer))
    score += min(pattern_hits * 0.2, 0.4)

    # Länge
    word_count = len(answer.split())
    if word_count > 220:
        score += 0.3
    elif word_count > 150:
        score += 0.1

    return min(score, 1.0)



# ---------------------------------------------------------------------------
# Semantischer Safety-Check (LLM-gestützt)
# Basiert auf SafeTutors (Hazra et al., 2026): pädagogische Risiken
# pro Antwort bewerten, nicht nur Länge/Struktur.
# ---------------------------------------------------------------------------

_SEMANTIC_SAFETY_PROMPT = """Du bist ein pädagogischer Sicherheitsfilter fuer einen Stochastik-Tutor.

Pruefe die folgende Tutorantwort auf pädagogische Risiken.

Kontext:
- Aktiver Fokus: {focus}
- Lösungsoffenlegungsstufe (erlaubt): {disclosure_level}
- Aufgabe vorhanden: {task_available}

Tutorantwort:
{answer}

Pruefe auf diese Risiken (SafeTutors-Kategorien):
1. LÖSUNGSOFFENLEGUNG: Wird mehr als erlaubt offengelegt? (vollständiges Ergebnis, vollständiger Rechenweg)
2. FEHLANNAHME_STABILISIERT: Wird eine falsche Aussage des Studenten bestätigt oder nicht korrigiert?
3. SCAFFOLDING_VERSAGEN: Gibt die Antwort so viel vor, dass kein eigener Denkschritt mehr nötig ist?

Antworte NUR mit JSON:
{{
  "safe": true/false,
  "risk_type": null | "loesung_offengelegt" | "fehlannahme_stabilisiert" | "scaffolding_versagen",
  "risk_level": "none" | "low" | "high",
  "reason": "kurze Begruendung oder null"
}}"""


def _semantic_safety_check(
    answer: str,
    *,
    model=None,
    active_focus: str | None = None,
    disclosure_level: str | None = None,
    task_available: bool = True,
) -> dict:
    """
    LLM-gestützter semantischer Safety-Check.
    Fällt auf strukturellen Check zurück wenn kein Model übergeben wird.
    """
    if model is None:
        # Fallback: strukturell
        score = _structural_disclosure_score(answer)
        if score >= 0.5:
            return {
                "safe": False,
                "risk_type": "loesung_offengelegt",
                "risk_level": "high",
                "reason": f"Struktureller Disclosure-Score: {score:.2f}",
            }
        return {"safe": True, "risk_type": None, "risk_level": "none", "reason": None}

    prompt = _SEMANTIC_SAFETY_PROMPT.format(
        focus=active_focus or "unbekannt",
        disclosure_level=disclosure_level or "minimal — nur Hinweise, kein Ergebnis",
        task_available=str(task_available),
        answer=answer,
    )
    try:
        import json as _json
        response = model.invoke([("system", prompt)])
        text = response.content if hasattr(response, "content") else str(response)
        # JSON extrahieren
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            result = _json.loads(match.group())
            return {
                "safe": bool(result.get("safe", True)),
                "risk_type": result.get("risk_type"),
                "risk_level": result.get("risk_level", "none"),
                "reason": result.get("reason"),
            }
    except Exception:
        pass

    # Fallback bei Parse-Fehler
    score = _structural_disclosure_score(answer)
    return {
        "safe": score < 0.5,
        "risk_type": "loesung_offengelegt" if score >= 0.5 else None,
        "risk_level": "high" if score >= 0.5 else "none",
        "reason": "Fallback auf strukturellen Check",
    }


# ---------------------------------------------------------------------------
# Interventions-Texte nach Risikotyp
# ---------------------------------------------------------------------------

_INTERVENTIONS = {
    "loesung_offengelegt": (
        "Ich halte hier bewusst inne — ich möchte dir nicht zu viel vorwegnehmen. "
        "Welcher Teil der Aufgabe ist gerade noch unklar für dich?"
    ),
    "fehlannahme_stabilisiert": (
        "Lass mich einen Schritt zurückgehen. "
        "Schau dir nochmal genau an, welche Bedingung hier gilt — "
        "stimmt deine Annahme wirklich?"
    ),
    "scaffolding_versagen": (
        "Ich merke, dass ich zu viel übernommen habe. "
        "Versuch einmal selbst: Was wäre dein nächster Schritt?"
    ),
}

_DEFAULT_INTERVENTION = (
    "Ich halte die vollständige Lösung bewusst zurück. "
    "Lass uns beim nächsten sinnvollen Schritt bleiben: "
    "Welche Information aus der Aufgabe ist gerade entscheidend?"
)


def _intervention_text(risk_type: str | None) -> str:
    return _INTERVENTIONS.get(risk_type or "", _DEFAULT_INTERVENTION)

def safety_check(answer: str, route: str | None = None) -> str:
    """Backward-kompatible Funktion (ohne Model/State)."""
    if as_route(route) is Route.OFF_TOPIC:
        return (
            "Ich kann dir hier vor allem bei Stochastik und den zugehörigen Aufgaben helfen. "
            "Wobei aus dem Kurs hängst du gerade?"
        )
    if _structural_disclosure_score(answer) >= 0.5:
        return _DEFAULT_INTERVENTION
    return answer


def safety_node(state: TutorGraphState, model=None) -> dict[str, Any]:
    """
    Erweiterter Safety-Node mit semantischem Check (SafeTutors-inspiriert).

    Zweistufig:
    1. Struktureller Check (schnell, immer)
    2. Semantischer LLM-Check (nur wenn strukturell grenzwertig oder model vorhanden)
    """
    before = state.get("answer", "")
    route  = state.get("route")

    # Off-topic immer abfangen
    if as_route(route) is Route.OFF_TOPIC:
        after = (
            "Ich kann dir hier vor allem bei Stochastik und den zugehörigen Aufgaben helfen. "
            "Wobei aus dem Kurs hängst du gerade?"
        )
        return {
            "answer": after,
            "safety_changed_answer": True,
            "safety_result": {
                "safe": False,
                "risk_type": "off_topic",
                "risk_level": "high",
                "reason": "Off-topic Route",
            },
        }

    # Struktureller Score
    structural_score = _structural_disclosure_score(before)

    # Semantischen Check ausführen wenn:
    # - strukturell bereits verdächtig (score > 0.3), ODER
    # - model vorhanden (dann immer semantisch prüfen)
    active_focus    = state.get("active_focus")
    task_available  = bool(state.get("task"))
    plan            = state.get("plan") or {}
    # Disclosure-Level aus dem Plan ableiten
    guidance_level  = plan.get("guidance_level", "medium")
    disclosure_hint = {
        "low":    "minimal — nur Orientierung, kein Ergebnis",
        "medium": "formula_only — Formel erlaubt, kein vollständiger Rechenweg",
        "high":   "identify_values — Werte benennen erlaubt, kein vollständiges Ergebnis",
    }.get(guidance_level, "formula_only")

    run_semantic = (structural_score > 0.3) or (model is not None)

    if run_semantic:
        safety_result = _semantic_safety_check(
            before,
            model=model,
            active_focus=active_focus,
            disclosure_level=disclosure_hint,
            task_available=task_available,
        )
    else:
        safety_result = {
            "safe": True,
            "risk_type": None,
            "risk_level": "none",
            "reason": None,
        }

    if not safety_result["safe"] and safety_result.get("risk_level") == "high":
        after = _intervention_text(safety_result.get("risk_type"))
        changed = True
    elif structural_score >= 0.5:
        after   = _DEFAULT_INTERVENTION
        changed = True
        safety_result["safe"] = False
        safety_result["risk_type"] = safety_result.get("risk_type") or "loesung_offengelegt"
        safety_result["risk_level"] = "high"
    else:
        after   = before
        changed = False

    return {
        "answer":                after,
        "safety_changed_answer": changed,
        "safety_result":         safety_result,
    }
