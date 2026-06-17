from __future__ import annotations

import re
from typing import Any

_UMLAUT_MAP = {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}
_TOKEN_RE   = re.compile(r"[\wäöüÄÖÜß]+")
_SLUG_RE    = re.compile(r"[^a-z0-9]+")

# Gemeinsame Stopword-Liste fuer task_nav_terms (min. 3 Zeichen) UND task_store._query_terms (min. 2 Zeichen).
# task_store importiert diese Liste direkt — keine zweite Liste pflegen.
_TASK_NAV_STOPWORDS = {
    # Aufgaben-Navigation
    "aufgabe", "aufgaben", "dazu", "eine", "einen", "ein", "ander", "andere",
    "anderen", "weitere", "weiteren", "noch", "nochmal", "alte", "alten",
    "vorige", "vorigen", "vorherige", "vorherigen", "zurueck", "wieder",
    "bitte", "gib", "gibt", "hast", "du", "mir", "von", "zu", "zur", "zum",
    # Allgemeine deutsche Stoppwoerter
    "der", "die", "das", "den", "dem", "des", "und", "oder", "in", "im",
    "bei", "mit", "fuer", "ueber", "ueber", "hat", "haben", "machen",
    "kann", "koennen", "welche", "was", "ist", "sind",
    # Bestaetigungen / Fuellwoerter
    "ja", "ok", "okay", "jop", "es",
    # Generische Kursbegriffe (kein sinnvoller Suchterm)
    "thema",
}

def umlaut_normalize(text: str) -> str:
    for k, v in _UMLAUT_MAP.items():
        text = text.replace(k, v)
    return text.lower()


def slug(value: str) -> str:
    return _SLUG_RE.sub("_", umlaut_normalize(value)).strip("_")[:60] or "practice"


def join_query(*parts: Any) -> str:
    seen: set[str] = set()
    out: list[str] = []
    for part in parts:
        text = str(part or "").strip()
        key  = text.lower()
        if text and key not in seen:
            out.append(text)
            seen.add(key)
    return " ".join(out)


def task_nav_terms(*parts: Any) -> set[str]:
    text = umlaut_normalize(" ".join(str(p or "") for p in parts).replace("_", " "))
    return {t for t in _TOKEN_RE.findall(text) if len(t) >= 3 and t not in _TASK_NAV_STOPWORDS}


def looks_like_topic_id(value: str | None) -> bool:
    return bool(value and re.fullmatch(r"[a-z0-9_]+", str(value)))


def ctx_field(item: dict[str, Any], *keys: str) -> str:
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    for k in keys:
        v = item.get(k) or meta.get(k)
        if v:
            return str(v).strip()
    return ""


def context_id(item: dict[str, Any]) -> str:
    return ctx_field(item, "id", "document_id", "title")


def context_title(item: dict[str, Any]) -> str:
    return ctx_field(item, "title")


def context_text(item: dict[str, Any]) -> str:
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    return " ".join(str(p or "") for p in (
        item.get("text"), item.get("title"),
        meta.get("title"), meta.get("topic_name"), item.get("topic_id"),
    ))


def context_topic_id(items: list[dict[str, Any]]) -> str | None:
    for item in items:
        tid = item.get("topic_id") or (item.get("metadata") or {}).get("topic_id")
        if tid:
            return str(tid)
    return None


def context_supports_query(items: list[dict[str, Any]], *anchors: str | None) -> bool:
    terms = {
        token
        for anchor in anchors
        for token in _TOKEN_RE.findall(str(anchor or "").lower())
        if len(token) >= 4 and token not in _TASK_NAV_STOPWORDS
    }
    if not terms:
        return False
    haystack = "\n".join(context_text(item).lower() for item in items)
    return any(term in haystack for term in terms)


def task_topic(task: dict[str, Any]) -> str | None:
    return task.get("topic_id") or task.get("topic")


def task_query(task: dict[str, Any]) -> str:
    return " ".join(filter(None, (task.get(k) for k in ("task_text", "text", "title", "topic", "topic_id"))))


def task_ref_score(task: dict[str, Any], ref: dict[str, Any], query_terms: set[str]) -> int:
    if not query_terms:
        return 0
    haystack = task_nav_terms(
        task.get("task_id"), task.get("id"), task.get("title"),
        task.get("topic_id"), task.get("topic"), task.get("task_text"), task.get("text"),
        " ".join(str(x) for x in (task.get("target_concepts") or [])),
        ref.get("student"), ref.get("focus"),
        ref.get("active_topic_label"), ref.get("active_focus"),
    )
    return sum(1 for term in query_terms if any(term == t or term in t or t in term for t in haystack))


def result(**kw: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "task": None,
        "active_task_id": None,
        "active_topic_id": None,
        "retrieved_context": [],
        "internal_task_context": None,
    }
    return {**defaults, **kw}


def task_result(
    *,
    task: dict[str, Any],
    task_id: Any,
    task_topic_id: str | None,
    retrieved: list,
    internal: Any,
    **kw: Any,
) -> dict[str, Any]:
    return result(
        active_task_id=task_id,
        active_topic_id=task_topic_id,
        task=task,
        retrieved_context=retrieved,
        internal_task_context=internal,
        **kw,
    )
