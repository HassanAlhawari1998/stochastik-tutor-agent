from __future__ import annotations

import re
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_config, make_chat_model
from app.tutor_agent import TutorAgent


st.set_page_config(page_title="Stochastik Tutor")
st.title("Stochastik Tutor")


@st.cache_resource(show_spinner=False)
def get_agent() -> TutorAgent:
    cfg = get_config()
    return TutorAgent(
        model=make_chat_model(),
        data_dir=cfg.data_dir,
        chroma_dir=cfg.chroma_dir,
        chroma_collection_name=cfg.chroma_collection_name,
    )


def run_turn(user_input: str) -> dict:
    with st.spinner("Tutor wird vorbereitet..."):
        agent = get_agent()

    with st.spinner("Tutor denkt nach..."):
        return agent.run_turn(
            user_input=user_input,
            state=st.session_state["tutor_state"],
            learner_id=st.session_state["learner_id"],
        )


def reset_dialog() -> None:
    st.session_state["tutor_state"] = {}
    st.session_state["last_result"] = None
    st.session_state["messages"] = []
    st.session_state["last_debug"] = {}
    get_agent.clear()


def format_display_text(text: str) -> str:
    text = str(text or "")
    # \[...\] und \(...\) → $$ und $
    text = re.sub(r"\\\[(.*?)\\\]", r"$$\1$$", text, flags=re.DOTALL)
    text = re.sub(r"\\\((.*?)\\\)", r"$\1$", text, flags=re.DOTALL)
    # Backtick-Code der LaTeX enthält → $...$
    text = re.sub(r"`(\\[a-zA-Z{].*?)`", r"$\1$", text)
    # Inline-Code mit P(...) → $...$
    text = re.sub(r"`(P\s*\([^`]+\))`", r"$\1$", text)
    return _wrap_plain_probability_formulas(text)


def _wrap_plain_probability_formulas(text: str) -> str:
    parts = re.split(r"(\$\$.*?\$\$|\$.*?\$)", text, flags=re.DOTALL)
    return "".join(
        part if part.startswith("$") else _wrap_probability_formulas_in_plain_text(part)
        for part in parts
    )


def _wrap_probability_formulas_in_plain_text(text: str) -> str:
    probability_expression = re.compile(
        r"(?<![$\\])"
        r"("
        r"P\s*\([^)]*\)"
        r"(?:\s*(?:=|<=|>=|<|>)\s*[-+]?\d+(?:[,.]\d+)?)?"
        r")"
    )
    latex_expression = re.compile(
        r"(?<![$\\])"
        r"(\\(?:frac|binom|sqrt)\{[^{}\n]+\}(?:\{[^{}\n]+\})?)"
    )

    text = probability_expression.sub(r"$\1$", text)
    return latex_expression.sub(r"$\1$", text)


def task_chat_text(task: dict) -> str:
    task_id = task.get("task_id") or task.get("id")
    title = task.get("title") or "Aufgabe"
    topic_id = task.get("topic_id") or task.get("topic")
    task_text = task.get("task_text") or task.get("text") or ""

    heading = f"**Aufgabe {task_id}: {title}**" if task_id else f"**{title}**"
    parts = [heading]

    if topic_id:
        parts.append(f"_Thema: {topic_id}_")

    if task_text:
        parts.append("**Aufgabenstellung**")
        parts.append(task_text.strip())

    return "\n\n".join(parts).strip()


def format_task_statement(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "").strip())
    text = _format_given_sets(text)
    return _format_subtasks(text)


def task_statement_preview(text: str, limit: int = 700) -> str:
    text = re.sub(r"\s+", " ", str(text or "").strip())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].strip()
    return f"{cut} ..."


def _format_given_sets(text: str) -> str:
    match = re.search(
        r"(Folgende .*? gegeben:)\s*(.*?)\.\s*(Bestimmen Sie:.*)",
        text,
    )
    if not match:
        return text

    prefix = text[: match.start()].strip()
    lead = match.group(1).strip()
    raw_sets = match.group(2).strip()
    tail = match.group(3).strip()

    sets = [
        item.strip()
        for item in re.split(r",\s*(?=\\\([A-Za-z]\s*=)", raw_sets)
        if item.strip()
    ]
    if len(sets) < 2:
        return text

    parts = []
    if prefix:
        parts.append(prefix)
    parts.append(lead)
    parts.extend(f"- {item}" for item in sets)
    parts.append(tail)
    return "\n\n".join(parts)


def _format_subtasks(text: str) -> str:
    match = re.search(r"Bestimmen Sie:\s*(.*)$", text, flags=re.DOTALL)
    if not match:
        return text

    body = match.group(1).strip()
    split = re.split(r"\s*([a-z]\))\s*", body)
    if len(split) < 3:
        return text

    items = []
    for index in range(1, len(split), 2):
        label = split[index]
        content = split[index + 1].strip().rstrip(";. ")
        if content:
            items.append(f"- **{label}** {content}")

    if not items:
        return text

    prefix = text[: match.start()].strip()
    return "\n\n".join(
        part
        for part in [
            prefix,
            "**Bestimmen Sie:**\n" + "\n".join(items),
        ]
        if part
    )


def topic_label(topic_id: str | None) -> str:
    return str(topic_id or "").replace("_", " ").strip()


def render_task_card(task: dict | None, fallback_content: str | None = None) -> None:
    if not task:
        if fallback_content:
            with st.container(border=True):
                st.markdown(format_display_text(fallback_content))
        return

    task_id = task.get("task_id") or task.get("id")
    title = task.get("title") or "Aufgabe"
    topic_id = task.get("topic_id") or task.get("topic")
    task_text = task.get("task_text") or task.get("text") or ""

    with st.container(border=True):
        st.caption("Aktive Aufgabe")
        st.markdown(
            f"### Aufgabe {task_id}: {title}" if task_id else f"### {title}"
        )

        if topic_id:
            st.caption(f"Thema: {topic_label(topic_id)}")

        if task_text:
            st.markdown("**Aufgabenstellung**")
            if len(task_text) > 900:
                st.markdown(format_display_text(format_task_statement(task_statement_preview(task_text))))
                with st.expander("Vollständige Aufgabenstellung"):
                    st.markdown(format_display_text(format_task_statement(task_text)))
            else:
                st.markdown(format_display_text(format_task_statement(task_text)))


def append_task_message(state: dict) -> None:
    task = state.get("task")
    if not task:
        return

    task_id = task.get("task_id") or task.get("id")
    for message in st.session_state["messages"]:
        if message.get("kind") == "task" and message.get("task_id") == task_id:
            return

    st.session_state["messages"].append(
        {
            "role": "task",
            "kind": "task",
            "task_id": task_id,
            "task": task,
            "content": task_chat_text(task),
        }
    )


def store_result(result: dict) -> None:
    st.session_state["tutor_state"] = result["state"]
    st.session_state["last_result"] = result
    st.session_state["last_debug"] = result["debug"]
    append_task_message(result["state"])

    selected_new_task = (
        result.get("state", {}).get("route") == "new_task"
        and result.get("state", {}).get("task")
    )

    if result.get("answer") and not selected_new_task:
        st.session_state["messages"].append(
            {"role": "assistant", "content": result["answer"]}
        )


def start_new_task() -> None:
    try:
        result = run_turn("Gib mir eine neue Aufgabe.")
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    store_result(result)
    st.rerun()


def render_welcome() -> None:
    st.markdown(
        """
### Wissenschaftlicher Stochastik-Tutor

Willkommen. Dieser Tutor unterstützt dich bei der präzisen Bearbeitung
stochastischer Aufgaben. Im Mittelpunkt steht nicht das schnelle Endergebnis,
sondern eine nachvollziehbare Argumentation: Ereignisse sauber beschreiben,
Voraussetzungen prüfen, geeignete Formeln auswählen und den nächsten
begründeten Schritt formulieren.

Beginne mit einer fachlichen Frage oder wähle eine Aufgabe aus dem
vorhandenen Aufgabenpool.
"""
    )


if "learner_id" not in st.session_state:
    st.session_state["learner_id"] = "default"

if "debug_mode" not in st.session_state:
    st.session_state["debug_mode"] = False

if "tutor_state" not in st.session_state:
    st.session_state["tutor_state"] = {}

if "last_result" not in st.session_state:
    st.session_state["last_result"] = None

if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "last_debug" not in st.session_state:
    st.session_state["last_debug"] = {}

state = st.session_state.get("tutor_state", {})
task = state.get("task")

with st.sidebar:
    st.header("TutorAgent")
    st.checkbox("Debug-Modus", key="debug_mode")

    if st.button("Dialog zurücksetzen"):
        reset_dialog()
        st.rerun()

    st.divider()
    st.caption(
        f"Lernprofil: {st.session_state['learner_id']} | Aufgabenwahl im "
        "TutorAgent-Plan"
    )

    st.header("Aktive Aufgabe")

    if task:
        task_id = task.get("task_id") or task.get("id")
        title = task.get("title") or "Aufgabe"
        topic_id = task.get("topic_id") or task.get("topic")
        task_text = task.get("task_text") or task.get("text") or ""
        if task_id:
            st.caption(f"ID: {task_id}")
        st.caption(f"Titel: {title}")
        st.caption(f"Thema: {topic_label(topic_id)}")
        if task_text:
            suffix = "..." if len(task_text) > 240 else ""
            st.caption(f"{task_text[:240]}{suffix}")
    else:
        st.info("Noch keine Aufgabe ausgewählt.")

    if st.button("Neue Aufgabe"):
        start_new_task()

if not st.session_state["messages"]:
    render_welcome()

for message in st.session_state["messages"]:
    if message.get("kind") == "task":
        render_task_card(
            message.get("task"),
            fallback_content=message.get("content"),
        )
    else:
        st.chat_message(message["role"]).markdown(
            format_display_text(message["content"])
        )

user_input = st.chat_input("Wobei hängst du gerade?")

if user_input:
    st.session_state["messages"].append({"role": "user", "content": user_input})

    try:
        result = run_turn(user_input)
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    store_result(result)
    st.rerun()

debug = st.session_state.get("last_debug", {})

if st.session_state["debug_mode"]:
    with st.expander("Debug-Trace"):
        st.subheader("Observe")
        st.json(debug.get("observation"))

        st.subheader("Route / Tool-Entscheidung")
        st.json({"route": debug.get("route")})

        st.subheader("Aktive Aufgabe")
        st.json(debug.get("task"))

        st.subheader("Dialog-Anker")
        st.json(debug.get("dialog_anchor") or {"active_topic_label": None, "active_focus": None})

        st.subheader("Task-Suche")
        st.json(debug.get("task_search") or {"status": "nicht verwendet"})

        st.subheader("Generierte Aufgabe")
        st.json(debug.get("generated_task") or {"status": "nicht verwendet"})

        st.subheader("Kontext-Suche")
        st.json(debug.get("context_query") or {"status": "nicht verwendet"})

        st.subheader("Kontext / RAG")
        st.json(debug.get("retrieved_context"))

        st.subheader("Assessment")
        st.json(debug.get("assessment"))

        st.subheader("Plan")
        st.json(debug.get("plan"))

        st.subheader("Lernendenmodell")
        st.json(debug.get("learner"))

        st.subheader("Memory")
        st.json(debug.get("memory"))

        st.subheader("Safety")
        st.json(debug.get("safety"))

        st.subheader("Reflection / Verlauf")
        st.json(debug.get("reflection"))
