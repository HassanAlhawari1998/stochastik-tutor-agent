from __future__ import annotations

from uuid import uuid4
from typing import Any

from ..prompting import GENERATE_PRACTICE_TASK_PROMPT
from ..models import GeneratedPracticeTask
from ..stores import RetrievalStore, TaskStore
from ..utils.json_utils import json_block
from .context_utils import (
    context_id, context_supports_query, context_title, context_topic_id,
    join_query, result, slug, task_result, task_topic,
)


def generated_task_context(
    *,
    state: dict[str, Any],
    query: str,
    topic_id: str | None,
    active_topic_label: str | None,
    active_focus: str | None = None,
    task_store: TaskStore,
    retrieval_store: RetrievalStore,
    model=None,
    debug: dict[str, Any],
) -> dict[str, Any]:
    active_focus      = active_focus if active_focus is not None else state.get("active_focus")
    retrieved_context = retrieval_store.search(query=query, topic_id=topic_id, k=4)

    def no_gen(reason: str, extra: dict | None = None) -> dict[str, Any]:
        return result(
            active_task_id=None, active_topic_id=None,
            active_topic_label=active_topic_label, active_focus=active_focus,
            retrieved_context=retrieved_context,
            debug={**debug, "generated_task": {
                "status": "not_generated", "reason": reason, "query": query, **(extra or {})
            }},
        )

    if model is None or not retrieved_context:
        return no_gen("no_model_or_no_matching_course_context")
    if not context_supports_query(retrieved_context, active_topic_label, active_focus, query):
        return no_gen("context_does_not_support_query")

    payload = _build_generation_payload(retrieved_context, active_topic_label, active_focus, query)

    try:
        generated = model.with_structured_output(GeneratedPracticeTask).invoke([
            ("system", GENERATE_PRACTICE_TASK_PROMPT),
            ("human", json_block(payload)),
        ]).model_dump()
    except Exception as exc:
        return no_gen("error", {"error": str(exc), "status": "error"})

    if not generated.get("is_supported") or not str(generated.get("task_text") or "").strip():
        return no_gen("unsupported_context", {"status": "unsupported_context"})

    task = _build_generated_task(
        generated,
        topic_label=active_topic_label,
        focus=active_focus,
        topic_id=context_topic_id(retrieved_context),
        context_items=retrieved_context,
    )
    public_task = task_store.save_generated_task(task)
    task_id     = public_task.get("task_id") or public_task.get("id")

    return task_result(
        task=public_task,
        task_id=task_id,
        task_topic_id=task_topic(public_task),
        retrieved=retrieved_context,
        internal=task_store.get_internal_task_context(str(task_id)),
        active_topic_label=active_topic_label,
        active_focus=public_task.get("focus") or active_focus,
        debug={
            **debug,
            "generated_task": {
                "status": "generated_from_course_context",
                "task_id": task_id,
                "source_context_ids": public_task.get("source_context_ids", []),
            },
        },
    )


def _build_generation_payload(
    retrieved_context: list[dict[str, Any]],
    active_topic_label: str | None,
    active_focus: str | None,
    query: str,
) -> dict[str, Any]:
    return {
        "topic_label": active_topic_label,
        "focus":       active_focus,
        "query":       query,
        "retrieved_context": [
            {
                "id":       context_id(item),
                "title":    context_title(item),
                "topic_id": item.get("topic_id") or (item.get("metadata") or {}).get("topic_id"),
                "text":     str(item.get("text") or "")[:900],
            }
            for item in retrieved_context[:4]
        ],
    }


def _build_generated_task(
    task: dict[str, Any],
    *,
    topic_label: str | None,
    focus: str | None,
    topic_id: str | None,
    context_items: list[dict[str, Any]],
) -> dict[str, Any]:
    task = dict(task)
    task["generated"]  = True
    task["source"]     = "generated_from_course_context"
    task["topic_label"] = task.get("topic_label") or topic_label
    task["focus"]      = task.get("focus") or focus or topic_label or "Uebung"
    task["topic_id"]   = task.get("topic_id") or topic_id
    task["target_concepts"] = [
        str(i) for i in (task.get("target_concepts") or [task["focus"]]) if str(i).strip()
    ]
    task["source_context_ids"] = [
        i for i in (task.get("source_context_ids") or [context_id(c) for c in context_items])
        if str(i).strip()
    ]
    if not task.get("task_id"):
        task["task_id"] = (
            f"generated_{slug(join_query(topic_label, focus, task.get('title')))}_{uuid4().hex[:8]}"
        )
    return task
