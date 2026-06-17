from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import get_config
from app.tutor_agent.learner import build_learner_snapshot

from .eval_logging import append_eval_turn
from .graph import build_graph
from .stores import MemoryStore, RetrievalStore, TaskStore

_LEARNER_KEYS = (
    "topic_id", "attempts", "correct_attempts", "knowledge_score",
    "support_need", "confidence", "estimated_level",
    "known_misconceptions", "current_help_level", "repeated_error_count",
)


def _task_id(task: dict) -> Any:
    return task.get("task_id") or task.get("id")


def build_debug_trace(result: dict[str, Any]) -> dict[str, Any]:
    learner = build_learner_snapshot(
        learner_profile=result.get("learner_profile", {}),
        topic_id=result.get("active_topic_id"),
        fallback_help_level=result.get("help_level", 0),
        repeated_error_count=result.get("repeated_error_count", 0),
        fallback_misconceptions=result.get("misconceptions", []),
    )
    memory = result.get("memory") if isinstance(result.get("memory"), dict) else {}
    task_mem = memory.get("task_memory") if isinstance(memory.get("task_memory"), dict) else {}
    task = result.get("task") or {}

    return {
        "observation":       result.get("observation"),
        "route":             result.get("route"),
        "task": {
            "active_task_id":  result.get("active_task_id"),
            "active_topic_id": result.get("active_topic_id"),
            "task_id":         _task_id(task),
            "title":           task.get("title"),
            "topic_id":        task.get("topic_id") or task.get("topic"),
            "task_text":       str(task.get("task_text") or task.get("text") or "")[:500],
        },
        "dialog_anchor": {
            "active_topic_label": result.get("active_topic_label"),
            "active_focus":       result.get("active_focus"),
        },
        "task_search":       (result.get("debug") or {}).get("task_search"),
        "generated_task":    (result.get("debug") or {}).get("generated_task"),
        "context_query":     (result.get("debug") or {}).get("context_query"),
        "retrieved_context": [
            {k: item.get(k) or (item.get("metadata") or {}).get(k) for k in ("id", "title", "source", "topic_id")}
            for item in result.get("retrieved_context", [])
        ],
        "assessment":        result.get("assessment"),
        "plan":              result.get("plan"),
        "learner":           {k: learner.get(k, [] if k == "known_misconceptions" else None) for k in _LEARNER_KEYS},
        "safety":            {"answer_changed": result.get("safety_changed_answer", False)},
        "memory": {
            "learner_profile":         {k: learner.get(k) for k in _LEARNER_KEYS if k != "repeated_error_count"},
            "task_summary":            memory.get("task_summary"),
            "open_focus":              task_mem.get("open_focus"),
            "completed_focuses":       task_mem.get("completed_focuses", []),
            "failed_explanations":     task_mem.get("failed_explanations", []),
            "successful_explanations": task_mem.get("successful_explanations", []),
            "last_tutor_move":         memory.get("last_tutor_move"),
            "recent_turns":            memory.get("recent_turns", []),
            "full_turn_count":         memory.get("full_turn_count", 0),
            "teaching_memory":         memory.get("teaching_memory", {}),
            "teaching_pattern":        memory.get("teaching_pattern", {}),
        },
        "reflection": {
            "last_error":           result.get("last_error"),
            "repeated_error_count": result.get("repeated_error_count"),
            "misconceptions":       result.get("misconceptions", []),
        },
    }


class TutorAgent:
    def __init__(
        self,
        model,
        data_dir: str | Path = "data",
        chroma_dir: str | Path | None = None,
        chroma_collection_name: str | None = None,
    ):
        self.data_dir = Path(data_dir)
        cfg = get_config()
        self.eval_logging_enabled = cfg.eval_logging_enabled
        self.eval_log_path = cfg.eval_log_path

        self.task_store = TaskStore(
            task_context_dir=self.data_dir / "solutions_sketches",
            generated_tasks_path=self.data_dir / "task" / "generated_practice_tasks.json",
        )
        self.retrieval_store = RetrievalStore(
            context_dir=self.data_dir / "concepts",
            chroma_dir=chroma_dir or self.data_dir / "chroma",
            collection_name=chroma_collection_name or cfg.chroma_collection_name,
            embedding_model=cfg.openai_embedding_model,
            api_key=cfg.openai_api_key,
        )
        self.memory_store = MemoryStore(self.data_dir / "memory" / "memory.sqlite")
        self.app = build_graph(
            model=model,
            task_store=self.task_store,
            retrieval_store=self.retrieval_store,
            memory_store=self.memory_store,
        )

    def run_turn(
        self,
        user_input: str,
        state: dict[str, Any] | None = None,
        learner_id: str = "local_user",
    ) -> dict[str, Any]:
        initial = {
            **(state or {}),
            "user_input": user_input,
        }
        initial.setdefault("learner_id", learner_id)
        initial.setdefault("learner_profile", self.memory_store.get_learner_profile(learner_id))
        initial.setdefault("help_level", 0)
        initial.setdefault("repeated_error_count", 0)
        initial.setdefault("misconceptions", [])
        initial.setdefault("debug", {})

        result = self.app.invoke(initial)
        answer = result.get("answer", "")
        debug = build_debug_trace(result)
        if getattr(self, "eval_logging_enabled", False):
            append_eval_turn(
                path=getattr(self, "eval_log_path", None),
                learner_id=learner_id,
                student_input=user_input,
                answer=answer,
                debug=debug,
                state=result,
            )
        return {
            "answer": answer,
            "state":  result,
            "debug":  debug,
        }
