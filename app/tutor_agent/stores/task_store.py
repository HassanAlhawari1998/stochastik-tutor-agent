from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from ..utils.json_utils import as_list, load_json, write_json
from ..context.context_utils import _TOKEN_RE as _WORD_RE, _TASK_NAV_STOPWORDS as _STOPWORDS

SOLUTION_KEY = "solutions"

# Gewichtung für die Scoring-Felder
_SCORE_FIELDS = (
    ("topic_id",    5, lambda t: f"{t.get('topic_id','')} {t.get('topic','')}"),
    ("concepts",    4, lambda t: " ".join(str(x) for x in as_list(t.get("target_concepts")))),
    ("title",       3, lambda t: str(t.get("title", ""))),
    ("body",        1, lambda t: " ".join(str(t.get(k,"")) for k in ("task_text","text","problem_text"))),
)


def _query_terms(query: str | None) -> set[str]:
    if not query:
        return set()
    normalized = query.lower().replace("_", " ")
    return {t for t in _WORD_RE.findall(normalized) if len(t) >= 2 and t not in _STOPWORDS}


def _task_id(task: dict[str, Any]) -> str:
    return str(task.get("task_id") or task.get("id") or "")

def _topic_id(task: dict[str, Any]) -> str:
    return str(task.get("topic_id") or task.get("topic") or "")


class TaskStore:
    def __init__(
        self,
        task_context_dir: str | Path | None = None,
        generated_tasks_path: str | Path | None = None,
        tasks_path: str | Path | None = None,  # optional
    ):
        self.task_context_dir = Path(task_context_dir) if task_context_dir else None
        self.generated_tasks_path = Path(generated_tasks_path) if generated_tasks_path else None
        self.tasks_path = Path(tasks_path) if tasks_path else None
        self._tasks: list[dict[str, Any]] | None = None
        self._task_contexts: dict[str, dict[str, Any]] | None = None


    def load_tasks(self) -> list[dict[str, Any]]:
        if self._tasks is not None:
            return self._tasks

        raw = []
        if self.tasks_path and self.tasks_path.exists():
            raw.extend(self._tasks_from_payload(load_json(self.tasks_path)))
        if self.task_context_dir and self.task_context_dir.exists():
            for path in sorted(self.task_context_dir.glob("*.json")):
                raw.extend(self._tasks_from_payload(load_json(path)))
        if self.generated_tasks_path and self.generated_tasks_path.exists():
            raw.extend(self._tasks_from_payload(load_json(self.generated_tasks_path), source=self.generated_tasks_path.name))

        seen: set[str] = set()
        tasks = []
        for task in raw:
            tid = _task_id(task)
            if tid and tid in seen:
                continue
            if tid:
                seen.add(tid)
            tasks.append(self._public_task(task))

        self._tasks = tasks
        return tasks

    def load_task_contexts(self) -> dict[str, dict[str, Any]]:
        if self._task_contexts is not None:
            return self._task_contexts

        contexts: dict[str, dict[str, Any]] = {}
        if self.task_context_dir and self.task_context_dir.exists():
            for path in sorted(self.task_context_dir.glob("*.json")):
                for task in self._tasks_from_payload(load_json(path), source=path.name):
                    tid = _task_id(task)
                    if tid and tid not in contexts:
                        contexts[tid] = self._internal_task_context(task)
        if self.generated_tasks_path and self.generated_tasks_path.exists():
            for task in self._tasks_from_payload(load_json(self.generated_tasks_path), source=self.generated_tasks_path.name):
                tid = _task_id(task)
                if tid and tid not in contexts:
                    contexts[tid] = self._internal_task_context(task)

        self._task_contexts = contexts
        return contexts

    def save_generated_task(self, task: dict[str, Any]) -> dict[str, Any]:
        if self.generated_tasks_path is None:
            return self._public_task(task)

        task = dict(task)
        task["generated"] = True
        task["source"] = task.get("source") or "generated_from_course_context"
        task_id = _task_id(task)
        if not task_id:
            raise ValueError("Generated task needs a task_id")

        payload: dict[str, Any] = {"source": "generated_practice_tasks", "tasks": []}
        if self.generated_tasks_path.exists():
            loaded = load_json(self.generated_tasks_path)
            if isinstance(loaded, dict):
                payload = {**payload, **loaded}
            elif isinstance(loaded, list):
                payload["tasks"] = loaded

        tasks = [item for item in payload.get("tasks", []) if isinstance(item, dict)]
        tasks = [item for item in tasks if _task_id(item) != task_id]
        tasks.append(task)
        payload["tasks"] = tasks
        write_json(self.generated_tasks_path, payload)

        self._tasks = None
        self._task_contexts = None
        return self._public_task(task)

    def get_task(self, task_id: str | None) -> dict[str, Any] | None:
        if not task_id:
            return None
        return next((t for t in self.load_tasks() if _task_id(t) == str(task_id)), None)

    def get_internal_task_context(self, task_id: str | None) -> dict[str, Any] | None:
        return self.load_task_contexts().get(str(task_id)) if task_id else None

    def find_task(
        self,
        topic_id: str | None = None,
        query: str | None = None,
        excluded_topics: list[str] | None = None,
        excluded_task_ids: list[str] | None = None,
        allow_random: bool = True,
    ) -> dict[str, Any] | None:
        tasks = self.load_tasks()
        if not tasks:
            return None

        # Eine ausdrücklich per ID genannte Aufgabe schlägt die Ausschlussliste.
        # Die Liste soll nur ungefragtes Wiederholen verhindern, keine gezielt
        # angeforderte Aufgabe blockieren.
        explicit = self._exact_id_match(tasks, query)
        if explicit is not None:
            return explicit

        excluded = {str(x) for x in (excluded_topics or []) if str(x).strip()}
        if excluded:
            tasks = [t for t in tasks if _topic_id(t) not in excluded]
        excluded_ids = {str(x) for x in (excluded_task_ids or []) if str(x).strip()}
        if excluded_ids:
            tasks = [t for t in tasks if _task_id(t) not in excluded_ids]
        if not tasks:
            return None

        if topic_id:
            filtered = [t for t in tasks if _topic_id(t) == str(topic_id)]
            if filtered:
                return self._best_task(filtered, query, allow_random=allow_random)

        return self._best_task(tasks, query, allow_random=allow_random)


    def _tasks_from_payload(self, data: Any, source: str | None = None) -> list[dict[str, Any]]:
        if isinstance(data, dict):
            raw, source = data.get("tasks", []), source or data.get("source")
        elif isinstance(data, list):
            raw = data
        else:
            return []

        tasks = []
        for task in (raw if isinstance(raw, list) else []):
            if not isinstance(task, dict):
                continue
            item = dict(task)
            if source and not item.get("source"):
                item["source"] = source
            tasks.append(item)
        return tasks

    def _public_task(self, task: dict[str, Any]) -> dict[str, Any]:
        public = {k: v for k, v in task.items() if k != SOLUTION_KEY}
        tid      = public.get("task_id") or public.get("id")
        topic_id = public.get("topic_id") or public.get("topic")
        text     = public.get("task_text") or public.get("text") or public.get("problem_text")
        public.update(
            task_id        = str(tid or ""),
            title          = str(public.get("title") or tid or "Aufgabe"),
            task_text      = str(text or ""),
            topic_id       = str(topic_id) if topic_id else None,
            target_concepts= [str(x) for x in as_list(public.get("target_concepts") or public.get("concept_ids"))],
        )
        return public

    def _internal_task_context(self, task: dict[str, Any]) -> dict[str, Any]:
        public    = self._public_task(task)
        solutions = [str(x) for x in as_list(task.get(SOLUTION_KEY)) if str(x).strip()]
        summary   = " ".join(solutions)[:900].strip() or None
        return {
            "task_id":                  public["task_id"],
            "title":                    public["title"],
            "topic_id":                 public["topic_id"],
            "target_concepts":          public["target_concepts"],
            "task_text":                public["task_text"],
            "expected_focus":           task.get("expected_focus") or public["title"],
            "solution_sketch":          solutions,
            "solution_sketch_summary":  summary,
            "typical_errors":           [str(x) for x in as_list(task.get("typical_errors"))],
            "next_step_hint":           task.get("next_step_hint"),
            "source":                   task.get("source"),
        }

    def _best_task(
        self,
        tasks: list[dict[str, Any]],
        query: str | None,
        allow_random: bool = True,
    ) -> dict[str, Any] | None:
        if not tasks:
            return None
        if not query:
            return random.choice(tasks) if allow_random else None

        task, score = self._best_task_with_score(tasks, query)
        return task if score > 0 else (random.choice(tasks) if allow_random else None)

    def _exact_id_match(
        self,
        tasks: list[dict[str, Any]],
        query: str | None,
    ) -> dict[str, Any] | None:
        # Exakter task_id-Match: ein Query-Term entspricht genau einer Aufgaben-ID.
        # Sonst gewinnt z.B. "4.1" gegen "A1" obwohl der Student "a1" meint.
        terms = _query_terms(query)
        if not terms:
            return None
        return next((t for t in tasks if _task_id(t).lower() in terms), None)

    def _best_task_with_score(
        self,
        tasks: list[dict[str, Any]],
        query: str | None,
    ) -> tuple[dict[str, Any] | None, int]:
        terms = _query_terms(query)
        if not tasks or not terms:
            return None, 0

        exact = self._exact_id_match(tasks, query)
        if exact is not None:
            return exact, 999

        def _score(task: dict[str, Any]) -> int:
            return sum(
                weight
                for _, weight, get_text in _SCORE_FIELDS
                for term in terms
                if term in _query_terms(get_text(task))
            )

        best = max(tasks, key=_score)
        return best, _score(best)
