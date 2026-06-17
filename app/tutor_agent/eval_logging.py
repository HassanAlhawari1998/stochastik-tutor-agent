from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        if isinstance(value, dict):
            return {str(k): _jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [_jsonable(v) for v in value]
        return str(value)


def append_eval_turn(
    *,
    path: str | Path | None,
    learner_id: str,
    student_input: str,
    answer: str,
    debug: dict[str, Any],
    state: dict[str, Any],
) -> None:
    if path is None:
        return

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    run_index = _line_count(target) + 1
    record = {
        "run_index": run_index,
        "scenario_id": f"S{run_index}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "learner_id": learner_id,
        "student_input": student_input,
        "answer": answer,
        "debug": debug,
        "state": {
            "active_task_id": state.get("active_task_id"),
            "active_topic_id": state.get("active_topic_id"),
            "active_topic_label": state.get("active_topic_label"),
            "active_focus": state.get("active_focus"),
            "help_level": state.get("help_level"),
            "repeated_error_count": state.get("repeated_error_count"),
            "last_error": state.get("last_error"),
            "misconceptions": state.get("misconceptions", []),
        },
    }
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(record), ensure_ascii=False) + "\n")
