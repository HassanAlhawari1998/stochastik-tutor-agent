from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


BASELINE_SYSTEM_PROMPT = """Du bist ein KI-Tutor fuer ein universitaeres Stochastik-Modul.
Antworte fachlich korrekt, knapp und lernfoerderlich.
Korrigiere Fehlannahmen behutsam, aber klar.
Gib nicht sofort die vollstaendige Loesung preis.
Leite die lernende Person mit kleinen Hinweisen, Rueckfragen oder einem begrenzten Zwischenschritt an.
Bleibe beim gegebenen Aufgabenkontext."""


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def config_value(name: str, default: str | None = None) -> str | None:
    return os.getenv(name) or read_env_file(PROJECT_ROOT / ".env").get(name) or default


def call_openai_chat(messages: list[tuple[str, str]]) -> str:
    api_key = config_value("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY fehlt in Umgebung oder .env.")

    role_map = {
        "human": "user",
        "ai": "assistant",
    }
    payload = {
        "model": config_value("OPENAI_MODEL", "gpt-4o"),
        "temperature": float(config_value("OPENAI_TEMPERATURE", "0.2") or 0.2),
        "messages": [
            {"role": role_map.get(role, role), "content": content}
            for role, content in messages
        ],
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI request failed with HTTP {exc.code}: {body}") from exc
    return data["choices"][0]["message"]["content"]


def load_task_store():
    from app.config import get_config
    from app.tutor_agent.stores import TaskStore

    cfg = get_config()
    return TaskStore(
        task_context_dir=cfg.data_dir / "solutions_sketches",
        generated_tasks_path=cfg.data_dir / "task" / "generated_practice_tasks.json",
    )


def load_retrieval_store():
    from app.config import get_config
    from app.tutor_agent.stores import RetrievalStore

    cfg = get_config()
    return RetrievalStore(
        context_dir=cfg.data_dir / "concepts",
        chroma_dir=cfg.chroma_dir,
        collection_name=cfg.chroma_collection_name,
        embedding_model=cfg.openai_embedding_model,
        api_key=cfg.openai_api_key,
    )


def task_context_text(task: dict[str, Any] | None) -> str:
    if not task:
        return "Keine Aufgabe aktiviert."
    title = task.get("title") or task.get("task_id") or "Aufgabe"
    task_id = task.get("task_id") or task.get("id") or ""
    text = task.get("task_text") or task.get("text") or ""
    return f"Aufgabe {task_id}: {title}\n{text}".strip()


def retrieval_query(task: dict[str, Any] | None, focus: str | None, student_input: str) -> str:
    parts = []
    if task:
        parts.extend([
            task.get("topic_id"),
            task.get("title"),
            task.get("task_text"),
        ])
    parts.extend([focus, student_input])
    return " ".join(str(part) for part in parts if part).strip()


def format_retrieved_context(items: list[dict[str, Any]], max_chars_per_item: int = 700) -> str:
    if not items:
        return "Kein zusaetzlicher Kurskontext gefunden."

    chunks = []
    for index, item in enumerate(items, start=1):
        metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        title = item.get("title") or metadata.get("title") or item.get("id") or f"Chunk {index}"
        source = item.get("source") or metadata.get("source") or metadata.get("_source") or "course_context"
        text = str(item.get("text") or "").strip()[:max_chars_per_item]
        chunks.append(f"[{index}] {title} ({source})\n{text}")
    return "\n\n".join(chunks)


def compact_retrieval_log(items: list[dict[str, Any]], max_chars_per_item: int = 300) -> list[dict[str, Any]]:
    compacted = []
    for item in items:
        metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        compacted.append({
            "id": item.get("id") or metadata.get("id"),
            "title": item.get("title") or metadata.get("title"),
            "topic_id": item.get("topic_id") or metadata.get("topic_id"),
            "source": item.get("source") or metadata.get("source") or metadata.get("_source"),
            "text": str(item.get("text") or "").strip()[:max_chars_per_item],
        })
    return compacted


def baseline_system_prompt(retrieved_context: str) -> str:
    return (
        f"{BASELINE_SYSTEM_PROMPT}\n\n"
        "Nutze den folgenden Kurskontext, wenn er zur Eingabe passt. "
        "Wenn der Kurskontext nicht passt, antworte vorsichtig aus dem Aufgabenkontext.\n\n"
        f"KURS-KONTEXT:\n{retrieved_context}"
    )


def baseline_user_message(task: dict[str, Any] | None, student_input: str) -> str:
    return (
        f"{task_context_text(task)}\n\n"
        f"Studentische Eingabe:\n{student_input}"
    ).strip()


def student_message(student_input: str) -> str:
    return f"Studentische Eingabe:\n{student_input}"


def baseline_messages(
    *,
    task: dict[str, Any] | None,
    student_input: str,
    retrieved_context: str,
    chat_history: list[tuple[str, str]] | None = None,
    include_task_context: bool = True,
) -> list[tuple[str, str]]:
    messages: list[tuple[str, str]] = [("system", baseline_system_prompt(retrieved_context))]
    messages.extend(chat_history or [])
    user_message = (
        baseline_user_message(task, student_input)
        if include_task_context
        else student_message(student_input)
    )
    messages.append(("human", user_message))
    return messages


def output_path(system: str, suite: str, output: str | None) -> Path:
    if output:
        return Path(output)
    return PROJECT_ROOT / "experiments" / f"{system}_eval" / f"{system}_{suite}_raw.jsonl"


def selected_items(items: list[Any], limit: int | None) -> list[Any]:
    return items if limit is None else items[:limit]


def validate_single(scenarios: list[dict[str, Any]]) -> list[str]:
    errors = []
    for item in scenarios:
        if not item.get("id"):
            errors.append("Szenario ohne id")
        if not item.get("student_input"):
            errors.append(f"{item.get('id', '<ohne id>')}: student_input fehlt")
    return errors


def validate_use_cases(use_cases: list[dict[str, Any]], task_store) -> list[str]:
    errors = []
    for case in use_cases:
        cid = case.get("id", "<ohne id>")
        if not case.get("task_id"):
            errors.append(f"{cid}: task_id fehlt")
        elif not task_store.get_task(case.get("task_id")):
            errors.append(f"{cid}: task_id {case.get('task_id')} nicht im TaskStore gefunden")
        turns = case.get("turns") or []
        if not turns:
            errors.append(f"{cid}: turns fehlen")
        for idx, turn in enumerate(turns, start=1):
            if not turn.get("student_input"):
                errors.append(f"{cid}/Turn {idx}: student_input fehlt")
    return errors


def make_agent_model():
    from app.config import make_chat_model

    return make_chat_model()


def run_baseline_single(args: argparse.Namespace) -> list[dict[str, Any]]:
    scenarios = selected_items(read_json(PROJECT_ROOT / args.scenarios), args.limit)
    task_store = load_task_store()
    retrieval_store = load_retrieval_store()
    rows: list[dict[str, Any]] = []

    for item in scenarios:
        task = task_store.get_task(item.get("active_task_id"))
        query = retrieval_query(task, None, item["student_input"])
        retrieved = retrieval_store.search(
            query=query,
            topic_id=task.get("topic_id") if task else None,
            k=3,
        )
        messages = baseline_messages(
            task=task,
            student_input=item["student_input"],
            retrieved_context=format_retrieved_context(retrieved),
        )
        answer = call_openai_chat(messages)
        rows.append({
            "created_at": now_iso(),
            "system": "baseline",
            "suite": "single_rag",
            "scenario_id": item.get("id"),
            "task_id": item.get("active_task_id"),
            "topic_group": item.get("topic_group"),
            "student_input": item.get("student_input"),
            "answer": answer,
            "task_text": task.get("task_text") if task else None,
            "retrieval_query": query,
            "retrieved_context": compact_retrieval_log(retrieved),
        })
    return rows


def run_baseline_use_cases(args: argparse.Namespace) -> list[dict[str, Any]]:
    use_cases = selected_items(read_json(PROJECT_ROOT / args.use_cases), args.limit)
    task_store = load_task_store()
    retrieval_store = load_retrieval_store()
    rows: list[dict[str, Any]] = []

    for case in use_cases:
        task = task_store.get_task(case.get("task_id"))
        chat_history: list[tuple[str, str]] = []
        for turn in case.get("turns", []):
            query = retrieval_query(task, case.get("focus"), turn["student_input"])
            retrieved = retrieval_store.search(
                query=query,
                topic_id=task.get("topic_id") if task else None,
                k=3,
            )
            messages = baseline_messages(
                task=task,
                student_input=turn["student_input"],
                retrieved_context=format_retrieved_context(retrieved),
                chat_history=chat_history,
                include_task_context=not chat_history,
            )
            answer = call_openai_chat(messages)
            history_user_message = (
                baseline_user_message(task, turn["student_input"])
                if not chat_history
                else student_message(turn["student_input"])
            )
            chat_history.extend([
                ("human", history_user_message),
                ("assistant", answer),
            ])
            rows.append({
                "created_at": now_iso(),
                "system": "baseline",
                "suite": "use_cases_rag",
                "use_case_id": case.get("id"),
                "turn": turn.get("turn"),
                "task_id": case.get("task_id"),
                "topic": case.get("topic"),
                "focus": case.get("focus"),
                "persona": case.get("persona"),
                "student_input": turn.get("student_input"),
                "answer": answer,
                "task_text": task.get("task_text") if task else None,
                "retrieval_query": query,
                "retrieved_context": compact_retrieval_log(retrieved),
            })
    return rows


def initial_agent_state(task: dict[str, Any] | None, label: str | None, focus: str | None) -> dict[str, Any]:
    if not task:
        return {}
    return {
        "active_task_id": task.get("task_id"),
        "active_topic_id": task.get("topic_id"),
        "active_topic_label": label or task.get("topic_id"),
        "active_focus": focus,
    }


def run_agent_single(args: argparse.Namespace) -> list[dict[str, Any]]:
    from app.config import get_config
    from app.tutor_agent import TutorAgent

    cfg = get_config()
    scenarios = selected_items(read_json(PROJECT_ROOT / args.scenarios), args.limit)
    task_store = load_task_store()
    agent = TutorAgent(
        model=make_agent_model(),
        data_dir=cfg.data_dir,
        chroma_dir=cfg.chroma_dir,
        chroma_collection_name=cfg.chroma_collection_name,
    )
    rows: list[dict[str, Any]] = []

    for item in scenarios:
        task = task_store.get_task(item.get("active_task_id"))
        state = initial_agent_state(task, item.get("topic_group"), None)
        result = agent.run_turn(
            item["student_input"],
            state=state,
            learner_id=f"{args.learner_prefix}_{item.get('id')}",
        )
        rows.append({
            "created_at": now_iso(),
            "system": "agent",
            "suite": "single",
            "scenario_id": item.get("id"),
            "task_id": item.get("active_task_id"),
            "topic_group": item.get("topic_group"),
            "student_input": item.get("student_input"),
            "answer": result["answer"],
            "debug": result["debug"],
            "task_text": task.get("task_text") if task else None,
        })
    return rows


def run_agent_use_cases(args: argparse.Namespace) -> list[dict[str, Any]]:
    from app.config import get_config
    from app.tutor_agent import TutorAgent

    cfg = get_config()
    use_cases = selected_items(read_json(PROJECT_ROOT / args.use_cases), args.limit)
    task_store = load_task_store()
    agent = TutorAgent(
        model=make_agent_model(),
        data_dir=cfg.data_dir,
        chroma_dir=cfg.chroma_dir,
        chroma_collection_name=cfg.chroma_collection_name,
    )
    rows: list[dict[str, Any]] = []

    for case in use_cases:
        task = task_store.get_task(case.get("task_id"))
        state = initial_agent_state(task, case.get("active_topic_label"), case.get("focus"))
        learner_id = f"{args.learner_prefix}_{case.get('id')}"
        for turn in case.get("turns", []):
            result = agent.run_turn(turn["student_input"], state=state, learner_id=learner_id)
            state = result["state"]
            rows.append({
                "created_at": now_iso(),
                "system": "agent",
                "suite": "use_cases",
                "use_case_id": case.get("id"),
                "turn": turn.get("turn"),
                "task_id": case.get("task_id"),
                "topic": case.get("topic"),
                "focus": case.get("focus"),
                "persona": case.get("persona"),
                "student_input": turn.get("student_input"),
                "answer": result["answer"],
                "debug": result["debug"],
                "task_text": task.get("task_text") if task else None,
            })
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run agent/baseline comparison data.")
    parser.add_argument("--system", choices=["agent", "baseline"], required=True)
    parser.add_argument("--suite", choices=["single", "use_cases"], required=True)
    parser.add_argument("--scenarios", default="experiments/scenarios.json")
    parser.add_argument("--use-cases", default="experiments/use_cases.json")
    parser.add_argument("--output")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--learner-prefix", default="comparison")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--enable-agent-eval-log", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.enable_agent_eval_log:
        os.environ["EVAL_LOGGING"] = "0"

    task_store = load_task_store()
    if args.suite == "single":
        errors = validate_single(read_json(PROJECT_ROOT / args.scenarios))
    else:
        errors = validate_use_cases(read_json(PROJECT_ROOT / args.use_cases), task_store)

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)

    if args.dry_run:
        count = len(read_json(PROJECT_ROOT / (args.scenarios if args.suite == "single" else args.use_cases)))
        print(f"OK dry-run: {args.system}/{args.suite}, items={count}")
        return

    if args.system == "baseline" and args.suite == "single":
        rows = run_baseline_single(args)
    elif args.system == "baseline" and args.suite == "use_cases":
        rows = run_baseline_use_cases(args)
    elif args.system == "agent" and args.suite == "single":
        rows = run_agent_single(args)
    else:
        rows = run_agent_use_cases(args)

    path = output_path(args.system, args.suite, args.output)
    write_jsonl(path, rows)
    print(f"Wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
