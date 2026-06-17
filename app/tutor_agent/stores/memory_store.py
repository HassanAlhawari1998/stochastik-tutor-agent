from __future__ import annotations
import json, sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from ..models import (
    AssessmentStatus, ObservationKind, TutorOutcome,
    as_assessment_status, as_observation_kind, as_plan_mode,
)
from ..learner import estimate_support_need, update_knowledge_score
from ..utils.time_utils import utc_now

CORRECT_STATUSES = {AssessmentStatus.CORRECT, AssessmentStatus.MOSTLY_CORRECT}
FAILED_STATUSES  = {AssessmentStatus.INCORRECT, AssessmentStatus.PARTIALLY_CORRECT}

DEFAULT_TOPIC: dict[str, Any] = {
    "attempts": 0, "correct_attempts": 0, "score_sum": 0.0,
    "bayes_score": None, "recency_score": None, "confidence": 0.0,
    "knowledge_score": None, "support_need": "medium",
    "estimated_level": "unknown", "current_help_level": 0,
    "known_misconceptions": [], "last_status": None,
    "last_seen": None, "updated_at": None,
}

_OUTCOME_MAP = {**{s: TutorOutcome.WORKED for s in CORRECT_STATUSES}, **{s: TutorOutcome.NOT_WORKED for s in FAILED_STATUSES}}
_TURN_COLS   = [
    ("task_id","task_id"), ("topic_id","topic"), ("student","student"),
    ("status","status"), ("error","error"), ("mode","mode"), ("focus","focus"),
    ("avoid","avoid"), ("answer_summary","answer_summary"), ("outcome","outcome"),
    ("turn_meta_json","meta"), ("created_at","created_at"),
]
_SCHEMA = """
    CREATE TABLE IF NOT EXISTS learner_topics (
        learner_id TEXT, topic_id TEXT, attempts INTEGER, correct_attempts INTEGER,
        score_sum REAL, bayes_score REAL, recency_score REAL, confidence REAL,
        knowledge_score REAL, support_need TEXT, estimated_level TEXT,
        current_help_level INTEGER, known_misconceptions_json TEXT, last_status TEXT,
        last_seen TEXT, updated_at TEXT, PRIMARY KEY (learner_id, topic_id)
    );
    CREATE TABLE IF NOT EXISTS turns (
        id INTEGER PRIMARY KEY AUTOINCREMENT, learner_id TEXT, task_id TEXT,
        topic_id TEXT, student TEXT, status TEXT, error TEXT, mode TEXT, focus TEXT,
        avoid TEXT, answer_summary TEXT, outcome TEXT, turn_meta_json TEXT, created_at TEXT
    );
    CREATE TABLE IF NOT EXISTS task_memory (
        learner_id TEXT, task_id TEXT, topic_id TEXT, open_focus TEXT,
        completed_focuses_json TEXT, failed_explanations_json TEXT,
        successful_explanations_json TEXT, last_tutor_question TEXT, updated_at TEXT,
        PRIMARY KEY (learner_id, task_id)
    );
    CREATE TABLE IF NOT EXISTS teaching_memory (
        learner_id TEXT PRIMARY KEY, failed_explanations_json TEXT,
        successful_explanations_json TEXT, updated_at TEXT
    );
"""

def _jloads(v) -> list[str]:
    d = json.loads(v) if v else []
    return [str(i) for i in d] if isinstance(d, list) else []

def _jdumps(items) -> str:
    return json.dumps(items, ensure_ascii=False)

def _jdict(v) -> dict:
    d = json.loads(v) if v else {}
    return d if isinstance(d, dict) else {}

def _clean_meta_value(v, fb: str = "unknown") -> str:
    return str(v or "").strip() or fb

def assessment_outcome(s):
    return _OUTCOME_MAP.get(s, TutorOutcome.NOT_EVALUABLE)

def _append_unique(items: list, value, limit: int) -> list:
    if not value:
        return items
    return (items + [value] if not items or items[-1] != value else items)[-limit:]


class MemoryStore:
    def __init__(self, sqlite_path: str | Path = "data/memory/memory.sqlite"):
        p = Path(sqlite_path)
        self.sqlite_path = p if p.suffix else p / "memory.sqlite"
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
            self._ensure_schema(conn)
            conn.commit()

    def _ensure_schema(self, conn) -> None:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(turns)").fetchall()}
        if "turn_meta_json" not in cols:
            conn.execute("ALTER TABLE turns ADD COLUMN turn_meta_json TEXT")

    @contextmanager
    def _conn(self):
        with closing(sqlite3.connect(self.sqlite_path)) as conn:
            conn.row_factory = sqlite3.Row
            yield conn


    def record_turn(self, state: dict[str, Any]) -> dict[str, Any]:
        learner_id = state.get("learner_id") or "local_user"
        task       = state.get("task") or {}
        task_id    = state.get("active_task_id") or task.get("task_id") or task.get("id") or "global"
        topic_id   = state.get("active_topic_id") or task.get("topic_id") or task.get("topic") or "unknown"
        assessment = state.get("assessment") or {}
        obs        = state.get("observation") or {}
        plan       = state.get("plan") or {}
        status     = as_assessment_status(assessment.get("status"))
        obs_kind   = as_observation_kind(obs.get("kind"))
        mode       = as_plan_mode(plan.get("mode"))
        answer     = str(state.get("answer") or "")[:300]
        now        = utc_now()

        with self._conn() as conn:
            with conn:
                conn.execute(
                    "INSERT INTO turns (learner_id,task_id,topic_id,student,status,error,mode,"
                    "focus,avoid,answer_summary,outcome,turn_meta_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (learner_id, task_id, topic_id, str(state.get("user_input") or "")[:300],
                     status.value if status else assessment.get("status"), assessment.get("detected_error"),
                     mode.value if mode else plan.get("mode"), plan.get("focus"), plan.get("avoid"),
                     answer, assessment_outcome(status).value,
                     json.dumps(self._turn_meta(state), ensure_ascii=False), now),
                )
                self._update_learner_topic(conn, learner_id, topic_id, status,
                    assessment.get("detected_error"),
                    int(state.get("repeated_error_count") or 0),
                    int(state.get("help_level") or 0), now)
                self._update_task_memory(conn, learner_id, task_id, topic_id,
                    status, obs_kind, plan.get("focus"), answer, now)
                self._update_teaching_memory(conn, learner_id, status, obs_kind, plan.get("focus"), now)
                self._prune_old_turns(conn, learner_id, task_id)

        memory = self.get_plan_memory(learner_id, task_id)
        return {
            "learner_profile":  self.get_learner_profile(learner_id),
            "task_summary":     memory["task_summary"],    "task_memory":     memory["task_memory"],
            "recent_turns":     memory["recent_turns"],    "last_tutor_move": (memory["recent_turns"] or [None])[-1],
            "teaching_memory":  memory["teaching_memory"], "teaching_pattern":memory["teaching_pattern"],
            "full_turn_count":  memory["full_turn_count"],
        }

    def get_learner_profile(self, learner_id: str = "local_user") -> dict[str, Any]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM learner_topics WHERE learner_id=?", (learner_id,)).fetchall()
        return {"learner_id": learner_id,
                "updated_at": max((r["updated_at"] or "" for r in rows), default=None),
                "topics": {r["topic_id"]: self._topic_from_row(r) for r in rows}}

    def get_plan_memory(self, learner_id: str, task_id: str | None) -> dict[str, Any]:
        task_id = task_id or "global"
        mem, turns = self._task_memory(learner_id, task_id), self._recent_turns(learner_id, task_id, 8)
        return {"task_summary": self._task_summary(task_id, mem), "task_memory": mem,
                "recent_turns": turns, "teaching_memory": self._teaching_memory(learner_id),
                "teaching_pattern": self._teaching_pattern(turns, mem.get("open_focus")),
                "full_turn_count": self._turn_count(learner_id, task_id)}

    def get_act_memory(self, learner_id: str, task_id: str | None) -> dict[str, Any]:
        task_id = task_id or "global"
        mem, turns = self._task_memory(learner_id, task_id), self._recent_turns(learner_id, task_id, 4)
        return {"task_summary": self._task_summary(task_id, mem),
                "last_tutor_move": (turns or [None])[-1], "recent_turns": turns, "task_memory": mem,
                "teaching_pattern": self._teaching_pattern(turns, mem.get("open_focus")),
                "full_turn_count": self._turn_count(learner_id, task_id)}

    def recent_task_refs(self, learner_id: str = "local_user", limit: int = 10) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        seen: set[str] = set()
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT task_id,topic_id,student,focus,answer_summary,turn_meta_json,created_at "
                "FROM turns WHERE learner_id=? AND task_id IS NOT NULL AND task_id!='global' "
                "ORDER BY id DESC LIMIT ?",
                (learner_id, max(limit * 5, limit)),
            ).fetchall()
        for row in rows:
            task_id = str(row["task_id"] or "")
            if not task_id or task_id in seen:
                continue
            seen.add(task_id)
            meta = _jdict(row["turn_meta_json"])
            refs.append({
                "task_id": task_id,
                "topic_id": row["topic_id"],
                "student": row["student"],
                "focus": row["focus"],
                "answer_summary": row["answer_summary"],
                "active_topic_label": meta.get("active_topic_label"),
                "active_focus": meta.get("active_focus"),
                "created_at": row["created_at"],
            })
            if len(refs) >= limit:
                break
        return refs


    def _update_learner_topic(self, conn, learner_id, topic_id, status, error, repeated_error_count, help_level, now) -> None:
        topic = self._topic_from_row(conn.execute(
            "SELECT * FROM learner_topics WHERE learner_id=? AND topic_id=?", (learner_id, topic_id)
        ).fetchone())
        if status and status is not AssessmentStatus.NOT_APPLICABLE:
            topic["attempts"] += 1
            topic["correct_attempts"] += int(status in CORRECT_STATUSES)
            topic["last_status"] = status.value
            update_knowledge_score(topic, status.value, repeated_error_count, help_level)
        if error and error not in topic["known_misconceptions"]:
            topic["known_misconceptions"].append(error)
        topic["current_help_level"] = help_level
        topic["support_need"] = estimate_support_need(
            knowledge_score=topic.get("knowledge_score"), confidence=float(topic.get("confidence") or 0),
            current_help_level=help_level, repeated_error_count=repeated_error_count)
        topic["last_seen"] = topic["updated_at"] = now
        conn.execute(
            "INSERT OR REPLACE INTO learner_topics (learner_id,topic_id,attempts,correct_attempts,score_sum,"
            "bayes_score,recency_score,confidence,knowledge_score,support_need,estimated_level,"
            "current_help_level,known_misconceptions_json,last_status,last_seen,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (learner_id, topic_id, topic["attempts"], topic["correct_attempts"], topic["score_sum"],
             topic["bayes_score"], topic["recency_score"], topic["confidence"], topic["knowledge_score"],
             topic["support_need"], topic["estimated_level"], topic["current_help_level"],
             _jdumps(topic["known_misconceptions"]), topic["last_status"], topic["last_seen"], topic["updated_at"]),
        )

    def _update_task_memory(self, conn, learner_id, task_id, topic_id, status, obs_kind, focus, answer, now) -> None:
        mem  = self._task_memory(learner_id, task_id, conn)
        done, fail, succ, of = mem["completed_focuses"], mem["failed_explanations"], mem["successful_explanations"], mem["open_focus"]
        if status in CORRECT_STATUSES:
            done, succ, of = _append_unique(done, focus, 30), _append_unique(succ, focus, 15), focus or of
        elif status in FAILED_STATUSES or (status is AssessmentStatus.NO_ATTEMPT and obs_kind is ObservationKind.STUCK_REQUEST):
            fail, of = _append_unique(fail, focus, 15), focus or of
        elif status is AssessmentStatus.NOT_APPLICABLE and focus:
            of = focus
        conn.execute(
            "INSERT OR REPLACE INTO task_memory (learner_id,task_id,topic_id,open_focus,completed_focuses_json,"
            "failed_explanations_json,successful_explanations_json,last_tutor_question,updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (learner_id, task_id, topic_id, of, _jdumps(done), _jdumps(fail), _jdumps(succ),
             answer or mem["last_tutor_question"], now),
        )

    def _update_teaching_memory(self, conn, learner_id, status, obs_kind, focus, now) -> None:
        mem  = self._teaching_memory(learner_id, conn)
        fail = _append_unique(mem["failed_explanations"], focus, 15) if (
            status in FAILED_STATUSES or (status is AssessmentStatus.NO_ATTEMPT and obs_kind is ObservationKind.STUCK_REQUEST)
        ) else mem["failed_explanations"]
        succ = _append_unique(mem["successful_explanations"], focus, 15) if status in CORRECT_STATUSES else mem["successful_explanations"]
        conn.execute(
            "INSERT OR REPLACE INTO teaching_memory (learner_id,failed_explanations_json,successful_explanations_json,updated_at) VALUES (?,?,?,?)",
            (learner_id, _jdumps(fail), _jdumps(succ), now))

    def _prune_old_turns(self, conn, learner_id, task_id, keep=100) -> None:
        conn.execute("DELETE FROM turns WHERE learner_id=? AND task_id=? AND id NOT IN "
                     "(SELECT id FROM turns WHERE learner_id=? AND task_id=? ORDER BY id DESC LIMIT ?)",
                     (learner_id, task_id, learner_id, task_id, keep))


    def _recent_turns(self, learner_id, task_id, limit) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT task_id,topic_id,student,status,error,mode,focus,avoid,"
                "answer_summary,outcome,turn_meta_json,created_at FROM turns "
                "WHERE learner_id=? AND task_id=? ORDER BY id DESC LIMIT ?",
                (learner_id, task_id, limit),
            ).fetchall()
        return [{k: (_jdict(row[col]) if col == "turn_meta_json" else row[col])
                 for col, k in _TURN_COLS} for row in reversed(rows)]

    def _turn_count(self, learner_id, task_id) -> int:
        with self._conn() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM turns WHERE learner_id=? AND task_id=?",
                                    (learner_id, task_id)).fetchone()[0] or 0)

    def _topic_from_row(self, row) -> dict[str, Any]:
        if row is None:
            return {**DEFAULT_TOPIC, "known_misconceptions": []}
        return {**DEFAULT_TOPIC,
                "attempts": int(row["attempts"] or 0), "correct_attempts": int(row["correct_attempts"] or 0),
                "score_sum": float(row["score_sum"] or 0), "bayes_score": row["bayes_score"],
                "recency_score": row["recency_score"], "confidence": float(row["confidence"] or 0),
                "knowledge_score": row["knowledge_score"], "support_need": row["support_need"] or "medium",
                "estimated_level": row["estimated_level"] or "unknown",
                "current_help_level": int(row["current_help_level"] or 0),
                "known_misconceptions": _jloads(row["known_misconceptions_json"]),
                "last_status": row["last_status"], "last_seen": row["last_seen"], "updated_at": row["updated_at"]}

    def _task_memory(self, learner_id, task_id, conn=None) -> dict[str, Any]:
        if conn is not None:
            row = conn.execute("SELECT * FROM task_memory WHERE learner_id=? AND task_id=?", (learner_id, task_id)).fetchone()
        else:
            with self._conn() as c:
                row = c.execute("SELECT * FROM task_memory WHERE learner_id=? AND task_id=?", (learner_id, task_id)).fetchone()
        return ({"task_id": task_id, "topic_id": None, "open_focus": None, "completed_focuses": [],
                 "failed_explanations": [], "successful_explanations": [], "last_tutor_question": None}
                if row is None else
                {"task_id": row["task_id"], "topic_id": row["topic_id"], "open_focus": row["open_focus"],
                 "completed_focuses": _jloads(row["completed_focuses_json"]),
                 "failed_explanations": _jloads(row["failed_explanations_json"]),
                 "successful_explanations": _jloads(row["successful_explanations_json"]),
                 "last_tutor_question": row["last_tutor_question"]})

    def _teaching_memory(self, learner_id, conn=None) -> dict[str, list[str]]:
        sql = "SELECT failed_explanations_json,successful_explanations_json FROM teaching_memory WHERE learner_id=?"
        if conn is not None:
            row = conn.execute(sql, (learner_id,)).fetchone()
        else:
            with self._conn() as c:
                row = c.execute(sql, (learner_id,)).fetchone()
        return ({"failed_explanations": [], "successful_explanations": []} if row is None else
                {"failed_explanations": _jloads(row["failed_explanations_json"]),
                 "successful_explanations": _jloads(row["successful_explanations_json"])})

    def _move_signature(self, turn: dict) -> dict[str, str]:
        meta = turn.get("meta") if isinstance(turn.get("meta"), dict) else {}
        return {"teaching_move": _clean_meta_value(meta.get("teaching_move") or turn.get("mode")),
                "representation": _clean_meta_value(meta.get("representation")),
                "granularity": _clean_meta_value(meta.get("granularity")),
                "response_shape": _clean_meta_value(meta.get("response_shape")),
                "strategy": _clean_meta_value(meta.get("strategy"), "")}

    def _teaching_pattern(self, turns: list[dict[str, Any]], current_focus: str | None) -> dict[str, Any]:
        reactions: dict = {}
        focus = current_focus or (turns[-1].get("focus") if turns else None)
        for prev, cur in zip(turns, turns[1:]):
            meta = cur.get("meta") if isinstance(cur.get("meta"), dict) else {}
            rxn  = meta.get("feedback_on_last_move")
            if rxn not in {"helpful", "not_helpful"}:
                continue
            sig  = self._move_signature(prev)
            prev_focus = prev.get("focus")
            key  = (prev_focus, sig["teaching_move"], sig["representation"], sig["granularity"], rxn)
            item = reactions.setdefault(key, {**sig, "focus": prev_focus, "student_reaction": rxn, "count": 0,
                                              "last_student_feedback": cur.get("student")})
            item["count"] += 1
            item["last_student_feedback"] = cur.get("student")
        vs = sorted(reactions.values(), key=lambda v: (v["student_reaction"] != "not_helpful", -v["count"]))
        return {"current_focus": focus,
                "current_focus_not_helpful": [v for v in vs if v["student_reaction"] == "not_helpful" and v.get("focus") == focus],
                "current_focus_helpful":     [v for v in vs if v["student_reaction"] == "helpful" and v.get("focus") == focus],
                "recent_not_helpful": [v for v in vs if v["student_reaction"] == "not_helpful"],
                "recent_helpful":     [v for v in vs if v["student_reaction"] == "helpful"],
                "last_move_pending_feedback": self._move_signature(turns[-1]) if turns else None,
                "interpretation_note": "student_reaction bewertet den vorherigen Tutor-Move anhand der naechsten Studierendenreaktion."}

    def _turn_meta(self, state: dict) -> dict[str, Any]:
        o, a, p = state.get("observation") or {}, state.get("assessment") or {}, state.get("plan") or {}
        return {"active_topic_label": state.get("active_topic_label"), "active_focus": state.get("active_focus"),
                "turn_relation": o.get("turn_relation"), "focus_hint": o.get("focus_hint"),
                "requested_help_type": o.get("requested_help_type"), "feedback_on_last_move": o.get("feedback_on_last_move"),
                "student_state": o.get("student_state"), "inferred_depth_need": o.get("inferred_depth_need"),
                "valid_parts": a.get("valid_parts") or [], "missing_parts": a.get("missing_parts") or [],
                "solution_alignment": a.get("solution_alignment"), "next_step_hint": a.get("next_step_hint"),
                "repeated_error": bool(a.get("repeated_error")), "repeated_error_detail": a.get("repeated_error_detail"),
                "teaching_move": p.get("teaching_move"), "representation": p.get("representation"),
                "granularity": p.get("granularity"), "strategy": p.get("strategy"),
                "response_shape": p.get("response_shape"), "guidance_level": p.get("guidance_level")}

    def _task_summary(self, task_id, memory) -> str:
        parts = [f"Aktive Aufgabe {task_id}."]
        if f := memory["open_focus"]:        parts.append(f"Offener Fokus: {f}.")
        if c := memory["completed_focuses"]: parts.append(f"Bereits korrekt: {'; '.join(c[-5:])}.")
        if e := memory["failed_explanations"]:
            parts.append(f"Schwierigkeiten: {'; '.join(e[-5:])}.")
            parts.append("Nicht dieselbe Erklaerform wiederholen; Thema nicht deshalb wechseln.")
        return " ".join(parts)
