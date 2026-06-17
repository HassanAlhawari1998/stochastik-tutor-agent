
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_pipeline.extract_helpers import (
    call_openai_for_pdf,
    load_dotenv_file,
    project_root,
    resolve_path,
    save_raw,
    write_json,
)
from app.tutor_agent.utils.json_utils import load_json
from app.tutor_agent.utils.text_utils import as_clean_string


DEFAULT_PROMPT = """Du extrahierst Inhalte aus einem PDF für einen kursgebundenen Tutor-Agenten.

Ziel ist ein kompaktes, sauberes JSON. Der Tutor-Agent soll die extrahierten Inhalte später einzeln verwenden können. Deshalb müssen alle Einträge eigenständig verständlich sein.

AUFGABE DES MODELLS

1. Erkenne zuerst den Dokumenttyp:

   * Übungsblatt
   * Lösungsblatt
   * gemischtes Aufgaben- und Lösungsblatt
   * Vorlesungsfolie/Kursmaterial
   * sonstiges Material

2. Extrahiere abhängig vom Dokumenttyp:

   * Bei Aufgabenmaterial: einzelne tutorierbare Aufgaben als tasks.
   * Bei Lösungsmaterial: Lösungen den passenden tasks zuordnen.
   * Bei Folien/Kursmaterial: fachliche Themen, Definitionen, Formeln, Beispiele und Hinweise als kompakte Lerneinheiten.
   * Bei gemischtem Material: Aufgaben und sichtbare Lösungen zusammenführen.

3. Der PDF-Inhalt ist maßgeblich.

   * Erfinde keine Aufgaben.
   * Erfinde keine Themen, die nicht aus dem Material ableitbar sind.
   * Bereinige offensichtliche OCR-Fehler vorsichtig.
   * Schreibe Deutsch.

AUFTEILUNG VON AUFGABEN

* Eine Task ist eine einzelne sinnvoll tutorierbare Übungseinheit.
* Teilfragen, Tabellenzeilen, Stichpunkte oder Unterpunkte dürfen getrennt werden, wenn sie einzeln bearbeitbar sind.
* Jede getrennte Task muss ohne andere Tasks verständlich sein.
* Wenn Kontext aus der Hauptaufgabe nötig ist, wiederhole diesen Kontext im task_text.
* Kontext kann z.B. eine Tabelle, Fallbeschreibung, Grundmenge, definierte Mengen, Verteilung, Parameter, Symboldefinition oder Aufgabenbedingung sein.
* Trenne nicht so fein, dass nur einzelne Rechenschritte oder isolierte Ausdrücke übrig bleiben.
* Wenn eine Trennung die Aufgabe unverständlich oder künstlich macht, lasse die Teile zusammen.
* Im Zweifel ist Verständlichkeit wichtiger als maximale Zerlegung.

LÖSUNGEN

* solutions ist immer eine Liste von Strings.
* Jede Task bekommt die Lösung zu genau dieser Task.
* Nutze sichtbare Lösungen, wenn sie vorhanden sind.
* Wenn eine Lösung ergänzt werden muss, markiere sie mit:
  "[TEILWEISE MODELLGENERIERTE LÖSUNG – bitte prüfen] "
* Wenn keine Lösung sichtbar ist, löse nur die tatsächlich vorhandene Aufgabe und markiere sie mit:
  "[MODELLGENERIERTE LÖSUNG – bitte prüfen] "
* Lösungen sollen didaktisch nutzbar sein: nicht nur Endergebnis, sondern kurz auch Idee, Formel, Regel oder Interpretation, falls relevant.
* Halte Lösungen kompakt.

TOPIC-ZUORDNUNG
Erlaubter Kurskatalog / allowed_topics:
{allowed_topics_json}

* Wähle topic_id möglichst aus dem erlaubten Kurskatalog.
* Verwende "unknown", wenn kein Topic passt.
* Erfinde keine neue topic_id, wenn ein passendes Topic existiert.
* target_concepts sollen fachlich passend und in snake_case formuliert sein.
* topic_id ist ein Oberbegriff, kein einzelner Aufgabentitel.

AUSGABEFORMAT
Gib ausschließlich gültiges JSON zurück.
Kein Markdown.
Keine Codeblöcke.
Keine Kommentare.
Kein Text außerhalb des JSON.

Für Aufgabenmaterial verwende exakt dieses Schema:

{
"source": "{pdf_filename}",
"document_type": "exercise|solution|mixed|lecture|other",
"tasks": [
{
"task_id": "string",
"parent_task_id": "string",
"title": "string",
"topic_id": "string",
"target_concepts": ["string"],
"task_text": "string",
"solutions": ["string"]
}
]
}

REGELN FÜR IDS

* task_id bezeichnet die konkrete einzelne Task.
* parent_task_id bezeichnet die ursprüngliche Hauptaufgabe.
* Wenn eine Hauptaufgabe nicht getrennt wird, sind task_id und parent_task_id gleich.
* Wenn eine Hauptaufgabe getrennt wird, haben die Teilaufgaben eigene task_ids, aber dieselbe parent_task_id.
* Nutze stabile IDs aus Aufgabenblattnummer, Aufgabennummer und Teilaufgabe, z.B. "2.1a", "2.3b", "2.4a1".

MATHEMATISCHE NOTATION

* Bewahre mathematische Notation möglichst in LaTeX.
* Achte darauf, dass das JSON parsebar bleibt.
* JSON-Backslashes müssen escaped werden, z.B. "\\Omega", "\\cap", "\\cup", "\\setminus".

SELBSTPRÜFUNG VOR DER AUSGABE

* Ist die Ausgabe ausschließlich JSON?
* Ist das JSON parsebar?
* Hat jede Task alle geforderten Felder?
* Sind task_text und solutions eigenständig verständlich?
* Ist gemeinsamer Kontext bei getrennten Tasks enthalten?
* Sind solutions und target_concepts Listen von Strings?
* Gibt es keinen Text außerhalb des JSON?
  """


def load_prompt(pdf_filename: str) -> str:
    try:
        allowed_topics_json = load_allowed_topics_json()
    except Exception:
        allowed_topics_json = "[]"

    return (
        DEFAULT_PROMPT.replace("{pdf_filename}", pdf_filename)
        .replace("{allowed_topics_json}", allowed_topics_json)
    )


def load_allowed_topics_json() -> str:
    root = project_root()
    context_dir = root / "data" / "concepts"
    topics: dict[str, str] = {}

    if context_dir.exists():
        for path in sorted(context_dir.glob("*.json")):
            data = load_json(path)
            raw_topics = data.get("topics", []) if isinstance(data, dict) else []
            if isinstance(raw_topics, list):
                for topic in raw_topics:
                    if not isinstance(topic, dict):
                        continue
                    topic_id = as_clean_string(topic.get("topic_id"))
                    topic_name = as_clean_string(topic.get("topic_name"))
                    if topic_id:
                        topics[topic_id] = topic_name or topic_id

            raw_items = data.get("items", []) if isinstance(data, dict) else []
            if isinstance(raw_items, list):
                for item in raw_items:
                    if not isinstance(item, dict):
                        continue
                    topic_id = as_clean_string(item.get("topic_id"))
                    topic_name = as_clean_string(item.get("topic_name"))
                    if topic_id:
                        topics.setdefault(topic_id, topic_name or topic_id)

    return json.dumps(
        [
            {"topic_id": topic_id, "topic_name": topic_name}
            for topic_id, topic_name in sorted(topics.items())
        ],
        ensure_ascii=False,
        indent=2,
    )


def normalize_task(task: Any) -> dict[str, Any] | None:
    if not isinstance(task, dict):
        return None
    return dict(task)


def normalize_root(data: Any, pdf_path: Path) -> dict[str, Any]:
    if isinstance(data, list):
        result = {"source": pdf_path.name, "tasks": data}
    elif isinstance(data, dict):
        result = dict(data)
        if not as_clean_string(result.get("source")):
            result["source"] = pdf_path.name
    else:
        raise ValueError("JSON-Root muss ein Objekt oder eine Liste sein.")

    tasks = result.get("tasks")
    if not isinstance(tasks, list):
        raise ValueError("JSON-Feld 'tasks' muss eine Liste sein.")

    result["tasks"] = [
        normalized
        for task in tasks
        if (normalized := normalize_task(task)) is not None
    ]
    return result


def task_source_files(input_dir: Path) -> list[Path]:
    return sorted(input_dir.glob("*.pdf"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract task_context JSON from task-solution PDFs."
    )
    parser.add_argument("--pdf", default=None)
    parser.add_argument("--input-dir", default="data/module_materials/solutions")
    parser.add_argument("--output-dir", default="data/solutions_sketches")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def process_pdf(
    pdf_path: Path,
    output_dir: Path,
    model: str,
    reasoning_effort: str,
    force: bool,
) -> bool:
    output_path = output_dir / f"{pdf_path.stem}.json"
    raw_path = output_dir / f"{pdf_path.stem}.raw.txt"
    prompt_text = load_prompt(pdf_path.name)

    print(f"\nPDF: {pdf_path}")
    print(f"Ziel: {output_path}")

    if output_path.exists() and not force:
        print("Uebersprungen: JSON existiert bereits. Nutze --force zum Ueberschreiben.")
        return True

    try:
        raw_text = call_openai_for_pdf(
            pdf_path=pdf_path,
            prompt_text=prompt_text,
            model=model,
            reasoning_effort=reasoning_effort,
        )
    except Exception as exc:
        print(f"Fehler beim OpenAI-Aufruf: {exc}", file=sys.stderr)
        return False

    try:
        parsed = json.loads(raw_text)
        normalized = normalize_root(parsed, pdf_path)
    except json.JSONDecodeError as exc:
        save_raw(raw_text, raw_path)
        print(
            f"JSON nicht parsebar: Zeile {exc.lineno}, Spalte {exc.colno}: {exc.msg}",
            file=sys.stderr,
        )
        print(f"Rohantwort gespeichert: {raw_path}", file=sys.stderr)
        return False
    except ValueError as exc:
        save_raw(raw_text, raw_path)
        print(f"Unbrauchbares JSON: {exc}", file=sys.stderr)
        print(f"Rohantwort gespeichert: {raw_path}", file=sys.stderr)
        return False

    write_json(output_path, normalized)
    print(f"Tasks: {len(normalized['tasks'])}")
    print(f"Gespeichert: {output_path}")
    return True


def main() -> int:
    args = parse_args()
    root = project_root()
    load_dotenv_file(root / ".env")

    input_dir = resolve_path(args.input_dir, root)
    output_dir = resolve_path(args.output_dir, root)

    if args.pdf:
        pdf_path = resolve_path(args.pdf, root)
        if not pdf_path.exists():
            print(f"PDF nicht gefunden: {pdf_path}", file=sys.stderr)
            return 1
        pdfs = [pdf_path]
    else:
        if not input_dir.exists():
            print(f"Eingabeordner nicht gefunden: {input_dir}", file=sys.stderr)
            return 1
        pdfs = task_source_files(input_dir)
        if not pdfs:
            print(f"Keine PDFs gefunden in: {input_dir}")
            return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    success_count = 0
    failure_count = 0
    for path in pdfs:
        ok = process_pdf(
            pdf_path=path,
            output_dir=output_dir,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            force=args.force,
        )
        if ok:
            success_count += 1
        else:
            failure_count += 1

    print(f"\nFertig. Erfolgreich: {success_count}, Fehler: {failure_count}")
    return 1 if failure_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
