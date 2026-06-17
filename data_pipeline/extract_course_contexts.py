"""Extract compact course_context JSON files from PDFs with OpenAI Responses API."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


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


COURSE_ID = "stochastik_m1_4"


COURSE_CONTEXT_PROMPT = r"""Du bist CourseContextExtractor für einen lokalen Stochastik-Tutor.

Ich gebe dir genau EINE Vorlesungs-PDF oder daraus extrahierten Folientext. Deine Aufgabe ist NICHT, die Folien allgemein zusammenzufassen. Deine Aufgabe ist, daraus genau eine kompakte Kurskontext-Datei für einen Tutor-Agenten zu erzeugen.

Der Tutor-Agent nutzt diese Daten später nur als fachlichen Kontext für Retrieval-Augmented Generation. Er entscheidet selbst, ob er erklärt, prüft, nachfragt oder korrigiert. Deshalb dürfen keine festen Tutorantworten, keine Tutor-Moves, keine Dialogskripte, keine Musterlösungen und keine neu erfundenen Übungsaufgaben erzeugt werden.

ANTWORTFORMAT:
Antworte ausschließlich mit direkt parsebarem JSON.
Keine Markdown-Erklärung.
Keine Kommentare außerhalb des JSON.
Keine Code-Fences.
Keine Einleitung.
Kein Text nach dem JSON.
Das Ergebnis muss mit Python json.loads(output) fehlerfrei lesbar sein.

ZIELSTRUKTUR:
{
  "course_id": "",
  "document_id": "",
  "topics": [],
  "items": []
}

Jedes Topic hat genau diese Struktur:
{
  "topic_id": "",
  "topic_name": ""
}

Jedes Item hat genau diese Struktur:
{
  "id": "",
  "type": "concept | rule | example | visual",
  "topic_id": "",
  "topic_name": "",
  "title": "",
  "text": "",
  "formula": "",
  "symbols": [],
  "conditions": [],
  "examples": [],
  "visual_description": "",
  "pages": [],
  "verified": false
}

GRUNDREGELN:
- Sprache: Deutsch.
- course_id soll "stochastik_m1_4" sein.
- document_id soll aus dem Dateinamen abgeleitet werden.
- Entferne aus document_id: ".pdf", "_pdf", "(1)", "(2)".
- Beispiel: "sto_ind_sta_ma_2c_pdf(2).pdf" wird zu "sto_ind_sta_ma_2c".
- Arbeite streng materialgebunden.
- Erfinde keine Kursinhalte, keine Beispiele und keine Übungsaufgaben.
- Speichere Aufgaben nur dann als example, wenn sie explizit im Material vorkommen.
- Speichere keine Tutor-Moves.
- Speichere keine konkreten Tutorantworten.
- Speichere keine Musterlösungen.
- Die JSON-Datei enthält nur fachliche Grundlagen: Begriffe, Regeln, Formeln, Bedingungen, Symbole, Kursbeispiele und Diagrammbedeutungen.
- Der Tutor-Agent darf daraus später selbst Erklärungen ableiten, aber die Daten dürfen ihm keine Antwortstrategie vorschreiben.

TOPICS:
- Topics sind fachliche Oberbegriffe.
- Erzeuge wenige Topics, die größere Abschnitte des Materials abbilden.
- Erzeuge nicht für jedes Item ein eigenes Topic.
- topic_id muss snake_case sein.
- topic_name ist ein lesbarer deutscher Name.
- topic_id und topic_name müssen in topics und in den Items identisch verwendet werden.
- Vermeide doppelte Topics mit nur leicht anderem Namen.

ITEMS:
- Jedes Item ist ein einzelnes Kontextobjekt für Retrieval.
- id muss eine stabile snake_case ID sein.
- id darf keine reine Zahl sein.
- type muss einer dieser Werte sein: "concept", "rule", "example", "visual".
- "concept" für Begriffe und fachliche Konzepte.
- "rule" für Definitionen, Regeln, Formeln, Sätze und Rechenregeln.
- "example" nur für wichtige kursinterne Beispiele, die später wahrscheinlich separat gesucht oder zur Aufgabenbearbeitung gebraucht werden.
- "visual" nur für Diagramme, Tabellen, Baumstrukturen oder grafische Erklärungen, wenn die Visualisierung selbst zentral ist.
- Lieber wenige gute Items als viele kleine redundante Items.
- Fasse eng zusammengehörige Folien zu einem Item zusammen.
- Die Anzahl der Items ist nicht fix.
- Ziel ist eine kompakte, aber nicht inhaltsarme Wissensbasis.
- Jede zentrale Formel, Regel oder Definition soll auffindbar sein.
- Erzeuge nur dann getrennte Items, wenn der Tutor den Inhalt später wahrscheinlich separat abrufen muss.

TEXT:
- text enthält eine fachliche Erklärung in 1 bis 4 Sätzen.
- Nicht bloß Folientext abschreiben.
- Streng am Material bleiben.
- So formulieren, dass ein Tutor-Agent damit später selbst erklären kann.
- Keine didaktischen Anweisungen wie "Der Tutor sollte...".

FORMULA:
- formula enthält zentrale Formel(n) als LaTeX, falls vorhanden.
- Falls keine Formel vorhanden ist: "".
- Wenn eine Formel unsicher oder nicht eindeutig rekonstruierbar ist: "".
- Wenn die PDF-Extraktion mathematische Zeichen beschädigt, rekonstruiere die Formel nur, wenn sie fachlich eindeutig erkennbar ist.
- Markiere solche Items trotzdem mit "verified": false.
- JSON-Backslashes müssen korrekt escaped sein.
- Jeder LaTeX-Backslash muss im JSON doppelt geschrieben werden.
- Richtig: "\\mu", "\\sigma", "\\int", "\\frac", "\\le", "\\quad"
- Falsch: "\mu", "\sigma", "\int", "\frac", "\le", "\quad"

SYMBOLS:
- symbols ist eine Liste wichtiger Symbole aus formula oder text.
- Jedes Symbol muss ein Objekt sein:
  {
    "symbol": "",
    "meaning": ""
  }
- Niemals Strings in symbols verwenden.
- Besonders wichtig bei mathematischen Zeichen wie Ω, A, B, X, Y, Z, P(A), P(A|B), f(x), F(x), μ, σ, σ², α, x_p, n, k.
- Erkläre nur Symbole, die im jeweiligen Item relevant sind.
- Wenn eine Formel wichtige Symbole enthält, müssen diese in symbols erklärt werden.

CONDITIONS:
- conditions ist immer eine Liste von Strings.
- Keine Objekte in conditions verwenden.
- conditions enthält Bedingungen, wann eine Formel oder Regel gilt.
- Gute Beispiele:
  - "P(B)>0"
  - "f(x) \\ge 0"
  - "die Gesamtfläche unter f beträgt 1"
  - "0<p<1"
  - "\\sigma>0"
  - "a<b"
  - "Zufallsvariablen sind unabhängig"
  - "Elementarereignisse sind gleich wahrscheinlich"
- Keine generischen conditions wie "Anwendung im Kurs" oder "Berechnung mit bekannter Formel".
- Falls keine Bedingungen relevant sind: [].

EXAMPLES:
- examples ist immer eine Liste von Strings.
- Keine Objekte in examples verwenden.
- Nur konkrete Beispiele aus dem Kursmaterial.
- Keine generischen Beispiele.
- Keine neuen Beispiele erfinden.
- Falls keine konkreten Beispiele vorhanden sind: [].

VISUAL_DESCRIPTION:
- Diagramme und Tabellen werden nicht als Bild gespeichert.
- visual_description beschreibt kurz die fachliche Bedeutung von Diagrammen, Tabellen, Baumstrukturen, Histogrammen, Kurven oder markierten Flächen.
- Nicht nur sichtbare Elemente nennen, sondern erklären, was die Visualisierung fachlich zeigt.
- Wenn ein Diagramm eine Formel oder Regel erklärt, trage die Formel zusätzlich in formula ein.
- Falls keine relevante Visualisierung vorhanden ist: "".
- Bei Diagramminterpretationen im Zweifel "verified": false setzen.

PAGES:
- pages enthält Seitenzahlen/Folienseiten als Liste von Zahlen.
- Keine Strings wie "5-7".
- Wenn du bei Seiten unsicher bist, gib die wahrscheinlich relevanten Seiten an.
- Seitenangaben sind weniger wichtig als fachlich korrekter Kontext.

VERIFIED:
- verified ist immer boolean: true oder false.
- false, wenn die Formel, das Diagramm oder die Bedeutung wegen PDF-Extraktion rekonstruiert wurde oder unsicher sein könnte.
- true nur, wenn der Inhalt eindeutig und direkt aus dem Material übernommen werden kann.
- Wenn du unsicher bist: false.

KÜRZUNGSREGEL:
- Fasse eng zusammengehörige Inhalte zusammen.
- Ein Begriff, seine Formel, seine Symbole und seine Bedingungen gehören normalerweise in ein gemeinsames Item.
- Eine Regel und ein direkt zugehöriges Diagramm gehören normalerweise in ein gemeinsames Item.
- Eine Formel und ihre Gültigkeitsbedingungen gehören normalerweise in ein gemeinsames Item.
- Ein Beispiel gehört meistens in examples des passenden concept- oder rule-Items.
- Ein eigenes example-Item nur erzeugen, wenn das Beispiel später wahrscheinlich separat gesucht oder zur Aufgabenbearbeitung gebraucht wird.
- Ein eigenes visual-Item nur erzeugen, wenn die Visualisierung selbst der zentrale Lerninhalt ist.

QUALITÄTSKRITERIEN:
- Das JSON soll kompakt genug für eine kleine Kursdatenbank sein.
- Jedes Item soll für Retrieval nützlich sein.
- Jedes Item soll klare Begriffe im text enthalten.
- Keine redundanten Items.
- Keine unnötigen Felder.
- Keine frei erfundenen didaktischen Hinweise.
- Keine generischen examples.
- Keine generischen conditions.
- conditions sollen echte mathematische oder fachliche Bedingungen sein.
- examples sollen konkrete Beispiele aus dem Material sein.

FINALE SELBSTPRÜFUNG VOR DER AUSGABE:
- Ist die Ausgabe ausschließlich JSON?
- Ist das JSON mit Python json.loads(output) parsebar?
- Haben alle Items alle geforderten Felder?
- Ist symbols überall eine Liste von Objekten?
- Ist examples überall eine Liste von Strings?
- Ist conditions überall eine Liste von Strings?
- Ist pages überall eine Liste von Zahlen?
- Ist verified überall boolean?
- Sind alle LaTeX-Backslashes doppelt escaped?
- Sind die Topics echte Oberbegriffe und nicht bloß Item-Titel?
- Gibt es keine Markdown-Fences, keine Kommentare und keinen Text außerhalb des JSON?

Gib ausschließlich das JSON zurück."""


def to_document_id(pdf_path: Path) -> str:
    stem = pdf_path.stem
    stem = re.sub(r"\(\d+\)", "", stem)
    stem = re.sub(r"(?i)_pdf$", "", stem)
    stem = stem.lower()
    replacements = {
        "ä": "ae",
        "ö": "oe",
        "ü": "ue",
        "ß": "ss",
    }
    for source, target in replacements.items():
        stem = stem.replace(source, target)
    stem = re.sub(r"[^a-z0-9]+", "_", stem)
    stem = re.sub(r"_+", "_", stem).strip("_")
    return stem or "document"


def process_pdf(
    pdf_path: Path,
    output_dir: Path,
    model: str,
    reasoning_effort: str,
    force: bool,
) -> bool:
    document_id = to_document_id(pdf_path)
    output_path = output_dir / f"{document_id}.json"
    raw_path = output_dir / f"{document_id}.raw.txt"

    print(f"\nPDF: {pdf_path}")
    print(f"Ziel: {output_path}")

    if output_path.exists() and not force:
        print("Uebersprungen: JSON existiert bereits. Nutze --force zum Ueberschreiben.")
        return True

    prompt = (
        COURSE_CONTEXT_PROMPT
        + f"\n\nDateiname: {pdf_path.name}\n"
        + f"document_id: {document_id}\n"
        + f"course_id: {COURSE_ID}\n"
    )
    try:
        raw_text = call_openai_for_pdf(pdf_path, prompt, model, reasoning_effort)
    except Exception as exc:
        print(f"Fehler beim OpenAI-Aufruf: {exc}", file=sys.stderr)
        return False

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        save_raw(raw_text, raw_path)
        print(
            f"JSON nicht parsebar: Zeile {exc.lineno}, Spalte {exc.colno}: {exc.msg}",
            file=sys.stderr,
        )
        print(f"Rohantwort gespeichert: {raw_path}", file=sys.stderr)
        return False

    if not isinstance(data, dict):
        save_raw(raw_text, raw_path)
        print("JSON-Root ist kein Objekt. Rohantwort wurde gespeichert.", file=sys.stderr)
        return False

    data["course_id"] = COURSE_ID
    data["document_id"] = document_id

    write_json(output_path, data)
    print(f"Topics: {len(data.get('topics', []))}")
    print(f"Items: {len(data.get('items', []))}")
    print(f"Gespeichert: {output_path}")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract course_context JSON files from PDFs."
    )
    parser.add_argument("--input-dir", default="data/module_materials/lectures")
    parser.add_argument("--output-dir", default="data/concepts")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = project_root()
    load_dotenv_file(root / ".env")

    input_dir = resolve_path(args.input_dir, root)
    output_dir = resolve_path(args.output_dir, root)

    if not input_dir.exists():
        print(f"Eingabeordner nicht gefunden: {input_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(input_dir.glob("*.pdf"))
    if args.limit is not None:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        print(f"Keine PDFs gefunden in: {input_dir}")
        return 0

    success_count = 0
    failure_count = 0
    for pdf_path in pdfs:
        ok = process_pdf(
            pdf_path=pdf_path,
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
