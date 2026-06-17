# Stochastik Tutor-Agent

Code zu meiner Masterarbeit (Wirtschaftsinformatik, HTW Berlin). Ein Tutor für die
Übungsaufgaben im Stochastik-Modul, der auf einem Sprachmodell aufsetzt. Idee ist, dass er
beim Lösen hilft, ohne gleich die ganze Lösung hinzuschreiben.

Wenn man die studentische Eingabe einfach an ein LLM schickt, verrät es oft zu früh die
Antwort oder erkennt den eigentlichen Denkfehler nicht. Deshalb läuft hier nicht ein einzelner
Prompt, sondern eine feste Abfolge von Schritten: Eingabe einordnen, fachlich diagnostizieren,
Tutorzug wählen und am Ende prüfen, ob die Lösung verraten wurde.

## Beispiel

Aufgabe zum Ziehen ohne Zurücklegen. Der Studierende behandelt die zwei Ziehungen als
unabhängig:

> Student: „Ich rechne 5/8 mal 3/8, weil die Wahrscheinlichkeiten sich nicht ändern."
>
> Tutor: „Du hast richtig erkannt, dass die Wahrscheinlichkeit, die erste rote Kugel zu
> ziehen, 5/8 beträgt. Jetzt überlege: Wenn du eine rote Kugel gezogen hast, wie viele Kugeln
> bleiben dann insgesamt in der Urne? Und wie viele davon sind blau?"

Statt die Rechnung vorzugeben, bestätigt der Tutor den richtigen Teil und fragt nach.

## Pipeline

Jede Eingabe läuft mit LangGraph durch neun Schritte:

```
observe → route → context → assess → plan → act → safety_check → reflect → memory_update
```

| Schritt | macht |
|---|---|
| `observe` | klassifiziert die Eingabe (Lösungsversuch, Konzeptfrage, Steckenbleiben …) |
| `route` | normale Antwort, neue Aufgabe oder off-topic |
| `context` | holt Aufgabe, interne Lösungsskizze und passende Kursinhalte (RAG) |
| `assess` | fachliche Diagnose: korrekt? wo der Fehler? |
| `plan` | wählt Tutorzug und Hilfsgrad |
| `act` | formuliert die Antwort |
| `safety_check` | fängt eine vorzeitige Lösungsoffenlegung ab |
| `reflect`, `memory_update` | schreiben Lernstand und Verlauf fort |

Jeder Schritt schreibt sein Ergebnis als JSON mit. Das ist praktisch zum Debuggen und man
sieht, warum der Tutor so antwortet. So sieht es aus, wenn jemand Unabhängigkeit mit
Disjunktheit verwechselt:

```jsonc
observe → { "kind": "concept_question", "focus_hint": "independence", "student_state": "uncertain" }
assess  → { "status": "incorrect", "detected_error": "Unabhaengigkeit mit Disjunktheit verwechselt" }
plan    → { "mode": "mini_example", "focus": "independence", "guidance_level": "medium" }
```

## Ergebnisse

20 Testszenarien, einmal mit dem Agenten und einmal mit einer einfachen RAG-Baseline (gleiche
pädagogische Anweisungen, aber ohne die Zwischenschritte):

| | Tutor-Agent | RAG-Baseline |
|---|---|---|
| Pädagogisch angemessene Antworten | 19 / 20 | 17 / 20 |
| Vorzeitige Lösungsoffenlegung | 0 / 20 | 3 / 20 |
| Denkfehler in der Antwort adressiert | 6 / 6 | — |

Am deutlichsten ist der Unterschied bei der Lösungsoffenlegung. Das ist eine kleine,
explorative Prüfung und keine Studie mit echten Studierenden, die Zahlen sind also beschreibend
gemeint.

## Technik

Python 3.12, LangGraph / LangChain, OpenAI (`gpt-4o` zur Laufzeit, `text-embedding-3-small`
für die Embeddings), ChromaDB fürs Retrieval, Pydantic für die typisierten Zwischenausgaben,
SQLite fürs Memory, Streamlit für die Oberfläche.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
# eigenen OPENAI_API_KEY in .env eintragen, dann:
streamlit run app/ui/streamlit_app.py
```

## Aufbau

```
app/
  config.py            Konfiguration (Modelle, Pfade, Keys)
  tutor_agent/
    agent.py           Einstiegsklasse TutorAgent
    graph.py           verdrahtet die Pipeline
    state.py           gemeinsamer Graph-Zustand
    models/            Enums + Pydantic-Schemas
    nodes/             die neun Graph-Stufen
    context/           Aufgaben- und Kontext-Auflösung (RAG, Task-Suche)
    planning/          Regeln für die Tutorzug-Auswahl
    safety/            Prüfung auf Lösungsoffenlegung
    prompting/         Prompt-Vorlagen und Payload-Aufbau
    learner/           Lernstands-Modellierung
    stores/            Persistenz (Aufgaben, Vektor-DB, Memory)
    utils/             generische Helfer (json, text, time, enum)
  ui/                  Streamlit-Oberfläche
data_pipeline/         baut aus Kursmaterial die Wissensbasis
experiments/           Szenarien, Notebooks, Ergebnisse
data/                  lokale Datenartefakte (nicht im Repo, siehe unten)
```

## Wissensbasis aufbauen (optional)

Nur nötig, wenn die `data/`-Artefakte neu erzeugt werden sollen und Material unter
`data/module_materials/` liegt (siehe Datenhinweis):

```bash
python -m data_pipeline.extract_course_contexts   # Vorlesungen → data/concepts
python -m data_pipeline.extract_tasks_context      # Lösungen    → data/solutions_sketches
python -m data_pipeline.ingest_course_context      # → ChromaDB (data/chroma)
```

## Evaluation nachvollziehen

Drei Teile: die szenariobasierte Systemprüfung (20 Szenarien), die Mehrturn-Erprobung
(4 Use Cases) und der Vergleich gegen die RAG-Baseline. Genauer steht das in
`experiments/README.md`.

```bash
python experiments/run_comparison.py --system agent    --suite single
python experiments/run_comparison.py --system baseline --suite single
```

Ausgewertet wird in `experiments/agent_eval/evaluation.ipynb` und
`experiments/baseline_eval/evaluation_baseline.ipynb`.

## Datenhinweis

Die Kursmaterialien (Vorlesungsfolien, Übungen, Musterlösungen) sind aus urheberrechtlichen
Gründen nicht im Repo. Der ganze Inhalt von `data/` sowie `.env` und `.venv/` sind über
`.gitignore` ausgeschlossen, es bleibt nur die leere Ordnerstruktur. Zum vollständigen Ausführen
braucht man einen eigenen `OPENAI_API_KEY` und die lokal aufbereiteten Daten.
