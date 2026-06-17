# Evaluation

Drei Bausteine: szenariobasierte Systempruefung (20 Szenarien), Mehrturn-Erprobung
(UC1-UC4) und der Vergleich zwischen Tutor-Agent und LLM-RAG-Baseline.

Hinweis: Die Notebooks setzen `BASE = Path.cwd() / 'experiments'`, sind also aus
dem Projekt-Root auszufuehren.

## Struktur

```
scenarios.json        Goldstandard + Eingaben der 20 Szenarien (geteilte Eingabe)
use_cases.json        Mehrturn-Use-Cases UC1-UC4 (geteilte Eingabe)
run_comparison.py     Runner fuer Agent oder Baseline (--system, --suite)

agent_eval/                       Auswertung des Tutor-Agenten
  evaluation.ipynb                Metriken der Systempruefung
  results_raw.jsonl               Rohdaten aus dem Tutor-Lauf
  manual_scores.csv               Rubrikbewertung K1-K6
  evaluation_results_agent.json   aggregierte Ergebnisse
  Evaluationsprotokoll_v3_20Tests.html
  uc_evaluation_template.md       Vorlage Mehrturn-Auswertung
  mehrturn_outputs/               Agent-Ergebnisse UC1-UC4

baseline_eval/                    Auswertung der LLM-RAG-Baseline
  evaluation_baseline.ipynb
  baseline_single_*_legacy.*      Baseline-Ergebnisse (20 Szenarien)
```

## Szenariobasierte Durchfuehrung (manuell)

1. Vor einem neuen Lauf `agent_eval/results_raw.jsonl` loeschen oder umbenennen.
2. Streamlit starten und den Dialog zuruecksetzen.
3. Die Eingaben aus `scenarios.json` der Reihe nach S1 bis S20 im UI ausfuehren.
4. Jeder Tutorzug wird automatisch als JSON-Zeile in `results_raw.jsonl` gespeichert.
5. `agent_eval/evaluation.ipynb` ausfuehren.

Die Zuordnung erfolgt ueber die Reihenfolge (Zeile 1 = S1, ..., Zeile 20 = S20).

## Agent-vs-Baseline-Vergleich

Aus dem Projekt-Root:

```bash
python experiments/run_comparison.py --system agent    --suite single
python experiments/run_comparison.py --system baseline --suite single
```

Die Ausgaben landen in `agent_eval/` bzw. `baseline_eval/`. Die vergleichende
Auswertung erfolgt in `baseline_eval/evaluation_baseline.ipynb`.
