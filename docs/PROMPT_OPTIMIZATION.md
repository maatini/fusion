# Prompt Optimization Loop (Slice 14 + Slice 18 + Slice 19 + Slice 20)

Systematic prompt improvement via DeepSeek V4 Pro self-analysis and manual iteration.

## Slice 19: Automatisierter Self-Improvement Loop

Der Self-Improvement-Prozess wurde zu einem geschlossenen, kontrolliert automatisierbaren Loop weiterentwickelt.

### Neuer zentraler Befehl: `devbox run self-improve`

```bash
# Nur Analyse + Vorschläge (dry-run)
devbox run self-improve --dry-run --limit 10

# Vollautomatischer Loop (Analyse → Mini-A/B-Test → Vorschlag)
devbox run self-improve --apply

# Vollautomatisch ohne Bestätigungs-Prompts
devbox run self-improve --apply --yes

# Rollback von Prompt-Änderungen
devbox run self-improve rollback --list           # Backups anzeigen
devbox run self-improve rollback -p classifier    # Classifier zurücksetzen
```

### Phasen des Self-Improvement-Loops

1. **Feedback-Analyse:** Lädt `compute_feedback_stats()` aus `cost_tracker.py` und zeigt Score-Verteilung
2. **Eval-Kontext:** Liest die schlechtesten Performer aus `eval/compare_report.json`
3. **Prompt-Analyse:** DeepSeek V4 Pro analysiert jeden Prompt (classifier, judge, self_critique) auf Verbesserungspotenzial
4. **Mini-A/B-Testing:** Führt `run_fusion()` auf 5–8 Golden-Set-Samples aus, vergleicht Rubric-Scores vor/nach der Änderung
5. **Validierung:** Nur Änderungen mit positivem ROI (Score-Verbesserung ≥ 0.02) werden angewandt
6. **Anwendung:** Backup → Apply → Optional: Git-Branch mit Commit-Message
7. **Rollback:** Jederzeit über `--rollback` oder den `rollback`-Befehl rückgängig machbar
8. **Weight-Analyse:** `compute_weight_adjustments()` aus `weight_optimizer.py` prüft auf signifikante Gewichtsanpassungen und zeigt sie im Summary

### Erweiterungen an bestehenden Befehlen

| Befehl | Neue Flags |
|--------|-----------|
| `devbox run prompt-optimize` | `--yes` (Bestätigungen überspringen), `--create-branch` (Git-Branch) |
| `devbox run prompt-optimize rollback` | `--prompt`, `--list`, `--yes` |
| `devbox run self-refine` | `--apply`, `--yes` (Feedback-Stats-Integration) |

### Mini-A/B-Testing

Vor jeder Prompt-Änderung wird ein Mini-A/B-Test durchgeführt:

- **Sample-Auswahl:** 5 komplexe/mittlere Golden-Set-Prompts mit `quality_rubric`
- **Vorher:** `run_fusion()` auf allen Samples, Rubric-Scores berechnen
- **Nachher:** Prompt temporär ersetzen, gleiche Samples erneut auswerten, Original wiederherstellen
- **Entscheidung:** Änderung wird nur angewandt wenn:
  - Score-Verbesserung ≥ 0.02 (MIN_IMPROVEMENT_THRESHOLD)
  - ROI positiv: Score-Delta / max(Cost-Delta, 1e-9) > 0.5

### Rollback-Mechanismus

```bash
# Backups auflisten (alle Tools)
devbox run prompt-optimize rollback --list
devbox run self-improve rollback --list

# Rollback eines Prompts
devbox run prompt-optimize rollback --prompt classifier --yes
devbox run self-improve rollback --prompt judge

# Bei Rollback wird der aktuelle Stand als pre_rollback-Backup gespeichert
```

Backups liegen in `prompts/_backups/<name>_<timestamp>.txt`.

### Git-Integration

```bash
# Automatischer Branch + Commit bei --auto mit --create-branch
devbox run prompt-optimize --auto --yes --create-branch
# → Erstellt Branch auto/prompt-optimize-YYYYMMDD_HHMMSS

# Self-Improve erstellt Branch nach erfolgreicher Anwendung
devbox run self-improve --apply --yes
# → Erstellt Branch auto/self-improve-YYYYMMDD_HHMMSS
```

## Slice 20: Dynamische Gewichtsoptimierung

Die statischen `DEFAULT_WEIGHTS` in `config.py` werden durch ein feedback-gesteuertes, dynamisches Gewichtssystem ergänzt.

### Algorithmus

- **EMA-Smoothing** (`alpha=0.3`): `proposed = current * 0.7 + target * 0.3`
- **Composite Score**: 80% Feedback-Normalisierung (1–5 → 0–1) + 20% Success-Rate
- **Safety-Bounds**: Gewichte zwischen 0.3–2.5, `|delta| >= 0.02` für Signifikanz
- **Min. 3 Samples** pro Model/Kategorie bevor Anpassung erfolgt

### Datenquellen

- `fusion_feedback.jsonl` — menschliche Scores (1–5)
- `fusion_runs.jsonl` — Kosten, Latenz, Erfolg, Panel-Modelle
- `config/dynamic_weights.json` — persistierte dynamische Gewichte

### CLI

```bash
# Analyse der letzten 30 Tage
devbox run weight-optimize analyze --last-days 30

# Vorschläge prüfen (ohne Änderung)
devbox run weight-optimize apply --dry-run

# Gewichte anwenden (mit Bestätigung)
devbox run weight-optimize apply

# Aktive dynamische Gewichte anzeigen
devbox run weight-optimize show
```

### Integration

- **`config.py`**: `get_model_weight(model_id, category)` prüft dynamische Gewichte vor statischen Defaults (60s-TTL-Cache)
- **`self_improve.py`**: Phase 2.5 zeigt signifikante Gewichtsanpassungen im Summary
- **`self_refine.py`**: Analyse-Prompt um Gewichts-Suggestions erweitert

## Overview

The prompt optimizer analyzes eval results (`eval/compare_report.json`), identifies worst-performing prompts, and generates concrete prompt improvement suggestions. It can optionally auto-apply fixes with automatic backups.

```
eval/compare_report.json → analyze failures → diagnose with DeepSeek V4 Pro → suggest/apply fixes → re-eval
```

## Slice 18: Erweiterte Evaluation & Hybrides Scoring

### Golden Set

Das Golden Set (`eval/golden.jsonl`) enthält **205+ Prompts** mit guter Verteilung über:
- 5 Kategorien: coding, reasoning, architecture, batch, other
- 3 Komplexitätsstufen: einfach (~72), mittel (~82), komplex (~51)
- Mehrsprachige Beispiele (DE/EN)
- `quality_rubric` auf allen komplexen und vielen mittleren Prompts

### Hybrides Scoring (`eval_rubric.py`)

Drei Scoring-Level, abhängig von der Komplexität:

| Level | Komplexität | Methode | Kosten |
|-------|-------------|---------|--------|
| 1 | einfach | Keyword-Matching | Frei |
| 2 | mittel | Keyword (40%) + Embedding (60%) | ~0.0001 USD |
| 3 | komplex | Keyword (20-30%) + Embedding (30-70%) + optional LLM-Judge (50%) | ~0.001 USD |

- **Keyword-basiert:** Sucht Rubric-Begriffe im Antworttext (bestehend, schnell)
- **Embedding-Similarity:** Vergleicht Antwort und Rubric per Cosine-Similarity via LiteLLM Embeddings (DeepSeek V4 Flash)
- **LLM-as-Judge:** DeepSeek V4 Pro bewertet Antwortqualität gegen Rubric (nur für komplexe Prompts, optional)

#### API

```python
# Synchron (für einfache und mittel)
from fusion.eval_rubric import hybrid_score_sync
result = hybrid_score_sync(answer, rubric, complexity="mittel")
# → {"keyword_score": 0.7, "embedding_score": 0.6, "final_score": 0.64, "method": "keyword_embedding_blend"}

# Asynchron (mit optionalem LLM-Judge)
from fusion.eval_rubric import hybrid_score
result = await hybrid_score(answer, rubric, complexity="komplex", use_llm_judge=True)
# → {"keyword_score": 0.8, "embedding_score": 0.7, "llm_judge_score": 0.85, "final_score": 0.79, "method": "hybrid_full"}
```

### Regression-Tests (`devbox run eval-regression`)

Vergleicht aktuelle Eval-Ergebnisse mit einer Baseline und erkennt Qualitätsverschlechterungen.

```bash
# Baseline erzeugen (einmalig)
devbox run eval-baseline

# Regressionstest gegen Baseline
devbox run eval-regression --baseline eval/baseline.json --threshold 0.05

# CI-tauglich: Exit-Code 1 bei Regression
devbox run eval-regression && echo "PASSED" || echo "REGRESSION"
```

Geprüfte Metriken:
- Complexity Accuracy
- Category Accuracy
- Avg Rubric Score
- Avg Cost (erkennt Kostenanstiege > 10%)

### Erweiterte Reports

Der Eval-Report (`eval/report.md`) enthält jetzt:
- **Rubric Score Distribution:** Verteilung der Rubric-Scores in Buckets
- **Weak Categories:** Kategorien mit durchschnittlichem Rubric-Score < 0.6
- **Complexity Mismatches:** Falsch klassifizierte Komplexitäten mit erwartet/tatsächlich

```bash
devbox run eval --limit 50  # Report mit allen neuen Sektionen
```

## Commands

| Command | Description |
|---------|-------------|
| `devbox run self-improve` | Full auto-loop: analyze → A/B test → apply (Slice 19) |
| `devbox run prompt-analyze` | Analyze worst failures, diagnose root causes |
| `devbox run prompt-optimize` | Analyze + suggest improvements for a specific prompt |
| `devbox run prompt-verify` | Show current rubric scores and ROI summary |
| `devbox run prompt-optimize rollback` | Rollback prompt changes from backups |
| `devbox run self-refine` | Analyze recent runs + feedback, suggest improvements |

### Analyze

```bash
# Dry-run (no API calls)
devbox run prompt-analyze --dry-run -n 5

# Full analysis with DeepSeek V4 Pro
devbox run prompt-analyze --worst 3
```

Outputs:
- Table of worst-performing prompts (score, ROI, complexity)
- Diagnosis of classifier prompt issues
- Diagnosis of judge prompt issues (for komplex failures)

### Optimize

```bash
# Analyze classifier only (no auto-apply)
devbox run prompt-optimize --prompt classifier --worst 5

# Analyze all prompts
devbox run prompt-optimize --prompt all

# Auto-apply suggested improvements (with backup)
devbox run prompt-optimize --prompt classifier --auto
```

When `--auto` is used, the current prompt is backed up to `prompts/_backups/<name>_<timestamp>.txt` before modification.

### Verify

```bash
devbox run prompt-verify --limit 10
```

Shows:
- Avg rubric score across worst performers
- Worth-it rate (ROI > 0.5)
- Best/worst scores
- Overall recommendation from eval report

## How It Works

1. **Load failures:** Reads `eval/compare_report.json`, extracts fusion mode results, computes ROI per prompt
2. **Sort by score:** Ranks failures by rubric score (ascending — worst first)
3. **Diagnose:** Sends the current prompt text + failure cases to DeepSeek V4 Pro with a structured diagnosis prompt asking for root causes and concrete text changes
4. **Parse response:** Extracts JSON with `root_cause`, `suggested_change`, `expected_impact`
5. **Apply (optional):** Backs up original, appends suggested changes to the prompt file

## Prompt Changes Applied (Slice 14)

### Classifier Prompt (`prompts/classifier_prompt.txt`)

**Root causes identified from eval data:**
- "Large codebase security analysis" was classified as `einfach` instead of `komplex`
- No few-shot examples — classifier relied solely on abstract category definitions
- Missing guidance for security/audit tasks

**Changes made:**
1. Added 7 few-shot examples covering all 5 categories
2. Added explicit rule: tasks with "analyze", "audit", "security", "vulnerability", "large codebase", "multi-file" are at least `mittel`
3. Clarified "implement all TODOs" with step counts >10 are architecture/komplex
4. Added tiebreaker rules: einfach vs mittel → einfach; mittel vs komplex → mittel
5. Expanded category descriptions (coding now includes "security audit of code")

### Judge Prompt (`prompts/judge_weighted_prompt.txt`)

**Changes made:**
1. Removed stale model registry with specific weights (weights are in `config.py` — single source of truth)
2. Simplified category-specific guidelines to 5 categories (was 8-category legacy)
3. Added rule: exclude candidates <300 chars for complex tasks (truncated answers)
4. Made cost-first logic more actionable
5. Shortened from 77 lines to 68 lines

## Verification

After prompt changes, re-run the eval to measure improvement:

```bash
devbox run eval-baseline
devbox run eval-compare
devbox run prompt-verify
```

Expected improvements:
- Fewer `einfach` misclassifications for analysis/security tasks
- Higher rubric scores for complex coding tasks
- Clearer judge cost savings notes

## File Structure

```
prompts/
├── classifier_prompt.txt          # Current (versioned)
├── judge_weighted_prompt.txt      # Current (versioned)
├── self_critique_prompt.txt       # Not yet optimized
└── _backups/                      # Auto-backups
    ├── classifier_20260622_manual.txt
    └── judge_20260622_manual.txt

src/fusion/advanced/scripts/
└── prompt_optimizer.py            # The optimizer tool (analyze / optimize / verify)
```

## Limitations

1. **Credit-dependent:** LLM-based diagnosis requires commandcode.ai credits. Falls back gracefully to dry-run mode.
2. **Eval data quality:** Useful diagnosis requires meaningful rubric scores (0.0 scores often indicate truncated/broken responses, not prompt issues).
3. **Auto-apply is conservative:** Currently appends suggestions as comments rather than rewriting prompt text — manual review recommended.
4. **Single iteration:** The optimizer runs one pass. For systematic improvement, run `eval-compare` between iterations.
