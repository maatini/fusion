# Fusion – Workflow-Diagramme

Diese Diagramme visualisieren die zentralen Abläufe des Fusion-Systems (`classifier.py`, `fusion_engine.py`, `config.py`, `llm.py`).

> **Diagramme neu generieren:** `devbox run docs-diagrams`  
> SVG-Quellen in `docs/*.svg` · JPG für Markdown/README

## 1. Main Pipeline – Gesamter Workflow

![Main Pipeline](main-pipeline.jpg)

**Ablauf:**

1. **Rule Pre-Filter** (`classify_with_prefilter` → `get_quick_complexity`) — 30–50 % ohne Classifier-LLM (`classification_source: rule`)
2. **Classifier** (DeepSeek V4 Flash) — nur bei unklaren Prompts
3. **Hybrid Router** (`get_routing`) — wählt Pfad + Panel-Tier
4. **`einfach`** — Single Flash, kein Judge
5. **`mittel`** — starkes Modell + Flash **Self-Critique** (`prompts/self_critique_prompt.txt`)
6. **`komplex`** — paralleles Panel + **Weighted Judge**
7. **Final Answer** — `append_run()` → `fusion_runs.jsonl`

**Cost-Tier-Mapping:**

| Classifier `cost_budget` | Panel-Tier |
|--------------------------|------------|
| `low` | `cheap` |
| `balanced` / `high` | `strong` |

---

## 2. Routing Logic – Classification → Decision

![Routing Logic](routing-logic.jpg)

**Routing nach Komplexität:**

| Komplexität | Pfad | LLM-Calls (typ.) |
|-------------|------|------------------|
| `einfach` | Single Flash | 1 |
| `mittel` | Strong + Self-Critique | 2 |
| `komplex` | Ensemble + Judge | 3–5 |

**5 Kategorien** in `CATEGORY_CONFIGS` (Legacy-Namen via `TASK_TYPE_ALIASES`):

| Kategorie | Enthält früher |
|-----------|----------------|
| `coding` | coding, long_context |
| `reasoning` | math_science, general |
| `architecture` | architecture, agentic |
| `batch` | high_volume |
| `other` | Fallback |

**Panels & Judge** (nur `komplex`): siehe [README — 5 Kategorien](../README.md#5-kategorien-mit-2-cost-tiers).

**Premium-Judge** (Claude Opus 4.8): `architecture` + `risk_level=high` + `confidence ≥ 0.7`. (architecture judge sonst Qwen 3.7 Max)

**Cost Optimization** (nur `komplex`): Judge > 80 % Panel-Kosten → `cheaper_judge` oder `single_model_fallback`.

---

## 3. Self-Critique (`mittel`)

Bei `use_self_critique=True`:

1. `call_model(primary_model)` → Draft
2. `call_model(critique_model)` mit `self_critique_prompt.txt` → `final_answer`
3. Ergebnis in `result["critique"]` (nicht `judge`)

Fallback bei Critique-Fehler: Draft-Antwort des Primary-Modells.

---

## 4. Weighted Ensemble + Hybrid Judge (`komplex`)

![Weighted Ensemble](weighted-ensemble.jpg)

Nur bei `use_ensemble=True`:

- `call_many(panel)` parallel
- `_build_judge_prompt()` + `judge_weighted_prompt.txt`
- `_extract_judge_json()` · `check_cost_guard(0.05 USD)`
- Fallback: `_fallback_answer()`

---

## 5. Erweiterter Workflow (Übersicht)

![Extended Fusion](extended-fusion.jpg)

Deutsche Übersicht: `einfach` → Single · `mittel` → Self-Critique · `komplex` → Ensemble+Judge.

---

## 6. Architektur-Übersicht (README)

```
Prompt → Pre-Filter / Classifier → Router → einfach|mittel|komplex → Final Answer
```

Hero-Bild: [fusion.jpg](../fusion.jpg) — 5 Kategorien × 2 Cost-Tiers.

---

## 7. Cost Estimation & Calibration (Slice 13)

Jeder Run speichert seinen Kostenschätzungstyp in `cost_estimation_method`:

| Methode | Quelle | Genauigkeit |
|---------|--------|-------------|
| `api_usage` | LiteLLM `completion_cost()` aus realem Usage | Exakt |
| `model_weight` | `DEFAULT_WEIGHTS` cost_per_1k_in/out × Token | Hoch (~1% Abweichung) |
| `cli_heuristic` | chars/ratio × ModelWeight-Raten | Mittel (~15% Abweichung) |
| `zero` | Kosten = 0 (Fehler, Free-Modelle) | — |

**Token-Schätzung:** Verwendet kalibrierte `chars/token`-Ratio aus `fusion_runs.jsonl`.
- Default: 4.0 chars/token
- Aktuell kalibriert: **~2.84** chars/token (aus 52 Runs, 31 API-Samples)

**Kosten-Kalibrierung:**
```bash
devbox run cost-calibrate          # Report mit Per-Model Accuracy
devbox run cost-calibrate --json   # Maschinenlesbar
```

Der `calibrate_cost_model()`-Report zeigt:
- Tatsächliche chars/token-Ratio
- CLI-Heuristik-Bias (Über-/Unterschätzung)
- Pro-Modell Abweichung (ModelWeight vs tatsächliche Kosten)

---

## 8. Dynamische Gewichtsoptimierung (Slice 20)

Die statischen `DEFAULT_WEIGHTS` werden durch ein feedback-gesteuertes, dynamisches Gewichtssystem ergänzt.

### Datenfluss

```
fusion_runs.jsonl ──┐
                    ├──► compute_weight_adjustments() ──► EMA ──► dynamic_weights.json
fusion_feedback.jsonl┘                                              │
                                                                    ▼
                                                     get_model_weight(model, category)
                                                                    │
                                                                    ▼
                                                         get_routing() nutzt dyn. Gewichte
```

### Algorithmus

- **EMA-Smoothing** (`alpha=0.3`): Gewichte gleiten graduell — `proposed = current * 0.7 + target * 0.3`
- **Composite Score**: 80% Feedback (1–5 → 0–1) + 20% Success-Rate
- **Bounds**: 0.3 ≤ Gewicht ≤ 2.5, `|delta| ≥ 0.02` für Signifikanz
- **Min. 3 Samples** pro Model/Kategorie vor Anpassung
- **60s-TTL-Cache**: `_DYNAMIC_WEIGHTS_CACHE` vermeidet Dateisystem-Lese-Overhead pro Routing-Call

### Produktion

```bash
# Analyse auf realen Daten (279 Runs analysiert → 4 signifikante Anpassungen)
devbox run weight-optimize analyze --last-days 30

# Vorschau ohne Änderung
devbox run weight-optimize apply --dry-run

# Anwenden (mit Bestätigung)
devbox run weight-optimize apply

# Aktive Gewichte
devbox run weight-optimize show
```

### Integration im Self-Improvement-Loop

Phase 2.5 in `self_improve.py` führt automatisch `compute_weight_adjustments()` aus und zeigt signifikante Anpassungen im Summary an.