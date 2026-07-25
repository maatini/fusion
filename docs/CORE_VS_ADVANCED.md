# Fusion Core vs. Advanced

## Übersicht

Fusion ist seit Slice 21 in zwei Pakete aufgeteilt:

| Paket / Extra | Umfang | Installation |
|---------------|--------|-------------|
| **Basis / fusion[core]** | Routing, Ensemble, CLI, Eval (schlank, **ohne** Proxy) | `pip install fusion` oder `uv sync --extra core` |
| **fusion[proxy]** | LiteLLM Proxy + Prisma | `pip install fusion[proxy]` / `uv sync --extra proxy` |
| **fusion[advanced]** | MCP, Metrics, Self-Improve, Weights (+ proxy) | `pip install fusion[advanced]` |

## Core — Immer enthalten

Der Core enthält die tägliche Kernfunktionalität:

```
src/fusion/core/
├── config.py              # Settings, ModelWeights, Routing, CategoryConfigs
├── classifier.py          # Pre-Filter + LLM-Classifier (classify, classify_with_prefilter)
├── llm.py                 # LiteLLM-Wrapper (call_model, call_many)
├── fusion_engine.py       # run_fusion() — alle 3 Pfade (einfach/mittel/komplex)
├── eval_rubric.py         # Rubric Scoring (Keyword + Embedding + LLM-as-Judge)
├── eval_metrics.py        # Eval-Metriken
├── cli.py                 # Typer CLI (classify, run, stats, eval, version)
├── utils/
│   ├── __init__.py        # configure_logging()
│   ├── cost_tracker.py    # RunRecord, append_run(), compute_stats(), cost estimation
│   ├── json_helpers.py    # extract_json_raw()
│   └── async_helpers.py   # gather_bounded()
└── scripts/
    ├── smoke.py           # Connectivity-Check
    ├── classify_demo.py   # Classifier-Demo
    ├── fusion_demo.py     # Fusion-Demo
    ├── stats.py           # Statistiken
    ├── eval.py            # Evaluation Harness
    ├── eval_compare.py    # A/B-Vergleich (Fusion vs Single)
    └── cost_calibrate.py  # Kostenkalibrierung
```

### Core-Features:

- **Pre-Filter + Classifier** — Rule-based + LLM-basierte Klassifizierung
- **Cost-Tier-basiertes Routing** — cheap vs strong, 5 Kategorien
- **Drei Pfade**: `einfach` (Single), `mittel` (Self-Critique), `komplex` (Ensemble + Judge)
- **Cost Tracking** — JSONL-Persistenz, Kosten/Latenz pro Run
- **Evaluation Harness** — Golden Set, Rubric Scoring, A/B-Vergleiche
- **CLI-Kommandos** — `fusion-demo`, `classify-demo`, `stats`, `eval`
- **LiteLLM-Integration** — Alle LLM-Calls über call_model/call_many

### Core kann ohne Devbox genutzt werden:

```bash
# Mit uv (ohne Devbox) — schlanker Core
uv sync --extra core
uv run fusion classify "Was ist 2+2?"
uv run fusion estimate "Schreibe eine REST API"   # Kosten-Schätzung, default 0 LLM
uv run fusion run "Erkläre TCP vs UDP" --quiet
uv run fusion run "…" --force-complexity komplex --json

# Nur LiteLLM-Proxy-Deps
uv sync --extra proxy
# Devbox: devbox run setup-proxy
```

## Advanced — Optional installierbar

Die Advanced-Features bauen auf Core auf und sind nur bei `fusion[advanced]` verfügbar:

```
src/fusion/advanced/
├── scripts/
│   ├── mcp_server.py      # MCP Server (Slice 16)
│   ├── metrics_exporter.py # Prometheus-Metriken (Slice 15)
│   ├── cost_alert.py       # Cost-Alerting (Slice 15)
│   ├── prompt_optimizer.py # Prompt-Optimierungs-Loop (Slice 14)
│   ├── self_improve.py     # Self-Improvement-Loop (Slice 19)
│   ├── self_refine.py      # Self-Refinement (Slice 16)
│   └── weight_optimize.py  # Dynamische Gewichte (Slice 20)
└── utils/
    └── weight_optimizer.py # Gewichts-Kernlogik (Slice 20)
```

### Advanced-Features (benötigen `mcp[cli]`):

- **MCP Server** — `devbox run mcp-server` (Fusion als Agent-Tool)
- **Metrics Exporter** — Prometheus-Endpoint auf :9091
- **Cost Alerting** — Slack/Webhook-Benachrichtigungen
- **Prompt Optimizer** — Automatisierte Prompt-Verbesserung
- **Self-Improvement Loop** — Geschlossener Optimierungs-Kreislauf
- **Weight Optimizer** — Dynamische, feedback-gesteuerte Modellgewichte
- **Self-Refinement** — Run-Analyse und Verbesserungsvorschlage

### Advanced Devbox-Kommandos:

```bash
devbox run mcp-server
devbox run self-improve --apply
devbox run weight-optimize analyze
devbox run cost-alert --dry-run
devbox run metrics-exporter
devbox run prompt-optimize --prompt classifier
```

## Dynamische Gewichte (Hybrid)

Die statischen `DEFAULT_WEIGHTS` aus `core/config.py` sind immer aktiv. Die dynamischen Gewichte aus `advanced/utils/weight_optimizer.py` uberschreiben sie, wenn `fusion[advanced]` installiert ist und `config/dynamic_weights.json` existiert.

Ohne Advanced-Installation fällt `get_model_weight()` immer auf `DEFAULT_WEIGHTS` zurück. Das ist das erwartete Verhalten für die Core-Nutzung.

## Tests

```bash
# Nur Core-Tests
devbox run test-core

# Nur Advanced-Tests
devbox run test-advanced

# Alle Tests (Core + Advanced)
devbox run test

# CI (Core + Advanced, ohne Integration-Tests)
devbox run ci
```

Test-Marker: `@pytest.mark.core` und `@pytest.mark.advanced`.

## Migration von fusion<0.1.0

Wenn du bisher `from fusion import X` verwendet hast, funktioniert das weiterhin — `fusion.__init__.py` re-exportiert alle Core-Symbole.

Neue Imports:

```python
# Core (empfohlen)
from fusion.core.config import get_routing
from fusion.core.fusion_engine import run_fusion

# Advanced (nur wenn fusion[advanced] installiert)
from fusion.advanced.scripts.mcp_server import fusion_run
from fusion.advanced.utils.weight_optimizer import ModelPerformance
```

## Entscheidungshilfe: Brauche ich Advanced?

| Frage | Core reicht | Advanced notig |
|-------|------------|----------------|
| Ich will Prompts klassifizieren und routen | Ja | — |
| Ich will Kosten tracken und Statistiken sehen | Ja | — |
| Ich will Evaluation gegen Golden Set laufen | Ja | — |
| Ich will Fusion als MCP-Tool für Agents | — | Ja |
| Ich will Prometheus-Metriken exportieren | — | Ja |
| Ich will Cost-Alerts per Slack/Webhook | — | Ja |
| Ich will Prompts automatisch optimieren | — | Ja |
| Ich will dynamische Modellgewichte | — | Ja |
| Ich will Self-Improvement-Loop | — | Ja |
