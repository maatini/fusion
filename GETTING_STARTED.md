# Getting Started mit Fusion

Fusion ist ein intelligentes System, das deine Anfragen an die besten und günstigsten KI-Modelle weiterleitet.

## Was Fusion für dich tut

1. **Versteht deine Frage** — Komplexität, Kategorie, Risiko, Cost-Budget
2. **Wählt passende Modelle** — Flash für einfach, Self-Critique für mittel, Ensemble+Judge für komplex
3. **Spart Kosten** — Rule-Pre-Filter (30–50 % ohne Classifier-LLM), 2 Cost-Tiers (cheap/strong)

## Quick Start

```bash
cd fusion
devbox shell
export COMMANDCODE_API_KEY="dein-key-hier"
devbox run smoke
devbox run test   # 517 passed (1 skipped), 69.4% Coverage
devbox run classify-demo "Was ist 2+2?"
devbox run fusion-demo "Erkläre den Unterschied zwischen TCP und UDP"
```

## Die 5 Kategorien

| Kategorie | Wofür? | Enthält früher |
|-----------|--------|----------------|
| **coding** | Code, Debugging, große Codebasen | coding + long_context |
| **reasoning** | Mathe, Wissenschaft, allgemeine Fragen | math_science + general |
| **architecture** | System-Design, Agents, Langzeit-Workflows | architecture + agentic |
| **batch** | Massenverarbeitung, repetitive Tasks | high_volume |
| **other** | Fallback | other |

### Cost-Tiers

| Classifier `cost_budget` | Panel-Tier |
|--------------------------|------------|
| `low` | cheap (Flash/Free) |
| `balanced` / `high` | strong (Top-Modelle) |

### Panels & Judge (`komplex`)

Siehe **[README — 5 Kategorien mit 2 Cost-Tiers](./README.md#5-kategorien-mit-2-cost-tiers)** (einzige Human-Referenz für Panel/Judge).

## Routing nach Komplexität

| Komplexität | Pfad |
|-------------|------|
| `einfach` | Single Flash |
| `mittel` | Starkes Modell + Flash Self-Critique |
| `komplex` | Ensemble + Weighted Judge |

## Ausgabe-Felder

- **classification** — inkl. `classification_source` (`rule` oder `llm`)
- **routing** — `use_self_critique`, `use_ensemble`, `category`
- **critique** — bei `mittel`
- **judge** — bei `komplex`
- **total_cost_usd**

## Nächste Schritte

- [docs/WHEN_TO_USE.md](./docs/WHEN_TO_USE.md) — Fusion vs. commandcode CLI
- [docs/workflows.md](./docs/workflows.md) — Architektur-Diagramme
- [docs/INTEGRATION.md](./docs/INTEGRATION.md) — LiteLLM Proxy
- `devbox run eval` — Golden-Set (Legacy-Kategorien werden gemappt)
- `devbox run eval-baseline` — 205 Prompts, erweiterte Metriken → `eval/baseline.json`
- `devbox run eval-compare` — Fusion vs. Single-Baseline + ROI (`--rubric-only` für komplex)