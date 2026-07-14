# Archiv — Fusion pre-Juni 2026 (8-Kategorien-Architektur)

> **VERALTET** — Diese Architektur wurde im Juni 2026 durch **5 Kategorien mit 2 Cost-Tiers** ersetzt.
> **Maßgeblich:** [README.md](../README.md#5-kategorien-mit-2-cost-tiers) + `CATEGORY_CONFIGS` in `src/fusion/config.py`.
> **Alias-Mapping:** `TASK_TYPE_ALIASES` in `config.py` mappt alte Namen auf die neuen.

## Historische 8 Kategorien (bis Mai 2026)

| Kategorie      | Beschreibung                          |
|----------------|---------------------------------------|
| coding         | Code, Debugging, Refactoring          |
| architecture   | System-Design, große Entwürfe         |
| math_science   | Mathematik, formale Beweise, STEM     |
| long_context   | Große Codebasen, viele Dateien        |
| high_volume    | Batch, repetitive Verarbeitung        |
| agentic        | Autonome Agents, Multi-Step-Pläne     |
| general        | Allgemeine Fragen, Wissen             |
| other          | Fallback                              |

## Mapping 8 → 5 (Juni 2026)

| Alt              | Neu            | Grund                                    |
|------------------|----------------|------------------------------------------|
| coding           | coding         | identisch                                |
| architecture     | architecture   | identisch (Premium Judge bleibt)         |
| math_science     | reasoning      | merge mit general (same cost profile)    |
| long_context     | coding         | merge mit coding (Modelle überschneiden) |
| high_volume      | batch          | rename (klarer)                          |
| agentic          | architecture   | merge (beides komplex, ähnliche Panels)  |
| general          | reasoning      | merge mit math_science                   |
| other            | other          | identisch                                |

## Historische 3 Cost-Tiers (budget/balanced/quality)

Wurden vereinfacht zu **2 Tiers** (`cheap`/`strong`):

| Classifier `cost_budget` | Alt (3 Tiers) | Neu (2 Tiers) |
|--------------------------|---------------|----------------|
| `low`                    | budget        | cheap          |
| `balanced`               | balanced      | strong         |
| `high`                   | quality       | strong         |

Grund: `balanced` und `quality` nutzten meist die gleichen Modelle; 2 Tiers reduzieren Komplexität ohne Qualitätsverlust.

## Historische Slice-Referenzen (pre-Juni 2026)

- **Slice 2 (Classifier):** Klassifizierte ursprünglich in 8 Task-Typen mit 3 Cost-Tiers
- **Slice 3 (Routing):** `get_routing()` hatte 3 Panel-Tiers (budget/balanced/quality) — jetzt 2 (cheap/strong)
- **Slice 4 (Ensemble):** Premium-Judge (Claude Opus) für `agentic` + `architecture` — jetzt nur `architecture`
- **TASK_PANELS:** Legacy-Wrapper für 8-Kategorie-Panels, wurde mit der 5-Kategorie-Vereinheitlichung komplett entfernt
- **SUPPORTED_TASK_TYPES:** Von `list(TASK_TYPE_ALIASES.keys())` auf `set(CATEGORY_CONFIGS) | set(TASK_TYPE_ALIASES)` umgestellt

---

*Archiviert: Juni 2026 — Teil von Slice 10 (Doku-Cleanup) und Slice 17 (Aufräumen).*
