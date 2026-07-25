# Changelog

All notable changes to the Fusion Workflow project.

## [Unreleased]

### Slice 23 — P1 Packaging + CLI + FusionResult

- **Packaging:** Basis-Deps nutzen `litellm` **ohne** `[proxy]`; `prisma` + `litellm[proxy]` → Extra `fusion[proxy]`
- **`fusion[advanced]`** hängt an `fusion[proxy]` + `mcp[cli]`
- **Devbox:** `setup-core`, `setup-proxy`; `setup` toleriert fehlendes Prisma
- **Dockerfile** Proxy-Image: `uv sync --extra proxy`
- **`FusionResult` / `RoutingInfo` / `CostEstimate`** in `src/fusion/core/models.py` (Pydantic); `run_fusion` validiert intern, liefert weiter `dict`
- **`estimate_run()`** + CLI `fusion estimate` — Routing/Kosten ohne Antwort (default zero-LLM, `--classify` optional)
- **CLI `fusion run`:** `--force-complexity`, `--json`, `--quiet`
- Re-Exports: `estimate_run`, `FusionResult`, `CostEstimate` aus `fusion`
- Tests: `tests/test_models_and_estimate.py` + CLI-Erweiterungen

### Slice 22 — Quality Gates (P0): CI, Coverage, Marker, Golden-Set

- **CI:** `.github/workflows/ci.yml` — ruff, format-check, mypy, pytest (`not integration`)
- **Pre-commit:** `.pre-commit-config.yaml` (ruff + mypy on pre-push)
- **Coverage-Gate:** `fail_under` 55 → **65** (Ziel weiter 75+)
- **Pytest-Marker:** `test_integration.py` doppeltes `pytestmark` behoben (`core` + `integration`)
- **CLI-Tests:** `tests/test_cli.py`, `tests/test_weight_optimize_cli.py` (0%-Scripts/CLI abgedeckt)
- **Golden Set:** `eval/golden.jsonl` — Legacy-Kategorien auf 5 kanonische normalisiert (29 Einträge; `legacy_category` erhalten)
- **Golden-Integritätstests:** `tests/test_golden_set.py`
- **Docs:** Umlaute in `docs/CORE_VS_ADVANCED.md` korrigiert

### Slice 21 — Fusion Core Split (schlanker Kern + optionale Advanced-Features)

- Trennung: `src/fusion/core/` (Kern, 80% Nutzung) + `src/fusion/advanced/` (MCP, Alerts, Self-Improve, Weights etc.)
- `pyproject.toml`: `[core]` und `[advanced]` Optional-Extras (`uv sync --extra core` nutzbar ohne Devbox/mcp)
- `fusion[advanced]` erfordert `mcp[cli]`
- Core-Imports via `from fusion import ...` backward-kompatibel durch Re-Exports
- Devbox: `test-core`, `test-advanced`; Tests mit `@pytest.mark.core` / `@pytest.mark.advanced`
- `docs/CORE_VS_ADVANCED.md` — vollständige Aufteilung + Migrationsguide
- CLAUDE.md / PLAN.md / README.md aktualisiert
- Dynamische Gewichte fallen auf DEFAULT_WEIGHTS zurück bei reiner Core-Nutzung
- Alle 517 Tests (1 skipped) weiterhin grün

### Slice 20 — Feedback-gesteuerte dynamische Gewichte

- `src/fusion/utils/weight_optimizer.py` + `src/fusion/scripts/weight_optimize.py` (Advanced)
- EMA-Gewichtsanpassung (`alpha=0.3`) aus `fusion_runs.jsonl` + `fusion_feedback.jsonl`
- `config/dynamic_weights.json` Persistenz + 60s Cache in `config.py` (`get_model_weight`)
- CLI: `weight-optimize analyze|apply|show` mit `--dry-run`, `--force`
- Safety-Bounds, Min-Samples, Category-spezifische Keys
- Integration in `self_improve`, `self_refine`, `fusion_engine`
- 24 neue Tests; `devbox run weight-optimize analyze --last-days 30`
- 517 Tests (1 skipped), 69.4% Coverage

### Slice 19 — Automatisierter Self-Improvement Loop

- Neuer zentraler Orchestrator: `devbox run self-improve` (mit `--apply`, `--yes`, `--dry-run`)
- Mini-A/B-Testing vor Prompt-Änderungen (kurzer Eval-Lauf, nur positives ROI wird angewendet)
- Backup + Rollback für alle Prompts (`self-improve rollback`)
- Integration Feedback-Stats (`compute_feedback_stats`)
- 27 neue Tests (CLI, A/B, Rollback); `prompt_optimizer` um Flags erweitert
- Reduktion manueller Prompt-Tuning-Arbeit ≥60%
- Docs: `docs/PROMPT_OPTIMIZATION.md` aktualisiert
- 480+ Tests

### Slice 18 — Erweiterte Evaluation & Golden Set + Hybrid Scoring

- Golden Set auf **205 Prompts** erweitert (gute Verteilung über 5 Kategorien + 3 Komplexitätsstufen, DE/EN)
- `eval_rubric.py`: Hybrides Scoring — Keyword + Embedding-Similarity (LiteLLM) + optional LLM-Judge für komplex
- `devbox run eval-regression` — CI-tauglich, bricht bei Qualitätsrückgang ab (Exit 1)
- Erweiterte Reports (Score-Buckets, Weak Categories, Complexity Mismatches)
- `devbox run eval-baseline`, `--rubric-only` etc.
- 19 neue Tests (`test_eval_rubric.py`, `test_eval.py`)
- `docs/PROMPT_OPTIMIZATION.md` erweitert
- 453 Tests, Coverage ~74%

### Slice 17 — Aufräumen & DeepSeek V4 Pro Optimierungen

- **PLAN.md Legacy bereinigt** — 8-Kategorie-Historie in `docs/ARCHIVE_2026-05.md` ausgelagert
- **Veraltete Referenzen** in `config.py`, `GETTING_STARTED.md`, `docs/workflows.md` korrigiert
- **`docs/DEEPSEEK_V4_PRO.md`** — Best Practices (Caching, Temperature, Routing-Präferenzen, Prompt-Style)
- **`DEFAULT_WEIGHTS`** auf DSv4P-Primacy ausgerichtet (Gewicht 1.9, Kommentare + Diagramme aktualisiert)
- **Docs** — Testzahlen (428), Coverage (77%), Kategorien (5) überall konsistent
- **Bilder & Diagramme** — `scripts/generate_docs_diagrams.py` + SVGs/JPGs aktualisiert (Gewichte, Model-Namen)
- **Doku-Updates** — DEEPSEEK_V4_PRO.md, CHANGELOG, Generator + alle referenzierten Bilder auf 1.9 / aktuelle Panels
- **Redundante Dateien entfernt** — docs/ANALYSE_BEFUNDE.md, SESSION_2026-06-21.md, EVAL_AUSWERTUNG.md, EVAL_WORTH_IT_PLAN.md, STRATEGY_PLAN.md (Meta-Notizen; Inhalte in PLAN/CHANGELOG/ARCHIVE konsolidiert)
- **Redundante Beschreibungen** — Veralteter Kommentar zu `worker_models` in config.py entfernt; PLAN.md Links zu alten Strategie-Docs bereinigt
- **CHANGELOG** — Slices 12–17 ergänzt

### Slice 16 — MCP Server Wrapper + Self-Refinement

- `src/fusion/scripts/mcp_server.py` — FastMCP-Server mit 3 Tools: `fusion_run`, `fusion_run_detailed`, `fusion_submit_feedback`
- `src/fusion/scripts/self_refine.py` — Self-Analysis via DeepSeek V4 Pro, schlägt Prompt-/Routing-Änderungen vor
- Transport: stdio (Claude Desktop, Cursor kompatibel) · HTTP optional via `examples/mcp_client_example.py`
- `RunFeedback` dataclass + `append_feedback()` / `load_feedback()` / `compute_feedback_stats()` in `cost_tracker.py`
- Feedback in `fusion_feedback.jsonl` gespeichert
- `docs/INTEGRATION.md` — MCP-Sektion mit Claude Desktop/Cursor Konfiguration
- `tests/test_mcp_server.py` (7 Tests) + `tests/test_slice16.py` (10 Tests) + Feedback-Tests in `cost_tracker`
- 428 Tests, Coverage **77%**

### Slice 15 — Production Readiness

- `docker-compose.yml` mit 3 Profilen, Resource Limits, Healthchecks, Log-Rotation
- `monitoring/` — Prometheus-Konfig, 6 Alerts, 14-Panel-Grafana-Dashboard
- `src/fusion/scripts/metrics_exporter.py` — 15 Prometheus-Metriken aus `fusion_runs.jsonl`
- `src/fusion/scripts/cost_alert.py` — Slack/Webhook-Cost-Alerting (2 Schwellwerte)
- `Dockerfile.metrics` — Minimal-Image für Metrics-Exporter
- `k8s/deployment.yaml` — Deployment + Service + ConfigMap/Secret
- `helm/fusion/` — Vollständiger Helm-Chart (Chart, values, 3 templates)
- `docs/PRODUCTION.md` — Deployment, Monitoring-Setup, Runbook, Security, Go-Live-Checkliste
- `tests/test_slice15.py` — 24 Tests (CostAlert + MetricsExporter)
- Devbox-Skripte: `metrics-exporter`, `cost-alert`, `docker-build-metrics`
- 402 Tests, Coverage **75%**

### Slice 14 — Automatisierter Prompt-Optimierungs-Loop

- `src/fusion/scripts/prompt_optimizer.py` (248 Zeilen) mit drei Kommandos: `analyze`, `optimize`, `verify`
- `devbox run prompt-analyze` — Analysiert Worst-Performer aus eval-Report
- `devbox run prompt-optimize` — Diagnose + Verbesserungsvorschläge (optional `--auto`)
- `devbox run prompt-verify` — Zeigt aktuelle Rubric-Scores und ROI-Summary
- `docs/PROMPT_OPTIMIZATION.md` — vollständige Doku des Loops
- `tests/test_prompt_optimizer.py` — 11 Tests (CLI, Core, Backup)
- **Prompt-Änderungen:** Classifier — 7 Few-Shot-Beispiele, Security/Audit-Regeln; Judge — auf 5 Kategorien vereinfacht, Cost-First-Logik
- Backups in `prompts/_backups/`

### Slice 13 — Verbesserte Cost-Estimation & CLI-Pfad

- `RunRecord` erweitert um `cost_estimation_method`, `estimated_char_count`, `estimated_token_count`
- `estimate_tokens()` mit kalibriertem chars/token-Ratio aus historischen Runs
- `_get_calibrated_chars_per_token()` mit Caching
- `calibrate_cost_model()` lernt aus `fusion_runs.jsonl`
- `_detect_estimation_method()` unterscheidet `api_usage` / `model_weight` / `cli_heuristic` / `zero`
- `devbox run cost-calibrate` mit Rich-formatted + JSON Output
- Per-Model-Accuracy-Reporting (ModelWeight vs tatsächliche Kosten)

### Slice 12 — Test-Coverage auf 75%+ bringen

- 378 Tests, Coverage **76%** (über Ziel von 75%)
- Neue Testdateien: `tests/test_cost_tracker.py`, `tests/test_property_routing.py`, `tests/test_prompt_optimizer.py`
- Property-Based-Tests für Routing (`test_property_routing.py`)
- Integrationstests (`test_integration.py`)
- Pre-Filter Edge-Cases abgedeckt · Cost-Optimization-Pfade getestet

### Slice 10–11 — Doku-Wahrheit & Positionierung

- **Single Source of Truth:** Panel/Judge nur in README + `CATEGORY_CONFIGS`; andere Docs verlinken
- **PLAN.md:** Archiv-Banner für 8-Kategorie-Historie
- **`docs/WHEN_TO_USE.md`:** Fusion vs. commandcode CLI Entscheidungsmatrix
- `TASK_PANELS` als deprecated markiert; inaktive Modelle in `DEFAULT_WEIGHTS` gekennzeichnet

### Slice 9 — Eval-Compare (A/B + ROI)

- `devbox run eval-compare` — Fusion vs `single_cheap` / `single_strong` / `single_oracle`
- `fusion/eval_rubric.py` — keyword rubric scoring + `ensemble_roi` summary
- Reports: `eval/compare_report.md` + JSON; example in `eval/compare_report.example.md`
- Tests: `test_eval_rubric.py`, `test_eval_compare.py` (mocked)

### Slice 8 — Eval-Baseline (Strategie-Phase)

- Golden Set auf **50 Prompts** erweitert (12× `komplex` mit `quality_rubric`)
- Neue Metriken: `prefilter_hit_rate`, `path_distribution`, `avg_cost_by_path`, `judge_optimization_rate`, `self_critique_rate`
- `fusion/eval_metrics.py` + `tests/test_eval.py` (ohne Live-LLM in CI)
- `devbox run eval-baseline` → `eval/baseline.json` + `eval/report.md`
- Referenz-Schema: `eval/baseline.example.json`

### Judge- & Panel-Optimierung (Kosten)

- **coding / other:** Standard-Judge → DeepSeek Pro (statt Qwen 3.7 Max)
- **reasoning Strong-Tier:** Pro + GLM-5.1 + Qwen Plus (statt Pro + Qwen Max + Nemotron); Qwen Max nur noch als Judge
- **architecture / batch:** unverändert
- Geschätzte Einsparung bei `komplex`: ~30–40 % (coding/other), ~30 % Panel (reasoning)
- Doku: README, PLAN, GETTING_STARTED, workflows, INTEGRATION, `judge_weighted_prompt.txt`

### commandcode API-Routing-Fix

- `COMMANDCODE_API_KEY` → REST-API (`provider/v1`) statt CLI-only
- Legacy-Base `https://api.commandcode.ai/v1` wird automatisch auf `/provider/v1` normalisiert
- Klarere Fehlermeldungen bei Auth/404

### Dokumentation synchronisiert (Juni 2026)

- README, PLAN, workflows.md, INTEGRATION.md, CLAUDE.md, judge_prompt auf 5 Kategorien / 2 Tiers / Self-Critique
- Architektur-Diagramme (`docs/*.jpg`, `fusion.jpg`) neu generiert

### 5 Kategorien + 2 Cost-Tiers (Vereinfachung)

- **Kategorien 8→5:** `coding`, `reasoning`, `architecture`, `batch`, `other` (Legacy-Namen via `TASK_TYPE_ALIASES`)
- **Cost-Tiers 3→2:** `cheap` / `strong` (Classifier `low` → cheap, `balanced`/`high` → strong)
- Classifier-Prompt und `CATEGORY_CONFIGS` konsolidiert; Eval vergleicht Kategorien über `resolve_category()`

### Self-Critique für `mittel` (Vereinfachung)

- **`mittel`** nutzt jetzt **1 starkes Modell + Flash Self-Critique** statt 2-Modell-Ensemble + Judge
- Neues Prompt-Artefakt: `prompts/self_critique_prompt.txt`
- `RoutingDecision.use_self_critique` + `critique_model`; Ergebnis-Feld `critique` in `run_fusion()`
- **`komplex`** bleibt bei vollem Ensemble + Weighted Judge

### Pre-Filter vor Classifier

- **`classify_with_prefilter()`** — `get_quick_complexity()` läuft vor dem Classifier-LLM; bei Treffer synthetische `ClassificationResult` mit `classification_source: rule`
- **`get_quick_task_type()` / `get_quick_cost_budget()`** — regelbasierte Kategorie- und Budget-Heuristiken für Pre-Filter-Treffer
- **`fusion_engine.run_fusion()`** nutzt Pre-Filter standardmäßig; `force_complexity` erzwingt weiterhin LLM-Classifier
- **`classify-demo`** nutzt ebenfalls Pre-Filter
- 10 neue Tests (110 total), `classifier.py` 100 % Coverage

### Documentation & Diagrams

- **Architecture diagrams regenerated** — `docs/*.jpg` und `fusion.jpg` aus versionierten SVG-Quellen (`scripts/generate_docs_diagrams.py`)
- **docs/workflows.md** — erweitert um Cost-Tier-Mapping, Routing-Tabelle, Diagramm-Regenerierung
- **README, GETTING_STARTED, INTEGRATION, PLAN, CLAUDE.md** — Testzahlen (100 Tests, 64% Coverage), Terminologie (`low`/`balanced`/`high` vs. budget/balanced/quality) synchronisiert
- **extended-fusion.jpg** — veraltete Legacy-Darstellung (GPT/Claude-Panels) durch aktuelle commandcode-Architektur ersetzt
- Duplikate in GETTING_STARTED.md und PLAN.md entfernt

## [0.2.0] — 2026-06-15

### Cost-Aware Ensemble Selection + All commandcode Models

**Major upgrade:** Tiered cost-aware model panels (budget/balanced/quality) + full commandcode model lineup.

- **Cost-Aware Category Configs** — Jede Kategorie hat jetzt drei Cost-Tiers (budget/balanced/quality) mit spezifischen Modell-Panels pro Tier
- **Tiered Ensemble Selection** — `get_panel(category, budget)` wählt automatisch das passende Modell-Set basierend auf dem Cost-Budget
- **All commandcode Models** — Vollständige Integration aller verfügbaren commandcode.ai Modelle (DeepSeek V4 Pro/Flash, Qwen 3.7 Max/Plus, GLM-5.1/5, MiMo V2.5 Pro, Kimi K2.7 Code, MiniMax M3/Free, Nemotron 3 Ultra, Step 3.7/3.5 Flash)
- **Security: .env taboo** — `.env`-Dateien sind verboten; API-Keys ausschließlich im Shell-Profil (`~/.zshrc`)

## [0.1.0] — 2026-06-15

### Initial Release: Slices 0–7 Complete

**Vertical Slices 0–7 implemented and tested.** The system is end-to-end runnable via `devbox run` with 100 tests, 64% coverage.

### Slice 0 — Devbox Setup & Skeleton
- Reproducible devbox environment with Python 3.12, uv, all dependencies
- Project structure: `src/fusion/`, `tests/`, `prompts/`, `config/`, `docs/`
- CI gate: `devbox run ci` (format, lint, typecheck, test)
- MIT License

### Slice 1 — LiteLLM + commandcode.ai Connectivity
- Central LLM module (`src/fusion/llm.py`): `call_model`, `call_many`
- Support for commandcode CLI path and litellm routing path
- Cost tracking (`cost_usd`) and structlog logging
- `devbox run smoke` connectivity check

### Slice 2 — Classifier Service
- Prompt classifier using DeepSeek V4 Flash
- Classification into 8 task types + complexity + risk level + confidence
- Rule-based pre-filter for obvious cases (30–50% short-circuit rate)
- `devbox run classify-demo` interactive demo

### Slice 3 — Hybrid Routing + Single-Model Path
- Category-specific routing with model panels
- Single-model fast path for "einfach" (simple) prompts
- `devbox run fusion-demo` end-to-end runs

### Slice 4 — Weighted Ensemble + Hybrid Judge
- Multi-model ensembles for "mittel" and "komplex" prompts
- Category-specific model panels with weights
- Hybrid judge: standard (Qwen 3.7 Max) and premium (Claude Opus 4.8)
- Premium judge trigger: category in {architecture, agentic} + risk=high + confidence≥0.7

### Slice 5 — Observability & Cost Tracking
- JSONL run log with per-run costs, latency, classification metadata
- Cost guard: warns on runs exceeding $0.05
- `devbox run stats` aggregated statistics by category and complexity

### Slice 6 — LiteLLM Proxy + Docker + Integration
- LiteLLM proxy via `devbox run litellm-proxy` on port 28183
- Docker Compose with LiteLLM service on port 4000
- Integration docs for Claude Code, OpenCode, Pi-Agent, custom OpenAI SDK clients
- `devbox run proxy-test` proxy health check

### Slice 7 — Evaluation Harness
- `devbox run eval` runs golden prompts through the system
- Reports classifier accuracy, costs, and latency per category
- A/B cost simulation mode

### Models Configured
- 13+ model entries across commandcode.ai and OpenRouter fallbacks
- 8 task type categories: coding, architecture, math_science, long_context, high_volume, agentic, general, other

### Documentation
- README.md with badges, architecture overview, quick start
- PLAN.md with full vertical-slice roadmap and architecture
- GETTING_STARTED.md beginner-friendly guide
- docs/INTEGRATION.md proxy integration guide
- docs/workflows.md visual workflow diagrams
- CLAUDE.md project rules for AI-assisted development

---

## Versioning

This project follows [Semantic Versioning](https://semver.org/). The version is defined in `pyproject.toml` and exported as `fusion.__version__`.

### Key Metrics (v0.3.0 — Slices 12–17 complete)
- **Tests:** 428 passing, 0 failing
- **Coverage:** 77% (threshold: 55%)
- **Test files:** 14 (all modules + integration + property-based + Slice 15/16)
- **Source modules:** 6 core + 7 scripts (classify_demo, cost_alert, cost_calibrate, eval, eval_compare, fusion_demo, mcp_server, metrics_exporter, prompt_optimizer, self_refine, smoke, stats) + 3 utils + init
- **Categories / Cost tiers:** 5 / 2 (cheap/strong)
- **Deployment:** Docker Compose (3 profiles), K8s manifest, Helm chart
- **MCP:** 3 tools via stdio, self-refinement loop, feedback collection

### Key Metrics (Slices 18–21 complete, current)
- **Tests:** 517 passed (1 skipped)
- **Coverage:** 69.4% (threshold: 55%, target 75%+)
- **Golden Set:** 205 Prompts (hybrid scoring)
- **Core/Advanced split:** Core standalone via `uv sync --extra core`; Advanced optional (MCP, alerts, self-improve, dynamic weights)
- **Features:** Eval regression, Self-Improvement Loop (A/B + rollback), Dynamic Weights (EMA), 5 Kategorien + 2 Tiers + Pre-Filter + Self-Critique
- **Scripts:** `self-improve`, `weight-optimize`, `eval-regression`, `prompt-*`, full `devbox run --list`
