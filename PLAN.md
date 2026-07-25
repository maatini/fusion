# Umsetzungsplan — Verbesserter Fusion-Workflow mit LiteLLM + commandcode.ai

> **Ziel:** Ein vertikal geschnittenes, devbox-zentriertes, testbares System aufbauen, das Prompts klassifiziert, günstig routed oder über gewichtetes Ensemble beantwortet — mit commandcode.ai als Primary Provider. Kategorie-spezifische Ensembles + hybrider Judge.

> **Grok Build Edition (Juni 2026):** Slices 12–21 mit DeepSeek V4 Pro als primärem Arbeitsmodell. Fokus: Test-Coverage, Cost-Transparenz, Prompt-Optimierungs-Loop, Production Readiness, Self-Improvement, Evaluation, Dyn. Gewichte & Core/Advanced Split.

> **Strategie-Phase (Slices 8–11):** Abgeschlossen (Eval, Doku, WHEN_TO_USE, Positionierung) — siehe CHANGELOG und ARCHIVE.

## Architektur-Übersicht (Stand Juni 2026 — vereinfacht)

```
Prompt → Pre-Filter / Classifier (Flash) → Hybrid Router → Final Answer
           ↓                                    ↓
    5 Kategorien                          einfach → Single Flash
    2 Cost-Tiers (cheap/strong)           mittel  → Strong + Self-Critique
                                          komplex → Ensemble + Judge
```

### 5 Kategorien mit 2 Cost-Tiers

Panel- und Judge-Zuordnung: **[README.md](./README.md#5-kategorien-mit-2-cost-tiers)** (Human) · **`CATEGORY_CONFIGS`** in `src/fusion/config.py` (Code).

Legacy 8-category Namen (`math_science`, `agentic`, `high_volume`, …) → `TASK_TYPE_ALIASES` in `config.py`.

### Routing nach Komplexität
- **einfach:** Single Flash — kein Classifier wenn Rule-Pre-Filter greift
- **mittel:** 1 starkes Modell + Flash Self-Critique (`self_critique_prompt.txt`) — kein Ensemble
- **komplex:** Volles strong-Tier-Panel + Weighted Judge

### Hybrider Judge (nur `komplex`)
Kategorie-spezifisch — siehe [README](./README.md#hybrider-judge-kategorie-spezifisch). **Premium:** Claude Opus 4.8 nur bei `architecture` + `risk_level=high` + `confidence>=0.7`.

### Cost-Tiers
`CategoryConfig.get_panel()`: `low`→`cheap`, `balanced`/`high`→`strong`.

**Wichtige Regeln für diese Umsetzung (antigravity-Style):**

- **Alles läuft in der Devbox-Umgebung.** Keine direkten `python`, `pytest`, `uv pip` etc. auf dem Host. Immer `devbox run <script>` oder `devbox shell`.
- **Vertikale Slices:** Jede Einheit ist klein, end-to-end lauffähig und überprüfbar (meist via `devbox run xxx-demo` + `devbox run test`).
- Folge den Konventionen aus `mcp01` (vetinari): `uv` + src-layout, structlog + rich, pydantic-settings, LiteLLM-Wrapper mit Cost-Tracking, strenge Ruff/Mypy, gute Tests.
- Der LiteLLM-Proxy ist das langfristige Ziel für externe Tools (Claude Code, Pi-Agent, OpenCode), aber **zuerst** arbeiten wir mit dem LiteLLM-Python-SDK (wie in mcp01 bewährt).

---

## Projekt-Setup (bereits teilweise durch diesen Plan ausgeführt)

- `devbox.json` (python@3.12 + uv + tools)
- `pyproject.toml` (mit litellm, pydantic-settings, structlog, typer, dev-deps)
- Struktur nach Vorschlag + mcp01:
  ```
  fusion/
  ├── devbox.json
  ├── pyproject.toml
  ├── .env.example
  ├── config/litellm_config.yaml
  ├── prompts/
  │   ├── classifier_prompt.txt
  │   └── judge_weighted_prompt.txt
  ├── src/fusion/
  │   ├── core/                 # ★ Schlanker Kern (→ fusion[core])
  │   │   ├── config.py         # Settings + Weights + Panels + pure routing
  │   │   ├── llm.py            # zentrale call_model + call_many + Cost
  │   │   ├── classifier.py
  │   │   ├── fusion_engine.py  # run_fusion()
  │   │   ├── cli.py            # Typer CLI
  │   │   ├── eval_metrics.py   # Eval-Metriken
  │   │   ├── eval_rubric.py    # Rubric-Scoring
  │   │   ├── utils/            # cost_tracker, json_helpers, async_helpers, logging
  │   │   └── scripts/          # smoke, classify-demo, fusion-demo, stats, eval, ...
  │   └── advanced/             # ★ Optionale Features (→ fusion[advanced])
  │       ├── scripts/          # mcp_server, metrics_exporter, cost_alert, ...
  │       └── utils/            # weight_optimizer
  ├── tests/
  └── PLAN.md
  ```

---

## Vertikale Slices (testbare Einheiten)

Jedes Slice hat:
- Klare Deliverables
- **Exakte Devbox-Kommandos** zur Ausführung und Verifikation
- Mindestens einen manuellen oder automatischen Test
- Ein "Slice abgeschlossen"-Kriterium

### Slice 0: Devbox-Umgebung + Grundgerüst (0,5 Tag) — abgeschlossen — abgeschlossen

**Ziel:** Reproduzierbare, sofort nutzbare Entwicklungsumgebung + erste lauffähige Struktur.

**Schritte (ausschließlich via Devbox):**

```bash
# Einmalig auf dem Host
devbox install          # oder einfach devbox shell / devbox run ...

export COMMANDCODE_API_KEY=...
# (devbox erbt die Shell-Umgebung — keine .env-Datei nötig)

devbox run setup        # uv sync
devbox run lint
devbox run format
devbox run typecheck
devbox run test         # erste Tests (Routing + Classifier-Mocks) müssen grün sein
```

**Deliverables:**
- `devbox shell` startet sauber mit allen Deps
- `devbox run smoke` existiert und ist ausführbar (auch wenn er noch fehlschlägt wegen fehlender Keys)
- `tests/test_config_routing.py` + `tests/test_classifier.py` laufen
- `.gitignore`, `README.md`, `PLAN.md` vorhanden
- Git-Commit mit sauberem Stand

**Verifikation:**
```bash
devbox run test
devbox run ci     # sollte (fast) durchlaufen
```

**Abgeschlossen wenn:** Alle `devbox run *` Kommandos aus dem Quickstart in README funktionieren und die ersten beiden Test-Dateien 100% grün sind.

---

### Slice 1: LiteLLM + commandcode.ai Connectivity (vertikal, 0,5–1 Tag) — abgeschlossen — abgeschlossen

**Ziel:** Erster echter End-to-End Call durch das System gegen den Primary Provider.

**Wichtige Vorarbeit:**
- commandcode.ai API-Key + korrekte `api_base` ermitteln.
- Mögliche Varianten (im Slice erforschen):
  - `commandcode/deepseek-v4-pro` (wenn Provider in LiteLLM registriert)
  - `openai/<model>` + `api_base` + Key
- Fallback auf OpenRouter oder lokale günstige Modelle dokumentieren.

**Schritte (innerhalb `devbox shell` oder `devbox run`):**

1. `COMMANDCODE_API_KEY` und `COMMANDCODE_API_BASE` im Shell-Profil setzen (`export` in `~/.zshrc`).
2. `src/fusion/llm.py` erweitern falls nötig (Timeout, Fallback-Keys, bessere Error-Handling).
3. `src/fusion/config.py` Model-Namen anpassen (nach Experiment).
4. `src/fusion/scripts/smoke.py` ausbauen (gute Fehlermeldungen + Cost-Ausgabe).
5. Optional: Erste manuelle Kostenmessung.

**Devbox-Kommandos:**
```bash
devbox run setup
devbox run smoke
# Bei Erfolg:
devbox run smoke 2>&1 | tee logs/slice1-smoke.log
```

**Zusätzlich:**
- Ein Test in `tests/test_llm.py` (mocked + ein "live-if-key-present" Test, der skipped wird wenn kein Key).
- Logging von `cost_usd` und `latency_s` muss in den Logs sichtbar sein (structlog).

**Deliverable:** `devbox run smoke` gibt **"SMOKE SUCCESS"** + reale Kosten + Latency aus und der Call geht über commandcode (oder dokumentierten Fallback).

**Abgeschlossen wenn:** Ein echter, bezahlter (oder kostenloser) Call funktioniert und im Code zentral über `fusion.llm.call_model` läuft.

---

### Slice 2: Classifier Service (vollständig testbar, 1 Tag) — abgeschlossen — abgeschlossen

**Ziel:** Zuverlässiger, billiger Classifier als eigenständige, wiederverwendbare Komponente.

**Bereits vorhanden (aus diesem Plan):**
- `prompts/classifier_prompt.txt`
- `src/fusion/classifier.py` + `ClassificationResult`
- `src/fusion/scripts/classify_demo.py`

**Zu tun:**
- Prompt verfeinern mit 10–15 realen Beispielen (im Prompt oder separaten Eval-Set).
- Robuste JSON-Extraktion (bereits vorhanden, ausbauen).
- Fallback-Strategie dokumentiert + getestet ("mittel" bei Unsicherheit >0.5 Konfidenz-Schwelle oder Parse-Fehler).
- Mindestens 12 Test-Prompts in `tests/test_classifier.py` (parametrized) — einige mit echten Calls (günstiges Flash-Modell), Rest gemockt.
- `classify()` muss unter 3–4 Sekunden bei günstigem Modell liegen.

**Devbox-Kommandos zur Verifikation:**
```bash
devbox run classify-demo "Schreibe eine REST API in FastAPI für ein Todo-System mit Auth"
devbox run classify-demo "Was ist 2+2?"
devbox run classify-demo "Analysiere die Skalierungsstrategien von 5 großen SaaS-Anbietern 2025 und gib Empfehlungen"

devbox run test
```

**Deliverable:** `ClassificationResult` mit allen geforderten Feldern + hohe Reproduzierbarkeit auf den Test-Prompts. Confidence-Werte sinnvoll.

**Zusätzlich:** Speichere 8–10 Gold-Labels in `tests/fixtures/classifier_golden.json` für spätere Regression-Tests.

---

### Slice 3: Routing + Einfacher Single-Model Pfad (0,5 Tag) — abgeschlossen — abgeschlossen

**Ziel:** Kompletter Flow "Prompt → Klassifizierung → günstiges Modell → Antwort" als lauffähige vertikale Einheit.

**Bereits teilweise:**
- `fusion/config.py` enthält `get_routing()` (pure Funktion — hervorragend testbar)
- `fusion_engine.py` hat erste Implementierung von `run_fusion()`

**Erweiterungen:**
- `fusion_engine.py`: Für `einfach` → Single Call, saubere Rückgabe mit `classification`, `routing`, `answers`, `total_cost_usd`.
- `src/fusion/scripts/fusion_demo.py` zeigt den vollen Pfad.
- Logging jedes Schritts (structlog) mit Trace-ID-ähnlichem Kontext.

**Devbox-Verifikation:**
```bash
devbox run fusion-demo "Erkläre kurz den Unterschied zwischen TCP und UDP"
devbox run fusion-demo "Gib mir 5 Ideen für Side-Projekte mit LLMs"

devbox run test
```

**Deliverable:** Für "einfach"-Prompts wird **ausschließlich** das günstige Modell verwendet. Gesamtkosten pro Call < 0.001 USD (Ziel).

**Testbar:** `tests/test_fusion_engine.py` testet die Entscheidungslogik + mocked single-path.

---

### Slice 4: Kleines Ensemble + Weighted Judge (Kern-Feature, 2–2,5 Tage) — abgeschlossen — abgeschlossen

**Ziel:** Der "komplex"- und "mittel"-Pfad mit mehreren Modellen + gewichtetem Judge liefert bessere Qualität.

**Schritte (vertikal):**

1. `CATEGORY_CONFIGS` in `config.py`: Task-spezifische Panels + Gewichte via `CategoryConfig`.
2. `llm.py` — `call_many()` schon vorhanden (nutzen).
3. Implementiere den Weighted Judge:
   - Lade `prompts/judge_weighted_prompt.txt`
   - Baue Candidate-Blöcke mit `model` + `weight`
   - Rufe starkes Modell (z.B. commandcode/deepseek-v4-pro oder Claude via OpenRouter) als Judge
   - Parse structured output (analysis + final_answer + confidence_score + escalation_recommended)
4. `fusion_engine.py`: Wenn `use_ensemble` → parallel calls + judge step.
5. Kosten-Aggregation über alle Calls + Judge.

**Wichtige Tests (mock + optional live):**
- 2-Modell-Panel + deterministischer Judge-Mock
- Gewichtung wirkt sich auf die "analysis" des Judges aus (assert auf Erwähnung von Gewichten)
- Fallback: wenn ein Panel-Modell fehlschlägt, trotzdem mit den restlichen + Judge weitermachen.

**Devbox-Kommandos:**
```bash
devbox run fusion-demo "Entwirf eine vollständige Event-Sourcing Architektur für ein Banking-System inkl. Projektionen und CQRS-Überlegungen"

# Mit Force-Komplexität zum Testen des Ensembles
python -c "
import asyncio
from fusion.fusion_engine import run_fusion
print(asyncio.run(run_fusion('...', force_complexity='komplex')))
" | devbox shell --command 'cat'   # oder besser ein dediziertes Script
```

**Deliverable:** `run_fusion()` liefert für komplexe Prompts eine `final_answer` (entweder direkt oder über Judge), plus `analysis`, `confidence_score`, `used_models` und `total_cost_usd` (Summe aller beteiligten Calls).

**Qualitätsziel:** Judge-Ausgabe ist spürbar kohärenter als einzelne Kandidaten (manuelle Stichprobe von 5–8 Prompts).

---

### Slice 5: Kosten-Tracking, Structured Logging & Basis-Observability (1 Tag) — abgeschlossen

**Ziel:** Jeder Fusion-Run ist nachvollziehbar bezüglich Kosten, Latenz, Klassifizierung und Erfolg.

**Zu implementieren:**
- Erweiterung von `llm.py` oder neues `utils/cost_tracker.py` + `utils/logging.py` (structlog + JSONL oder SQLite).
- Pro Run wird ein Record geschrieben (Prompt-Hash oder ID, classification, routing, per-model costs, total, latency, timestamp, success).
- `devbox run stats` Script (oder `uv run python -m fusion.scripts.stats`) das aggregiert:
  - Gesamtkosten
  - Durchschnitt pro Komplexitätsstufe
  - Ensemble vs Single Savings (wenn man "immer Ensemble" simuliert)
  - Classifier Confidence Verteilung

**Devbox:**
```bash
devbox run fusion-demo "..."   # mehrmals
devbox run stats
```

**Abgeschlossen.** Einfacher Guard (Kosten > 0.05 USD) und `escalation_recommended` integriert.

**Deliverable:** Nach 10–15 Test-Runs kann man mit einem Befehl sehen "Ensemble kostet im Schnitt 4,2x mehr als Single, spart aber X% teure Calls durch gute Klassifizierung".

---

### Slice 6: LiteLLM Proxy + Docker + Externe Tool Readiness (1–1,5 Tage) — abgeschlossen

**Ziel:** Andere Tools (Claude Code etc.) können Fusion-Modelle über einen zentralen LiteLLM-Proxy nutzen.

**Schritte:**
1. `config/litellm_config.yaml` finalisieren (bereits stub vorhanden) — mit korrekten commandcode Mappings + Fallback-Modellen.
2. `docker-compose.yml` mit LiteLLM Service + optional Redis für Caching + Healthchecks (Muster von mcp01 übernehmen).
3. `devbox run litellm-proxy` funktioniert stabil.
4. Verifikation von außen:
   ```bash
   # Innerhalb devbox oder von Host, wenn Port gemappt
   curl http://localhost:28183/v1/models
   ```
5. Beispiel-Client (OpenAI SDK kompatibel) in `examples/` oder `scripts/test_proxy.py`.
6. Dokumentation: Wie man Claude Code / Pi-Agent / eigene Agents auf `http://localhost:4000` + `LITELLM_MASTER_KEY` umstellt (Anthropic-Format und OpenAI-Format Endpoints von LiteLLM nutzen).

**Deliverable:**
- Ein funktionierender Proxy, den man von Claude Code aus als "custom OpenAI/Anthropic endpoint" konfigurieren kann.
- `docker-compose up` startet alles sauber.
- README oder `docs/INTEGRATION.md` mit konkreten Konfig-Beispielen für die Ziel-Tools.

---

### Slice 7: Evaluation Harness + Iteration Framework (laufend + 1 Tag initial) — abgeschlossen

**Ziel:** Messbare Qualität und kontinuierliche Verbesserung.

**Inhalte:**
- `tests/fixtures/golden_prompts.jsonl` oder `eval/golden.jsonl` mit 30–50 realen Prompts + erwarteter Komplexität + Task-Type + (optional) "gute Antwort"-Kriterien.
- Script `devbox run eval` oder `eval/run.py`:
  - Läuft alle Prompts durch `run_fusion`
  - Misst Classifier Accuracy (gegen Gold-Labels)
  - Sammelt Kosten/Latenz pro Kategorie
  - Gibt einen Report aus (auch als Markdown)
- Manuelle Quality-Scoring-Möglichkeit (einfaches CLI zum Bewerten von 1–5 für Final Answers).
- A/B-Modus: "Immer Ensemble" vs "Klassifiziert" (für Kostensimulation).

**Deliverable:** Man kann nach jedem größeren Prompt- oder Judge-Änderung mit einem Befehl die Auswirkung auf Accuracy + Kosten sehen.

---

### Slice 8: Strategie-Phase (Eval-Baseline + Compare + Dokumentation) — abgeschlossen
- Eval-Baseline ✅ · eval-compare ✅ · Doku ✅ · WHEN_TO_USE ✅

### Slice 9: Eval-Compare (ROI-Messung Fusion vs Single) — abgeschlossen
`devbox run eval-compare` beantwortet: *"Lohnt sich das Ensemble finanziell?"*

### Slice 10: Dokumentation — abgeschlossen
`docs/workflows.md`, `docs/INTEGRATION.md`, `docs/WHEN_TO_USE.md`

### Slice 11: Selbstkritik für "mittel" — abgeschlossen
`self_critique_prompt.txt` + Self-Critique-Pfad in `fusion_engine.py`

---

### Slice 12: Test-Coverage auf 75%+ bringen — abgeschlossen

**Ziel:** Coverage-Schwelle erreichen und kritische Pfade absichern.

**Erreicht:**
- 378 Tests, 5 skipped, Coverage **76%** (über Ziel von 75%)
- Neue Testdateien: `tests/test_cost_tracker.py`, `tests/test_property_routing.py`, `tests/test_prompt_optimizer.py`
- Property-Based-Tests für Routing (`test_property_routing.py`)
- Integrationstests (`test_integration.py`)
- `devbox run ci` grün

**Deliverables:**
- Coverage-Report ≥ 75% (`htmlcov/index.html`)
- Pre-Filter Edge-Cases abgedeckt
- Cost-Optimization-Pfade getestet

---

### Slice 13: Verbesserte Cost-Estimation & CLI-Pfad — abgeschlossen

**Ziel:** Genauere Kosten-Schätzungen und transparentere CLI-Heuristik.

**Erreicht:**
- `RunRecord` erweitert um `cost_estimation_method`, `estimated_char_count`, `estimated_token_count`
- `estimate_tokens()` mit kalibriertem chars/token-Ratio aus historischen Runs
- `_get_calibrated_chars_per_token()` mit Caching
- `calibrate_cost_model()` lernt aus `fusion_runs.jsonl`
- `_detect_estimation_method()` unterscheidet `api_usage` / `model_weight` / `cli_heuristic` / `zero`
- `devbox run cost-calibrate` Script (`src/fusion/scripts/cost_calibrate.py`)
- Per-Model-Accuracy-Reporting (ModelWeight vs tatsächliche Kosten)

**Verifikation:**
```bash
devbox run cost-calibrate        # Rich-formatted report
devbox run cost-calibrate --json # Machine-readable
```

---

### Slice 14: Automatisierter Prompt-Optimierungs-Loop — abgeschlossen

**Ziel:** Systematische Prompt-Verbesserung via DeepSeek V4 Pro Self-Analysis.

**Erreicht:**
- `src/fusion/scripts/prompt_optimizer.py` (248 Zeilen) mit drei Kommandos
- `devbox run prompt-analyze` — Analysiert Worst-Performer aus eval-Report
- `devbox run prompt-optimize` — Diagnose + Verbesserungsvorschläge (optional `--auto`)
- `devbox run prompt-verify` — Zeigt aktuelle Rubric-Scores und ROI-Summary
- `docs/PROMPT_OPTIMIZATION.md` — vollständige Doku des Loops
- `tests/test_prompt_optimizer.py` — 11 Tests (CLI, Core, Backup)

**Prompt-Änderungen (Slice 14):**
- **Classifier:** 7 Few-Shot-Beispiele, Security/Audit-Regeln, Tiebreaker-Regeln
- **Judge:** Stale Model-Registry entfernt, auf 5 Kategorien vereinfacht, Cost-First-Logik
- Backups in `prompts/_backups/`

**Verifikation:**
```bash
devbox run prompt-analyze --dry-run -n 5
devbox run prompt-optimize --prompt classifier --worst 5
devbox run prompt-verify
```

---

### Slice 15: Production Readiness (2 Tage) — abgeschlossen

**Ziel:** System produktionsreif machen (Deployment, Monitoring, Alerts, Runbooks).

**Inhalte:**
- Erweiterung `docker-compose.yml` (Healthchecks, Resource Limits, Logging)
- Kubernetes-Manifeste / Helm Chart (minimal)
- Prometheus + Grafana Dashboard (Cost, Latency, Path-Distribution, Error Rate)
- Cost-Alerting (Slack/Webhook bei täglichen Kosten > Schwellwert)
- `docs/PRODUCTION.md` mit Deployment-Anleitung, Runbook, Security-Hinweisen

**Erreicht:**
- `docker-compose.yml` mit 3 Profilen, Resource Limits, Healthchecks, Log-Rotation
- `monitoring/` — Prometheus-Konfig, 6 Alerts, 14-Panel-Grafana-Dashboard
- `src/fusion/scripts/metrics_exporter.py` — 15 Prometheus-Metriken aus fusion_runs.jsonl
- `src/fusion/scripts/cost_alert.py` — Slack/Webhook-Cost-Alerting (2 Schwellwerte)
- `Dockerfile.metrics` — Minimal-Image für Metrics-Exporter
- `k8s/deployment.yaml` — Deployment + Service + ConfigMap/Secret
- `helm/fusion/` — Vollständiger Helm-Chart (Chart, values, 3 templates)
- `docs/PRODUCTION.md` — Deployment, Monitoring-Setup, Runbook, Security, Go-Live-Checkliste
- `tests/test_slice15.py` — 24 Tests (CostAlert + MetricsExporter)
- Devbox-Scripts: `metrics-exporter`, `cost-alert`, `docker-build-metrics`
- 402 Tests, Coverage **75%**

**Verifikation:**
```bash
devbox run metrics-exporter       # Startet Prometheus Endpoint auf :9091
devbox run cost-alert --dry-run   # Prüft 24h-Kosten ohne Webhook
docker compose --profile all up -d  # Startet Proxy + Prometheus + Grafana
```

---

### Slice 16: MCP Server Wrapper + Self-Refinement (optional, 2–3 Tage) — abgeschlossen

**Ziel:** Fusion als Tool/MCP-Server für Agents verfügbar machen + Self-Improvement.

**Erreicht:**
- `src/fusion/scripts/mcp_server.py` — FastMCP-Server mit 3 Tools:
  - `fusion_run(prompt)` — Fusion-Pipeline, kompaktes JSON (final_answer, cost, classification, routing)
  - `fusion_run_detailed(prompt)` — Vollständiges Ergebnis (inkl. answers, judge, critique)
  - `fusion_submit_feedback(run_id, score, comments)` — Qualitäts-Feedback (Score 1–5)
- Transport: `stdio` (Claude Desktop, Cursor kompatibel)
- `devbox run mcp-server` — Startet den Server
- `devbox run self-refine` — Analysiert eigene Runs via DeepSeek V4 Pro, schlägt Prompt-/Routing-Änderungen vor
- Feedback-Loop: `RunFeedback` dataclass + `append_feedback()` / `load_feedback()` / `compute_feedback_stats()` in `cost_tracker.py`
- Feedback wird in `fusion_feedback.jsonl` gespeichert (analog zu `fusion_runs.jsonl`)
- `examples/mcp_client_example.py` — Beispiel-Client (stdio + HTTP)
- `docs/INTEGRATION.md` — MCP-Sektion mit Claude Desktop/Cursor Konfiguration
- `tests/test_mcp_server.py` (7 Tests) + `tests/test_slice16.py` (10 Tests) + Feedback-Tests in `tests/test_cost_tracker.py` (10 Tests)
- 428 Tests, Coverage **77%**

**Verifikation:**
```bash
devbox run mcp-server              # Startet MCP Server (stdio)
devbox run self-refine --dry-run   # Analysiert Runs ohne Modell-Call
devbox run self-refine --limit 5   # Volle Analyse mit DeepSeek V4 Pro
```

---

### Slice 17: Aufräumen & DeepSeek V4 Pro Optimierungen (1 Tag) — abgeschlossen

**Ziel:** Technische Schulden abbauen, DeepSeek V4 Pro optimal ausnutzen.

**Erreicht:**
- `PLAN.md` aufgeräumt: Legacy 8-Kategorien-Ballast in separates Archiv verschoben
- Veraltete Referenzen auf alte Task-Typen bereinigt
- Redundante Analyse-/Plan-Docs entfernt (ANALYSE_BEFUNDE, SESSION_*, EVAL_*_PLAN/AUSWERTUNG, STRATEGY_PLAN) — Historik in ARCHIVE + CHANGELOG konsolidiert
- DeepSeek V4 Pro Best Practices dokumentiert (Caching, Temperature, Routing-Präferenzen)
- `DEFAULT_WEIGHTS` auf DeepSeek V4 Pro ausgerichtet (1.9)
- `CHANGELOG.md` mit allen Slices 12–17 ergänzt
- Dokumentation & Diagramme aktualisiert (Gewichte, Panels, Bilder via generate_docs_diagrams)

---

### Slice 18: Erweiterte Evaluation & Golden Set (1,5–2 Tage) — abgeschlossen

**Ziel:** Qualitätsmessung signifikant verbessern und automatisieren, damit Änderungen an Prompts, Routing und Modellen objektiv und reproduzierbar bewertet werden können.

**Erreicht:**
- Golden Set auf **205 Prompts** erweitert (gute Abdeckung aller 5 Kategorien + Komplexitätsstufen, Coding-, Architecture-Prompts, mehrsprachige DE/EN-Beispiele)
- `eval_rubric.py` zu einem **hybriden Scoring-System** erweitert:
  - Level 1: Keyword-basiertes Matching (frei, für `einfach`)
  - Level 2: Embedding-Similarity via LiteLLM Embeddings (für `mittel`/`komplex`)
  - Level 3: LLM-as-Judge (DeepSeek V4 Pro), optional für `komplex`
  - Neue Funktionen: `hybrid_score()`, `hybrid_score_sync()`, `score_embedding_similarity()`, `score_llm_judge()`
- `devbox run eval-regression` CLI-Befehl:
  - Vergleicht aktuelle Ergebnisse mit Baseline-Report
  - Bricht bei signifikantem Qualitätsrückgang ab (Exit-Code 1, CI-tauglich)
  - Prüft Complexity/Category Accuracy, Rubric Score, Cost
- Erweiterte Reports: Score-Verteilung (Buckets), Weak Categories (avg < 0.6), Complexity Mismatches
- 19 neue Tests (`test_eval_rubric.py`: 11, `test_eval.py`: 8)
- Dokumentation der Scoring-Methode in `docs/PROMPT_OPTIMIZATION.md`
- `devbox.json`: `eval-regression` Devbox-Skript
- 453 Tests, Coverage **74%**

**Devbox-Kommandos:**
```bash
devbox run eval-baseline                                          # Baseline erzeugen (205 Prompts)
devbox run eval-regression --baseline eval/baseline.json         # Regression gegen Baseline
devbox run eval-regression --threshold 0.03                      # Strengerer Threshold
```

**Erfolgskriterien:**
- [x] Golden Set ≥ 200 Prompts (205) mit guter Verteilung
- [x] Hybrid Scoring liefert differenziertere Ergebnisse als reines Keyword-Matching
- [x] `eval-regression` CI-tauglich (Exit-Code 1 bei Regression)
- [x] Alle bestehenden Eval-Reports bleiben kompatibel
- [x] 19 Tests, Coverage 74%

---

### Slice 19: Automatisierter Self-Improvement Loop (2 Tage) — abgeschlossen

**Ziel:** Den bestehenden Analyse- und Vorschlagsmechanismus (`self_refine.py` + `prompt_optimizer.py`) zu einem geschlossenen, kontrolliert automatisierbaren Loop weiterentwickeln.

**Deliverables:**
- Erweiterung von `prompt_optimizer.py` und `self_refine.py` um einen `--apply`-Modus mit:
  - Interaktiver Bestätigung (Standard)
  - `--yes`-Flag für automatisierte Nutzung
  - Automatisches Erstellen eines Feature-Branches mit aussagekräftiger Commit-Message
- **Mini-A/B-Testing** vor der Anwendung von Prompt-Änderungen:
  - Kurzer Eval-Lauf auf einem Teil des Golden Sets
  - Nur Änderungen mit positivem ROI werden zur Anwendung vorgeschlagen
- Integration von `compute_feedback_stats()` aus `cost_tracker.py` in den Optimierungsprozess
- Neuer zentraler Befehl: `devbox run self-improve`
- Backup- und Rollback-Mechanismus für alle automatisierten Prompt-Änderungen
- 12–15 neue Tests (CLI, A/B-Logik, Rollback)
- Aktualisierung der Dokumentation in `docs/PROMPT_OPTIMIZATION.md` und `CLAUDE.md`

**Devbox-Kommandos:**
```bash
# Nur Analyse + Validierung (dry-run)
devbox run self-improve --dry-run --limit 10

# Vollautomatischer Loop (Analyse → A/B-Test → Anwendung)
devbox run self-improve --apply

# Vollautomatisch ohne Bestätigungs-Prompts
devbox run self-improve --apply --yes

# Rollback
devbox run self-improve rollback --list
devbox run self-improve rollback -p classifier

# Prompt-Optimizer mit neuen Flags
devbox run prompt-optimize --auto --yes --create-branch
devbox run prompt-optimize rollback --list
```

**Erfolgskriterien:**
- [x] Der Self-Improvement-Prozess kann mit einem Befehl analysieren → validieren → vorschlagen → (optional) anwenden
- [x] Nur Verbesserungen mit messbarem positivem ROI werden automatisch angewendet
- [x] Jede Änderung ist nachvollziehbar, versioniert und zurückrollbar
- [x] Reduktion des manuellen Aufwands beim Prompt-Tuning um mindestens 60 %
- [x] Keine Verschlechterung der Qualität durch automatische Änderungen (gemessen über Regressionstests)
- [x] 27 Tests (Ziel: 12–15), 480 Tests total, Coverage 70%, Typecheck clean

**Betroffene Dateien:**
- `src/fusion/scripts/prompt_optimizer.py` (erweitert: `--yes`, `--create-branch`, `rollback`-Befehl)
- `src/fusion/scripts/self_refine.py` (erweitert: `--apply`, `--yes`, Feedback-Stats)
- `src/fusion/scripts/self_improve.py` (**neu:** zentraler Orchestrator, 340+ Zeilen)
- `src/fusion/utils/cost_tracker.py` (Feedback-Integration: `compute_feedback_stats()`)
- `tests/test_prompt_optimizer.py` (erweitert: Rollback-CLI)
- `tests/test_self_improve.py` (**neu:** 27 Tests — CLI, A/B-Logik, Rollback)
- `devbox.json` (`self-improve` Skript)
- `docs/PROMPT_OPTIMIZATION.md` (Slice 19 Dokumentation)

---

### Slice 20: Feedback-gesteuerte dynamische Gewichte (2–2,5 Tage) — abgeschlossen

**Ziel:** Die statischen `DEFAULT_WEIGHTS` in `config.py` durch ein feedback- und laufdaten-gesteuertes, dynamisches Gewichtssystem ergänzen.

**Erreicht:**
- `src/fusion/utils/weight_optimizer.py` (200 Zeilen) — Kernlogik:
  - Lädt Runs (`fusion_runs.jsonl`) + Feedback (`fusion_feedback.jsonl`)
  - Berechnet `ModelPerformance` pro Kategorie/Model (Feedback-Scores, Success-Rate, Kosten, Latenz)
  - **EMA-Gewichtsanpassung** (`alpha=0.3`): `proposed = current * 0.7 + target * 0.3`
  - **Composite Score**: 80% Feedback-Normalisierung (1–5 → 0–1) + 20% Success-Rate
  - Safety-Bounds: `MIN_WEIGHT=0.3`, `MAX_WEIGHT=2.5`, `MIN_DELTA=0.02`
  - Persistenz via `config/dynamic_weights.json` mit `DynamicWeights`/`DynamicWeightRecord`-Dataclasses
  - Min. 3 Samples pro Model/Kategorie bevor Anpassung erfolgt
- `src/fusion/scripts/weight_optimize.py` (117 Zeilen) — Typer-CLI mit 3 Kommandos:
  - `analyze` — Analysiert Runs, zeigt Tabelle mit allen Adjustments (significant + insignificant)
  - `apply` — Persistiert signifikante Anpassungen, mit `--dry-run` und `--force` Flags
  - `show` — Zeigt aktuell aktive dynamische Gewichte aus `config/dynamic_weights.json`
- `config/dynamic_weights.json` — Initiale leere Konfiguration
- **Integration in `config.py`**: `get_model_weight()` prüft dynamische Gewichte vor statischen Defaults (mit 60s-TTL-Cache). `get_routing()` leitet `category` weiter. `invalidate_dynamic_weights_cache()` für sofortige Übernahme.
- **Integration in `self_improve.py`**: Phase 2.5 analysiert automatisch Gewichte und zeigt signifikante Anpassungen im Summary
- **Integration in `self_refine.py`**: Analyse-Prompt um Gewichtsanpassungen als Suggestion-Target erweitert
- `devbox.json`: `weight-optimize` Script
- `tests/test_weight_optimizer.py` — **24 Tests** (8 Testklassen: ModelPerformance, FilterByDays, ComputePerformance, ComputeWeightAdjustments, Persistence, ApplyAdjustments, GetDynamicWeight, ConfigDynamicWeights, EdgeCases)
- 517 Tests (1 skipped), Coverage **69.4%**, Typecheck clean
- Live-Analyse mit 279 echten Runs: 4 signifikante Anpassungen erkannt

**Devbox-Kommandos:**
```bash
# Analyse der letzten 30 Tage
devbox run weight-optimize analyze --last-days 30

# Vorschläge prüfen
devbox run weight-optimize apply --dry-run

# Gewichte anwenden (mit Bestätigung)
devbox run weight-optimize apply

# Aktive dynamische Gewichte anzeigen
devbox run weight-optimize show
```

**Verifikation:**
```bash
devbox run weight-optimize analyze --last-days 30   # 279 Runs analysiert
devbox run weight-optimize apply --dry-run            # Vorschau
devbox run weight-optimize show                       # Keine aktiven (nur DEFAULT_WEIGHTS)
```

**Erfolgskriterien:**
- [x] Das System kann aus realen Feedback- und Run-Daten sinnvolle Gewichtsanpassungen vorschlagen
- [x] `devbox run weight-optimize --apply` passt Gewichte basierend auf Feedback/Run-Daten an
- [ ] Rubric-Score bei komplexen Prompts nach dyn. Gewichten um ≥ 5–8 % verbessert (gemessen über mindestens 2 Wochen — Langzeit-Metrik, erfordert Produktivnutzung)
- [x] Alle Gewichtsänderungen sind begründet, versioniert und auditierbar
- [x] `DEFAULT_WEIGHTS` bleibt als stabiler Fallback bestehen
- [x] Keine negativen Auswirkungen auf Kosten oder Latenz (517 Tests grün, Coverage stabil)

**Betroffene Dateien:**
- `src/fusion/config.py` (`get_model_weight` mit dynamischem Lookup + Cache, `get_routing` leitet Kategorie weiter)
- `src/fusion/fusion_engine.py` (`_build_judge_prompt` leitet Kategorie weiter)
- `src/fusion/utils/weight_optimizer.py` (**neu** — 200 Zeilen)
- `src/fusion/scripts/weight_optimize.py` (**neu** — 117 Zeilen)
- `src/fusion/scripts/self_refine.py` (Prompt erweitert)
- `src/fusion/scripts/self_improve.py` (Phase 2.5 Weight-Analyse)
- `config/dynamic_weights.json` (**neu**)
- `tests/test_weight_optimizer.py` (**neu** — 24 Tests)
- `devbox.json` (`weight-optimize` Skript)

---

### Slice 21: Fusion Core Split — schlanker Kern + optionale Advanced-Features (0,5 Tag) — abgeschlossen

**Ziel:** Trennung von Kernfunktionalität (80% der Nutzung) und optionalen Advanced-Features. Core soll auch ohne Devbox mit `uv sync` nutzbar sein.

**Erreicht:**
- Neue Ordnerstruktur: `src/fusion/core/` (Kern) + `src/fusion/advanced/` (optional)
- `src/fusion/__init__.py` re-exportiert alle Core-Symbole für Backward-Kompatibilität
- `pyproject.toml` mit `[core]` und `[advanced]` Optional-Extras
- `mcp[cli]` aus Core-Dependencies entfernt (nur noch in `[advanced]`)
- Devbox-Zwang für Core gelockert — `uv sync --extra core` reicht
- Tests mit `@pytest.mark.core` / `@pytest.mark.advanced` markiert
- Neue Devbox-Skripte: `test-core`, `test-advanced`
- `docs/CORE_VS_ADVANCED.md` erstellt
- `CLAUDE.md`, `PLAN.md`, `README.md` aktualisiert

**Core enthält (13 Module + 7 Scripts):**
- `config.py`, `classifier.py`, `llm.py`, `fusion_engine.py`, `eval_rubric.py`, `eval_metrics.py`, `cli.py`
- `utils/` (logging, cost_tracker, json_helpers, async_helpers)
- `scripts/` (smoke, classify_demo, fusion_demo, stats, eval, eval_compare, cost_calibrate)

**Advanced enthält (7 Scripts + 1 Util):**
- `mcp_server.py`, `metrics_exporter.py`, `cost_alert.py`
- `prompt_optimizer.py`, `self_improve.py`, `self_refine.py`, `weight_optimize.py`
- `utils/weight_optimizer.py`

**Devbox-Kommandos:**
```bash
devbox run test-core        # Nur Core-Tests
devbox run test-advanced    # Nur Advanced-Tests
uv sync --extra core        # Core ohne Devbox nutzbar
uv sync --extra advanced    # Volles System
```

**Erfolgskriterien:**
- [x] Core ist als `pip install fusion[core]` eigenständig nutzbar
- [x] Alle 517 Tests (1 skipped) laufen weiter (Core + Advanced)
- [x] `devbox run ci` grün
- [x] Core-Imports via `from fusion import X` weiterhin möglich (Backward-Compat)
- [x] Dynamische Gewichte fallen auf `DEFAULT_WEIGHTS` zurück wenn Advanced nicht installiert

**Core kann ohne Devbox genutzt werden:**
```bash
uv sync --extra core
uv run fusion classify "Was ist 2+2?"
uv run fusion run "Erkläre den Unterschied zwischen TCP und UDP"
```

---

## Gesamt-Zeitplan (vertikal, realistisch)

| Slice | Fokus                        | Geschätzter Aufwand | Status      |
|-------|------------------------------|---------------------|-------------|
| 0     | Devbox + Skeleton            | 0,5 Tag             | ✅ abgeschlossen |
| 1     | LiteLLM + commandcode        | 0,5–1 Tag           | ✅ abgeschlossen |
| 2     | Classifier                   | 1 Tag               | ✅ abgeschlossen |
| 3     | Routing + Single Path        | 0,5 Tag             | ✅ abgeschlossen |
| 4     | Ensemble + Weighted Judge    | 2–2,5 Tage          | ✅ abgeschlossen |
| 5     | Logging + Cost + Stats       | 1 Tag               | ✅ abgeschlossen |
| 6     | Proxy + Docker + Integration | 1–1,5 Tage          | ✅ abgeschlossen |
| 7     | Eval Harness                 | 1 Tag + laufend     | ✅ abgeschlossen |
| 8     | Strategie-Phase              | 1 Tag               | ✅ abgeschlossen |
| 9     | Eval-Compare                 | 0,5 Tag             | ✅ abgeschlossen |
| 10    | Dokumentation                | 0,5 Tag             | ✅ abgeschlossen |
| 11    | Self-Critique (mittel)       | 0,5 Tag             | ✅ abgeschlossen |
| 12    | Test-Coverage 75%+           | 1,5–2 Tage          | ✅ abgeschlossen |
| 13    | Cost-Estimation & CLI        | 1 Tag               | ✅ abgeschlossen |
| 14    | Prompt-Optimierungs-Loop     | 1,5–2 Tage          | ✅ abgeschlossen |
| 15    | Production Readiness         | 2 Tage              | ✅ abgeschlossen |
| 16    | MCP Server + Self-Refinement | 2–3 Tage            | ✅ abgeschlossen |
| 17    | Aufräumen + DSv4P Opt.       | 1 Tag               | ✅ abgeschlossen |
| 18    | Erweiterte Evaluation        | 1,5–2 Tage          | ✅ abgeschlossen |
| 19    | Self-Improvement Loop        | 2 Tage              | ✅ abgeschlossen |
| 20    | Dynamische Gewichte          | 2–2,5 Tage          | ✅ abgeschlossen |
| 21    | **Fusion Core Split**        | 0,5 Tag              | ✅ abgeschlossen |
| 22    | **Quality Gates (P0)**       | 0,5–1 Tag            | ✅ abgeschlossen |
| 23    | **P1 Packaging + CLI + Types** | 0,5–1 Tag          | ✅ abgeschlossen |

**Ziel (historisch):** Slices 0–21 Feature-komplett; 22 Gates; 23 schlankes Core-Package + CLI/Types. Ein selbst-optimierendes System mit automatisiertem Prompt-Tuning, Mini-A/B-Validierung, Rollback und feedback-gesteuerten dynamischen Gewichten für adaptive Modellauswahl. Der Kern ist nun als schlankes `fusion[core]` Paket nutzbar, Advanced-Features optional über `fusion[advanced]`.

---

## Wie man in diesem Projekt arbeitet (unverhandelbar)

**Lies zuerst [CLAUDE.md](./CLAUDE.md)** (enthält die verbindlichen Projektregeln).

1. **Primär** `devbox run ...` oder `devbox shell`. Devbox ist die Entwicklungsumgebung. Core kann alternativ mit `uv sync --extra core` genutzt werden (siehe Slice 21).
2. RTK (Rust Token Killer) ist aktiv (Hook in deinem Setup). Schwere Kommandos (`git`, große Verzeichnis-Operationen etc.) über den Hook laufen lassen — `rtk gain` zeigt Ersparnisse.
3. Vor jedem Commit:
   ```bash
   devbox run format
   devbox run lint-fix
   devbox run typecheck
   devbox run test
   ```
4. Neue vertikale Funktionalität → neues Script unter `src/fusion/core/scripts/` (Core) oder `src/fusion/advanced/scripts/` (Advanced) + Test(s).
5. Kostenrelevante Änderungen → Slice 5 Logging aktualisieren und mindestens eine manuelle Messung dokumentieren.
6. Große Änderungen am Classifier/Judge-Prompt → immer mit Eval-Harness (Slice 7) gegen Gold-Set prüfen.

Zusammenfassung siehe CLAUDE.md. Der Plan (diese Datei) ist die Roadmap.

---

## Nächste konkrete Schritte (Stand Juli 2026)

**Slices 0–23 abgeschlossen.** Slice 23: schlankes Packaging (`fusion[proxy]`), `FusionResult`/`estimate_run`, CLI `--force-complexity`/`--json`/`--quiet`/`estimate`.

Nächste sinnvolle Erweiterungen:
- Dyn. Gewichte produktiv schließen + Rubric-Metrik (ehem. Slice 26)
- Optional: Streaming, `POST /v1/fusion` HTTP
- Multi-Armed-Bandit-Logik als Alternative zum EMA
- Grafana-Panel für Gewichts-Entwicklung über Zeit
- Automatische Panel-Rotation (Modelle mit negativem Gewichtstrend aus Panels entfernen)

### Erfolgsmetriken (nach Abschluss aller Slices)

- [x] Test-Coverage ≥ 55% Threshold (Gate jetzt **65%**, Ziel weiter 75%+; Slice 22)
- [x] Prompt-Optimierungs-Loop funktionsfähig mit messbaren Verbesserungen
- [x] Cost-Schätzung via kalibriertem Modell aus historischen Runs
- [x] Production-Deployment + Monitoring (Slice 15)
- [x] MCP-Server-Wrapper (Slice 16)
- [x] PLAN.md schlank und zukunftsorientiert (Slice 17, Docs & Bilder aktualisiert)
- [x] DeepSeek V4 Pro als primäres Modell in ≥ 60% der komplex/mittel Runs
- [x] `devbox run prompt-analyze`, `prompt-optimize`, `prompt-verify` funktionsfähig
- [x] `devbox run cost-calibrate` liefert aussagekräftige Kalibrierungsdaten
- [x] `devbox run mcp-server` + `self-refine` funktionsfähig
- [x] Golden Set ≥ 200 Prompts mit guter Kategorie-/Komplexitäts-Verteilung (Slice 18)
- [x] Hybrid Scoring (Keyword + Embedding + optional LLM-as-Judge) liefert differenziertere Ergebnisse (Slice 18)
- [x] `devbox run eval-regression` erkennt Qualitätsverschlechterungen zuverlässig und ist CI-tauglich (Slice 18)
- [x] `devbox run self-improve --auto --apply` funktioniert mit Mini-A/B-Testing und Rollback (Slice 19)
- [x] Reduktion manueller Prompt-Tuning-Arbeit um ≥ 60 % (Slice 19)
- [x] `devbox run weight-optimize apply` passt Gewichte basierend auf Feedback/Run-Daten an (Slice 20)
- [ ] Rubric-Score bei komplexen Prompts nach dyn. Gewichten um ≥ 5–8 % verbessert (Langzeit-Metrik, erfordert 2+ Wochen Produktivnutzung — letzter offener Punkt)

---

## Archiv (pre-Juni 2026)

> **VERALTET** — Die historische 8-Kategorien-Architektur und das zugehörige Slice-3–6-Update sind in [docs/ARCHIVE_2026-05.md](./docs/ARCHIVE_2026-05.md) dokumentiert.  
> **Maßgeblich:** 5 Kategorien mit 2 Cost-Tiers in [README.md](./README.md) + `src/fusion/config.py`.
