# CLAUDE.md — Fusion Workflow (LiteLLM Routing + Weighted Ensemble)

> **WICHTIG:** Lies diese Datei bei jedem neuen Chat oder Kontextwechsel. Sie ersetzt wiederholte Master-Prompts. Alle Regeln haben höchste Priorität.

**RTK (Rust Token Killer)** ist aktiv. Schwere CLI-Befehle (`git`, große `ls`/`find`, `cat` ganzer Dateien etc.) werden transparent über `rtk` geleitet (60-90% Token-Ersparnis). Lass den Hook seine Arbeit tun. Bei Bedarf: `rtk proxy <cmd>` zum Debuggen oder `rtk gain` für Statistiken.

---

## Projekt-Regeln (unverhandelbar)

### 0. Sprache
- Antworte immer in der Sprache, in der du angesprochen wirst (Deutsch oder Englisch).
- Wechsle die Antwortsprache, wenn der Nutzer die Sprache wechselt.

### 1. Devbox ist die primäre Entwicklungsumgebung
- **Alle** Entwicklung, Testen, Linting, Ausführen passiert **primär** in der Devbox-Umgebung.
- Erlaubte Kommandos: `devbox run <script>`, `devbox shell`, `devbox run ci` etc.
- Der **Fusion Core** (`src/fusion/core/`) kann auch ohne Devbox mit `uv sync --extra core` genutzt werden.
- Advanced-Features (`src/fusion/advanced/`) benötigen Devbox wegen `mcp[cli]` und Zusatz-Abhängigkeiten.
- Alle verfügbaren Skripte siehst du mit `devbox run --list`.

### 2. Vertikale Slices (testbare Einheiten)
- Umsetzung **nur** nach [PLAN.md](./PLAN.md).
- Jede Änderung muss eine kleine, end-to-end testbare Einheit sein (Slice).
- Nach jedem Slice: `devbox run test`, Demo-Script funktioniert, Kosten/Latenz/Qualität sichtbar.
- Keine großen horizontalen Phasen ohne lieferbaren Zwischenwert.

### 3. LiteLLM ist der einzige Weg zu Modellen
- Alle LLM-Aufrufe **müssen** über `src/fusion/core/llm.py` (`call_model`, `call_many`) laufen.
- Kosten-Tracking (`cost_usd`) und structlog sind Pflicht.
- Classifier- und Judge-Prompts liegen in `prompts/` und sind versionierte Artefakte.
- Direkte `litellm.acompletion` oder openai/anthropic SDKs im Projektcode sind verboten (außer in Tests/Mocks oder expliziten Proxy-Tests).

### 4. Simplicity & Surgical Changes
- Minimum Code, der das Problem löst.
- Keine Abstraktionen für einmaligen Code.
- Keine "zukünftige Flexibilität", die nicht angefragt wurde.
- Nur das anfassen, was für den aktuellen Slice nötig ist.
- Vor größeren Refactorings: kurze Begründung + Impact im Chat nennen.

### 5. Observability & Kosten sind First-Class
- Jeder Run muss nachvollziehbar sein (Klassifizierung, gewählte Modelle/Gewichte, Einzelkosten, Gesamtkosten, Latenz).
- `devbox run stats` (oder Äquivalent aus Slice 5) muss nach Test-Runs sinnvolle Aussagen liefern.
- Bei Kosten-Änderungen: immer manuell messen und dokumentieren.

### 6. Testing & Tooling
- Vor jedem Commit (innerhalb Devbox):
  ```bash
  devbox run format
  devbox run lint-fix
  devbox run typecheck
  devbox run test
  ```
- Neue Funktionalität → passendes Script unter `src/fusion/core/scripts/` (Core) oder `src/fusion/advanced/scripts/` (Advanced) + Tests.
- Coverage-Schwelle: 65% Minimum (pyproject.toml), aktuell ~76% (534 Tests, 7 skipped; Ziel 75%+ erreicht).
- **5 Kategorien, 2 Cost-Tiers:** coding/reasoning/architecture/batch/other · cheap/strong · `mittel`=Self-Critique · Pre-Filter vor Classifier.

### 7. Integration & Proxy
- Der LiteLLM-Proxy (`devbox run litellm-proxy` / docker-compose) ist der Weg für externe Tools (Claude Code, Pi-Agent, OpenCode, eigene Agents).
- Siehe `docs/INTEGRATION.md` und Slice 6 im Plan.

### 8. Security: .env ist tabu
- **`.env` darf NIEMALS gelesen oder erstellt werden** — weder vom Agenten noch auf Anweisung des Nutzers.
- Echte API-Keys gehören ins Shell-Profil (`~/.zshrc`, `~/.bashrc`) per `export`. Devbox erbt die Shell-Umgebung automatisch.
- `.env.example` ist eine reine Referenzdatei (dokumentiert welche Variablen existieren) — darf gelesen, aber nicht kopiert werden.
- Bei „wo ist mein Key?"-Fragen: immer auf Shell-Profil verweisen, nie auf `.env`.

---

## Wie man hier arbeitet (Zusammenfassung)

1. `devbox shell` oder direkt `devbox run <...>`
2. API-Keys im Shell-Profil setzen: `export COMMANDCODE_API_KEY=...` (devbox erbt die Shell-Umgebung).
3. Immer den Plan (PLAN.md) als Roadmap benutzen — vertikal vorgehen.
4. RTK-Hook (wenn in Claude Code) für teure Host-Kommandos nutzen lassen.
5. Nach jedem Slice: Demo laufen lassen + Tests + kurze manuelle Qualitäts-/Kostennotiz.

## Core vs Advanced (seit Slice 21)

| Paket | Pfad | Installation |
|-------|------|-------------|
| **Core** | `src/fusion/core/` | `uv sync --extra core` (auch ohne Devbox) |
| **Advanced** | `src/fusion/advanced/` | `uv sync --extra advanced` (inkl. proxy; Devbox empfohlen) |
| **Proxy** | LiteLLM-Proxy + Prisma | `uv sync --extra proxy` / `devbox run setup-proxy` |

- **Core:** Pre-Filter, Classifier, Routing, 3 Pfade, Cost Tracking, Eval Harness, CLI
- **Advanced:** MCP Server, Metrics Exporter, Cost Alerting, Prompt Optimizer, Self-Improve, Weight Optimizer
- Neue Core-Module nach `src/fusion/core/`, neue Advanced-Scripts nach `src/fusion/advanced/scripts/`
- Tests: `@pytest.mark.core` / `@pytest.mark.advanced`
- Details: [docs/CORE_VS_ADVANCED.md](./docs/CORE_VS_ADVANCED.md)

## Nützliche Devbox-Skripte
- `devbox run smoke` — Slice-1 Connectivity
- `devbox run classify-demo "..."` 
- `devbox run fusion-demo "..."` 
- `devbox run test` / `test-core` / `test-advanced` / `test-cov`
- `devbox run ci` — Full Gate
- `devbox run litellm-proxy`
- `devbox run weight-optimize analyze` — Dynamische Gewichtsanalyse (Advanced)
- `devbox run self-improve --apply` — Automatischer Prompt-Optimierungs-Loop (Advanced)

Siehe auch `README.md`, `PLAN.md` und `docs/workflows.md`.

---

**Ziel des Projekts:** Günstige, qualitativ hochwertige, modell-agnostische Prompts mit intelligentem Routing + gewichtetem Ensemble — vollständig messbar und iterierbar.

Bei Unsicherheit: Immer erst im Plan + bestehendem Code nachschauen, dann explizit nachfragen statt annehmen.