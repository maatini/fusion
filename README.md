# Fusion Workflow

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Devbox](https://img.shields.io/badge/devbox-ready-7B68EE.svg)](https://www.jetify.com/devbox)
[![LiteLLM](https://img.shields.io/badge/LiteLLM-routing-00B2A9.svg)](https://github.com/BerriAI/litellm)
[![Tests](https://img.shields.io/badge/tests-534%20passed%2C%207%20skipped-brightgreen.svg)](https://github.com/maatini/fusion)
[![License MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

![Fusion Architecture](./fusion.jpg)

**Model-agnostic intelligent routing + weighted ensemble system** using LiteLLM as central abstraction and commandcode.ai as primary provider. Category-specific ensembles with hybrid judge (standard/premium).

All development and testing **MUST** happen inside the Devbox environment.

> **Neu hier?** → [GETTING_STARTED.md](./GETTING_STARTED.md) · **Fusion vs. CLI?** → [docs/WHEN_TO_USE.md](./docs/WHEN_TO_USE.md)

## Workflows
[Abläufe](./docs/workflows.md) detaillierte Infos zu den Abläufen
## Quick Start (mandatory Devbox flow)

```bash
# 1. Enter the reproducible environment (or use `devbox run <script>`)
devbox shell

# 2. Set your API key (devbox inherits shell environment)
export COMMANDCODE_API_KEY="your-key-here"
# Tip: add this line to ~/.zshrc or ~/.bashrc for persistence

# 3. Install/sync deps (usually done by init_hook)
devbox run setup

# 4. Verify everything works (first vertical slice)
devbox run smoke

# 5. Try classifier + routing demo
devbox run classify-demo "Design a scalable rate limiter for a high-traffic API"

# 6. Full (current) fusion path
devbox run fusion-demo "Write a Python function to parse nginx logs into structured events"
```

### Quick Start ohne Devbox (nur Fusion Core)

```bash
# Core installieren (keine Advanced-Features)
uv sync --extra core

# API-Key setzen
export COMMANDCODE_API_KEY="your-key-here"

# Smoke-Test
uv run python -m fusion.core.scripts.smoke

# Classify
uv run fusion classify "Was ist 2+2?"

# Cost estimate (default: no answer generation; zero LLM if pre-filter hits)
uv run fusion estimate "Design a rate limiter"

# Full fusion
uv run fusion run "Erkläre den Unterschied zwischen TCP und UDP"
uv run fusion run "…" --force-complexity mittel --quiet
uv run fusion run "…" --json
```

See [PLAN.md](./PLAN.md) for the full vertical-slice implementation roadmap, success criteria, and exact devbox commands for every step.

## Project Principles (this repo)

- **Vertical slices only** — every increment must be end-to-end testable and deliver user-visible or script-visible value.
- **Devbox is truth** — `devbox run test`, `devbox run lint` etc. are the only official ways to run checks.
- Reuse patterns from sibling projects (mcp01/vetinari for LiteLLM + cost + logging, py_kvdt/tedox for devbox + uv).
- LiteLLM is the single source of truth for all model calls (library first, proxy for external tools later).

## Current Status

- **Slices 0–22 abgeschlossen.** End-to-end lauffähig via `devbox run`; **534 Tests** (7 skipped), **~76% Coverage**, CI-Gate `fail_under=65`.
- **Fusion Core Split (Slice 21):** Schlanker Kern (`src/fusion/core/`) + optionale Advanced-Features (`src/fusion/advanced/`).
  - Core ist auch **ohne Devbox** mit `uv sync --extra core` nutzbar.
  - Details: [docs/CORE_VS_ADVANCED.md](./docs/CORE_VS_ADVANCED.md)
- **5 Kategorien, 2 Cost-Tiers** (`cheap`/`strong`) — Legacy 8-category Namen via Aliases.
- **Dynamische Gewichte** — `devbox run weight-optimize` passt Modellgewichte basierend auf Feedback- und Run-Daten an (EMA-Algorithmus) — Advanced.
- **MCP Server ready** — `devbox run mcp-server` exposed Fusion als Agent-Tool (Claude Desktop, Cursor) — Advanced.
- **Self-Improvement** — `devbox run self-improve --apply` automatisiert Prompt-Optimierung mit Mini-A/B-Testing — Advanced.
- Run `devbox run ci` for lint + typecheck + tests.
- See [PLAN.md](./PLAN.md) for the slice-by-slice implementation roadmap.

## Architecture

```
Prompt → Pre-Filter / Classifier → Hybrid Router → Final Answer
           ↓                           ↓
    5 Kategorien                 einfach: Single Flash
    + 2 Cost-Tiers               mittel:  Self-Critique
                                 komplex: Ensemble + Judge
```

### 5 Kategorien mit 2 Cost-Tiers

| Kategorie | Strong-Tier (Standard) | Judge | Premium? |
|-----------|------------------------|-------|----------|
| coding | DeepSeek V4 Pro + MiMo V2.5 Pro + Kimi K2.7 | DeepSeek Pro | Nein |
| reasoning | DeepSeek V4 Pro + GLM-5.1 + Qwen 3.7 Plus | Qwen 3.7 Max | Nein |
| architecture | Qwen 3.7 Max + GLM-5.1 + Nemotron + Kimi K2.7 | Qwen 3.7 Max | Ja (risk=high + conf≥0.7) |
| batch | Step 3.7 Flash + DeepSeek Flash + Qwen 3.7 Plus | DeepSeek Flash | Nein |
| other | DeepSeek V4 Pro + Qwen 3.7 Max | DeepSeek Pro | Nein |

> **Classifier `cost_budget`**: `low` → cheap-Tier, `balanced`/`high` → strong-Tier
> Legacy-Namen (`math_science`, `agentic`, `high_volume`, …) werden per Alias gemappt.

### Hybrider Judge (kategorie-spezifisch)
- **coding / other:** DeepSeek Pro (günstiger Synthesizer, stark bei Code)
- **reasoning:** Qwen 3.7 Max
- **architecture:** Qwen 3.7 Max (Premium: Claude Opus 4.8 bei high risk + conf≥0.7)
- **batch:** DeepSeek Flash (minimaler Judge-Overhead)
- **Premium:** Claude Opus 4.8 — nur bei `architecture` + `risk_level=high` + `confidence>=0.7`

### Kostenoptimierung
- **2 Cost-Tiers** (`cheap`/`strong`) — Classifier: `low`→cheap, `balanced`/`high`→strong
- 70%+ der Prompts landen auf "einfach" → Flash-Modelle (Step/DeepSeek)
- Rule-based Pre-Filter short-circuited 30-50% ohne LLM-Call
- `mittel`: starkes Modell + günstige Self-Critique; `komplex`: Ensemble (3–4 Modelle) + Judge
- DeepSeek V4 Pro als Arbeitspferd (günstiger Cache)

## Useful Commands (always via devbox)

| Command                  | Purpose                              |
|--------------------------|--------------------------------------|
| `devbox run test`        | Run full test suite                  |
| `devbox run smoke`       | Quick live connectivity check        |
| `devbox run classify-demo ...` | Interactive classification + routing |
| `devbox run fusion-demo ...`   | End-to-end fusion run                |
| `devbox run stats`       | Show aggregated cost + usage stats   |
| `devbox run eval`        | Run evaluation harness on golden prompts |
| `devbox run eval-baseline` | Full golden set (205) → `eval/baseline.json` |
| `devbox run eval-compare` | A/B: Fusion vs `single_oracle` / `single_cheap` + ROI |
| `devbox run eval-regression` | Regression check gegen Baseline (CI-tauglich) |
| `devbox run weight-optimize analyze` | Dynamische Gewichtsanalyse aus Runs + Feedback |
| `devbox run weight-optimize apply --dry-run` | Gewichtsanpassungen vorschauen |
| `devbox run weight-optimize apply` | Gewichtsanpassungen anwenden |
| `devbox run self-improve --apply` | Automatisierter Prompt-Optimierungs-Loop |

### Evaluation

Golden prompts live in `eval/golden.jsonl` (205 items, optional `quality_rubric` on `komplex` cases).

```bash
devbox run eval --limit 10                    # Routing accuracy + cost metrics
devbox run eval-baseline                      # Full baseline snapshot
devbox run eval-compare --limit 15 --modes fusion,single_oracle
devbox run eval-compare --rubric-only --limit 12   # Only rubric-tagged prompts
```

Compare reports answer: *Does ensemble/judge justify the extra cost?* via rubric keyword scores and `ensemble_roi`.

| Command                  | Purpose                              |
|--------------------------|--------------------------------------|
| `devbox run litellm-proxy` | Start LiteLLM proxy on :28183      |
| `devbox run proxy-test`  | Test the LiteLLM proxy health        |
| `devbox run mcp-server`  | Start MCP server (stdio) for agents  |
| `devbox run self-refine` | Analyze runs + suggest improvements  |
| `devbox run self-improve --apply` | Auto prompt optimization loop |
| `devbox run weight-optimize analyze` | Dynamic weight analysis      |
| `devbox run cost-calibrate` | Calibrate cost estimation model   |
| `devbox run cost-alert --dry-run` | Check 24h cost vs thresholds   |
| `devbox run metrics-exporter` | Start Prometheus metrics endpoint |
| `devbox run docker-build` | Build Docker image for proxy/runtime |
| `devbox run docker-build-metrics` | Build metrics Docker image     |
| `devbox run ci`          | Full lint + type + test (CI)         |
| `devbox run format && devbox run lint-fix` | Auto-fix |
| `devbox run docs-diagrams` | Regenerate architecture diagrams in `docs/` |

## LiteLLM Proxy Quickstart

Use the LiteLLM proxy to connect external tools (Claude Code, OpenCode, Pi-Agent, custom OpenAI-SDK clients) to Fusion's models with a single endpoint.

### Prerequisites

- [Devbox](https://www.jetify.com/devbox) installed
- `COMMANDCODE_API_KEY` exported in your shell (add to `~/.zshrc` or `~/.bashrc`)
- Optional: `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` for fallback models

### Start & Verify

```bash
# Start proxy (port 28183)
devbox run litellm-proxy

# Verify in another terminal
curl http://localhost:28183/v1/models \
  -H "Authorization: Bearer sk-fusion-local-master"
```

### Use With External Tools

```bash
# OpenAI-compatible clients (Cursor, Pi-Agent, custom code)
export OPENAI_BASE_URL=http://localhost:28183/v1
export OPENAI_API_KEY=sk-fusion-local-master

# Anthropic-compatible clients (Claude Code)
export ANTHROPIC_BASE_URL=http://localhost:28183
export ANTHROPIC_API_KEY=sk-fusion-local-master
```

```python
# Python / OpenAI SDK
from openai import OpenAI
client = OpenAI(base_url="http://localhost:28183/v1", api_key="sk-fusion-local-master")
response = client.chat.completions.create(
    model="commandcode/deepseek/deepseek-v4-pro",
    messages=[{"role": "user", "content": "Write a Python function to parse nginx logs"}],
)
```

> **Docker alternative:** `docker compose up litellm` (port 4000).
> **Full guide:** [docs/INTEGRATION.md](./docs/INTEGRATION.md) — model tables, security notes, cost estimates.

## MCP Server Quickstart (Slice 16)

Expose `run_fusion()` as an MCP tool for Claude Desktop, Cursor, or custom agents.

```bash
# Start the MCP server (stdio)
devbox run mcp-server

# Run self-refinement analysis on recent runs
devbox run self-refine --limit 5 --dry-run
```

**Claude Desktop config** (`claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "fusion": {
      "command": "devbox",
      "args": ["run", "mcp-server"],
      "cwd": "/path/to/fusion"
    }
  }
}
```

**3 MCP Tools:** `fusion_run`, `fusion_run_detailed`, `fusion_submit_feedback`
**Example client:** `examples/mcp_client_example.py`
**Full guide:** [docs/INTEGRATION.md](./docs/INTEGRATION.md#mcp-server-fusion-as-agent-tool)

## Integration Targets

- Claude Code (Anthropic compatible → point at LiteLLM proxy)
- Pi-Agent / OpenCode
- Custom agents
- Any OpenAI SDK client via the proxy

## License

MIT
