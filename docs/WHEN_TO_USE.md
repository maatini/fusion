# Wann Fusion — wann commandcode CLI?

Fusion ist ein **Cost-aware Orchestration Layer**. Die commandcode CLI ist ein **interaktiver Coding-Agent**. Beides ergänzt sich — aber nicht jeder Prompt braucht Fusion.

## Entscheidungsmatrix

| Szenario | Empfehlung | Warum |
|----------|------------|-------|
| Einzelner Coding-Task, interaktiv | **commandcode CLI** | Taste, IDE-Anbindung, `cmd login`, schnelle Iteration |
| Triviale Frage / Lookup | **Fusion `einfach`** oder CLI | Pre-Filter → 1× Flash, messbar via `fusion_runs.jsonl` |
| Batch / viele ähnliche Prompts | **Fusion `batch`** | Flash-Panels, Kostentracking, JSONL |
| Architektur mit hohem Risiko | **Fusion `komplex`** | Ensemble + Judge; Premium Opus bei `risk=high` |
| „Lohnt sich Ensemble?“ | **`devbox run eval-compare`** | Rubric-ROI statt Bauchgefühl |
| Externer Agent (Cursor, Claude Code) | **LiteLLM Proxy** | Ein Endpoint, siehe [INTEGRATION.md](./INTEGRATION.md) |
| Nur ein Modell, kein Routing | **Proxy oder CLI `-m`** | Kein Fusion-Overhead |

## Kurz-Flowchart

```
Prompt
  ├─ Interaktiv coden? ──────────────────────► commandcode CLI
  ├─ Externer Agent über Proxy? ─────────────► devbox run litellm-proxy
  ├─ Kosten + Routing + Logging? ────────────► devbox run fusion-demo
  └─ Komplex + Qualität vs. Kosten? ───────► devbox run eval-compare --rubric-only
```

## API-Keys

| Zugang | Setup |
|--------|-------|
| Fusion / REST (`devbox run fusion-demo`) | `export COMMANDCODE_API_KEY=…` in `~/.zshrc` |
| CLI only | `cmd login` **oder** API-Key (Fusion nutzt REST bevorzugt) |

`COMMANDCODE_API_BASE` muss `https://api.commandcode.ai/provider/v1` sein (nicht `/v1`).

## Typische Devbox-Befehle

```bash
devbox run smoke              # Connectivity
devbox run classify-demo "…"  # Nur Routing (günstig)
devbox run fusion-demo "…"    # End-to-end
devbox run eval-baseline      # 205 Golden Prompts, Metriken (hybrid scoring)
devbox run eval-compare --rubric-only --limit 12
devbox run stats              # Kosten aus JSONL
```

## Was Fusion nicht ist

- Kein Ersatz für die commandcode-IDE-Experience
- Kein eigener Inference-Stack (läuft über LiteLLM + commandcode)
- Kein Garant für bessere Antworten ohne Messung (`eval-compare`)

**Panel/Judge-Referenz:** [README](../README.md#5-kategorien-mit-2-cost-tiers)