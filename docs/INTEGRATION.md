# Integration Guide (LiteLLM Proxy for external tools)

## Goal

Point Claude Code, OpenCode, Pi-Agent, Cursor, custom agents etc. at a single LiteLLM instance that fronts commandcode.ai + fallbacks.

## Fusion Categories (5)

| Category | Description |
|----------|-------------|
| coding | Code, debugging, large codebases |
| reasoning | Math, science, general Q&A |
| architecture | System design, agents, long-horizon |
| batch | High-volume, repetitive tasks |
| other | Fallback |

**Panel / Judge mapping:** [README — 5 Kategorien](../README.md#5-kategorien-mit-2-cost-tiers) · Code: `CATEGORY_CONFIGS` in `src/fusion/config.py`.

**Legacy aliases** (classifier/eval): `math_science`→`reasoning`, `long_context`→`coding`, `high_volume`→`batch`, `agentic`→`architecture`, `general`→`reasoning`.

## Start the proxy

### Inside Devbox (recommended)

```bash
devbox run litellm-proxy
```

Runs on `http://localhost:28183`.

### With Docker

```bash
docker compose up litellm
```

Runs on `http://localhost:4000`.

### Verify

```bash
curl http://localhost:28183/v1/models \
  -H "Authorization: Bearer sk-fusion-local-master"
```

## Tool configuration examples

### Claude Code (Anthropic compatible)

```bash
export ANTHROPIC_BASE_URL=http://localhost:28183
export ANTHROPIC_API_KEY=sk-fusion-local-master
```

### OpenCode / Cursor / Pi-Agent (OpenAI compatible)

```bash
export OPENAI_BASE_URL=http://localhost:28183/v1
export OPENAI_API_KEY=sk-fusion-local-master
```

### Python / OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:28183/v1",
    api_key="sk-fusion-local-master",
)
response = client.chat.completions.create(
    model="commandcode/deepseek/deepseek-v4-pro",
    messages=[{"role": "user", "content": "Write a Python function to parse nginx logs"}],
)
print(response.choices[0].message.content)
```

### Test script

```bash
devbox run proxy-test
# Docker: FUSION_PROXY_URL=http://localhost:4000/v1 devbox run proxy-test
```

## MCP Server (Fusion as Agent Tool)

Expose `run_fusion()` as an MCP tool for agents (Claude Desktop, Cursor, custom MCP clients).

### Start the MCP server

```bash
devbox run mcp-server
```

Runs via stdio transport (default for Claude Desktop / Cursor integration).

### Configure Claude Desktop

Add to `claude_desktop_config.json`:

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

### Configure Cursor

Add to Cursor's MCP settings (`.cursor/mcp.json`):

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

### Available Tools

| Tool | Description |
|------|-------------|
| `fusion_run(prompt)` | Run Fusion pipeline, returns final_answer + cost + classification |
| `fusion_run_detailed(prompt)` | Full result with all model answers, judge, critique |
| `fusion_submit_feedback(run_id, score, comments)` | Submit quality feedback (score 1-5) |

### Python Client Example

```python
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async with stdio_client(StdioServerParameters(
    command="devbox", args=["run", "mcp-server"]
)) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        result = await session.call_tool("fusion_run", {"prompt": "Explain TCP vs UDP"})
```

Full example: `examples/mcp_client_example.py`

## Picking models manually (no Fusion routing)

When using the proxy directly without `run_fusion()`:

| Task | Suggested model |
|------|-----------------|
| Trivial / batch | `commandcode/deepseek/deepseek-v4-flash`, `commandcode/stepfun/Step-3.7-Flash` |
| Coding / reasoning | `commandcode/deepseek/deepseek-v4-pro` |
| Architecture / agents | `commandcode/Qwen/Qwen3.7-Max`, `commandcode/zai-org/GLM-5.1` |
| Long-context code | `commandcode/moonshotai/Kimi-K2.7-Code` |

## Security notes

- `LITELLM_MASTER_KEY` in `devbox.json` is for local use only (`sk-fusion-local-master`).
- Production: use a strong random key via secrets manager.
- Never commit API keys; export `COMMANDCODE_API_KEY` in your shell profile.

## Cost notes

**2 tiers** inside Fusion routing:

| Tier | Classifier `cost_budget` | Typical models | Use case |
|------|--------------------------|----------------|----------|
| cheap | `low` | Step Flash, MiniMax Free, DeepSeek Flash | batch, einfach |
| strong | `balanced`, `high` | DeepSeek V4 Pro, Qwen 3.7, GLM-5.1, MiMo, Kimi | mittel, komplex |

- **Category judges** (only `komplex`): coding/other → DeepSeek Pro; reasoning → Qwen 3.7 Max; architecture → Qwen 3.7 Max (+ Opus 4.8 premium); batch → DeepSeek Flash.
- **Premium judge** (Claude Opus 4.8): only for critical `architecture` decisions via `run_fusion()` — not exposed as default proxy model.

See `config/litellm_config.yaml` and `docker-compose.yml`.