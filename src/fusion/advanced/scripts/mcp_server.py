"""Fusion MCP Server — exposes run_fusion as an MCP tool for agents.

Usage (inside devbox):
    devbox run mcp-server
    # or
    uv run python -m fusion.advanced.scripts.mcp_server

Transport: stdio (default for Claude Desktop, Cursor, etc.)
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from mcp.server.fastmcp import FastMCP

from fusion.core.fusion_engine import run_fusion
from fusion.core.utils.cost_tracker import append_feedback

mcp = FastMCP("Fusion Workflow", json_response=True)


@mcp.tool()
async def fusion_run(prompt: str) -> str:
    """Run the Fusion intelligent routing + ensemble workflow on a prompt.

    Fusion classifies the prompt's complexity, selects optimal models,
    and returns a synthesized answer. For simple prompts this uses a
    single cheap model; for medium prompts a strong model with self-critique;
    for complex prompts a full ensemble with a weighted judge.

    Args:
        prompt: The user prompt to process through the Fusion pipeline.

    Returns:
        JSON string with final_answer, total_cost_usd, classification, and routing.
    """
    result: dict[str, Any] = await run_fusion(prompt)

    return json.dumps(
        {
            "final_answer": result.get("final_answer", ""),
            "total_cost_usd": result.get("total_cost_usd", 0.0),
            "classification": result.get("classification", {}),
            "routing": result.get("routing", {}),
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
async def fusion_run_detailed(prompt: str) -> str:
    """Run Fusion and return the complete result including all internal details.

    Includes raw model answers, judge analysis, critique, and cost breakdown.
    Use this when you need full observability into the Fusion pipeline.

    Args:
        prompt: The user prompt to process through the Fusion pipeline.

    Returns:
        JSON string with the complete run_fusion() result dict.
    """
    result: dict[str, Any] = await run_fusion(prompt)
    return json.dumps(result, ensure_ascii=False, indent=2, default=str)


@mcp.tool()
async def fusion_submit_feedback(
    run_id: str,
    score: int,
    comments: str = "",
) -> str:
    """Submit human feedback on a Fusion run to help improve the system.

    Feedback is stored in fusion_feedback.jsonl and used by the
    prompt optimizer and self-refinement tools.

    Args:
        run_id: The run_id from a previous fusion_run or fusion_run_detailed call.
        score: Quality score from 1 (poor) to 5 (excellent).
        comments: Optional free-text comments about the answer quality.

    Returns:
        JSON string with status and feedback_id.
    """
    if not 1 <= score <= 5:
        return json.dumps({"status": "error", "message": "score must be 1-5"})

    feedback_id = str(uuid.uuid4())[:8]
    record = {
        "feedback_id": feedback_id,
        "run_id": run_id,
        "score": score,
        "comments": comments,
        "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    append_feedback(record)

    return json.dumps({"status": "ok", "feedback_id": feedback_id})


def main() -> None:
    """Entry point for devbox run mcp-server."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
