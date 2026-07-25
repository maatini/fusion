"""Tests for the Fusion MCP Server (Slice 16).


Tests the MCP tools directly by calling the decorated functions
and mocking their dependencies. This avoids anyio transport complexity.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from fusion.advanced.scripts.mcp_server import (
    fusion_run,
    fusion_run_detailed,
    fusion_submit_feedback,
)

pytestmark = pytest.mark.advanced


class TestFusionRunTool:
    """Tests for the fusion_run MCP tool."""

    @pytest.mark.asyncio
    async def test_fusion_run_returns_json_with_expected_keys(self) -> None:
        """Call fusion_run and verify the JSON response structure."""
        mock_result = {
            "final_answer": "TCP is connection-oriented, UDP is connectionless.",
            "total_cost_usd": 0.0001,
            "classification": {
                "complexity": "einfach",
                "task_type": "simple",
                "confidence": 0.95,
            },
            "routing": {
                "use_ensemble": False,
                "primary_model": "commandcode/deepseek/deepseek-v4-flash",
                "category": "reasoning",
            },
        }

        with patch(
            "fusion.advanced.scripts.mcp_server.run_fusion", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = mock_result
            result = await fusion_run("Explain TCP vs UDP")

        data = json.loads(result)
        assert data["final_answer"] == mock_result["final_answer"]
        assert data["total_cost_usd"] == 0.0001
        assert "classification" in data
        assert "routing" in data

    @pytest.mark.asyncio
    async def test_fusion_run_passes_prompt_correctly(self) -> None:
        """Verify the prompt argument is forwarded to run_fusion."""
        with patch(
            "fusion.advanced.scripts.mcp_server.run_fusion", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = {
                "final_answer": "ok",
                "total_cost_usd": 0.0,
                "classification": {},
                "routing": {},
            }
            await fusion_run("Write a haiku about coding")

        mock_run.assert_called_once_with("Write a haiku about coding")


class TestFusionRunDetailedTool:
    """Tests for the fusion_run_detailed MCP tool."""

    @pytest.mark.asyncio
    async def test_fusion_run_detailed_returns_full_result(self) -> None:
        """Call fusion_run_detailed and verify the full result is returned."""
        mock_result = {
            "final_answer": "Detailed answer",
            "total_cost_usd": 0.005,
            "classification": {"complexity": "komplex"},
            "routing": {"use_ensemble": True},
            "answers": [
                {"model": "m1", "content": "candidate 1", "cost_usd": 0.002},
            ],
            "judge": {"analysis": "good", "confidence_score": 0.9},
            "prompt": "test",
        }

        with patch(
            "fusion.advanced.scripts.mcp_server.run_fusion", new_callable=AsyncMock
        ) as mock_run:
            mock_run.return_value = mock_result
            result = await fusion_run_detailed("Complex architecture question")

        data = json.loads(result)
        assert data["final_answer"] == "Detailed answer"
        assert data["answers"][0]["model"] == "m1"
        assert data["judge"]["confidence_score"] == 0.9


class TestFusionSubmitFeedbackTool:
    """Tests for the fusion_submit_feedback MCP tool."""

    @pytest.mark.asyncio
    async def test_submit_feedback_valid_score(self) -> None:
        """Submit feedback with a valid score returns ok."""
        with patch("fusion.advanced.scripts.mcp_server.append_feedback") as mock_append:
            result = await fusion_submit_feedback(
                run_id="abc12345", score=4, comments="Good answer"
            )

        data = json.loads(result)
        assert data["status"] == "ok"
        assert "feedback_id" in data
        mock_append.assert_called_once()

    @pytest.mark.asyncio
    async def test_submit_feedback_score_zero_rejected(self) -> None:
        """Score of 0 is rejected."""
        result = await fusion_submit_feedback(run_id="abc12345", score=0, comments="")
        data = json.loads(result)
        assert data["status"] == "error"

    @pytest.mark.asyncio
    async def test_submit_feedback_score_six_rejected(self) -> None:
        """Score of 6 is rejected."""
        result = await fusion_submit_feedback(run_id="abc12345", score=6, comments="")
        data = json.loads(result)
        assert data["status"] == "error"

    @pytest.mark.asyncio
    async def test_submit_feedback_default_comments(self) -> None:
        """Submit feedback without optional comments works."""
        with patch("fusion.advanced.scripts.mcp_server.append_feedback") as mock_append:
            result = await fusion_submit_feedback(run_id="abc12345", score=3)

        data = json.loads(result)
        assert data["status"] == "ok"
        call_args = mock_append.call_args[0][0]
        assert call_args["comments"] == ""
