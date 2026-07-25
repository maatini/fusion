"""CLI coverage tests (Slice 22 / P0) — Typer entrypoints without live LLM calls."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from fusion.core.cli import app as fusion_app
from fusion.core.scripts.stats import app as stats_app

pytestmark = pytest.mark.core

runner = CliRunner()


def test_cli_version() -> None:
    result = runner.invoke(fusion_app, ["version"])
    assert result.exit_code == 0
    assert "fusion" in result.stdout.lower()
    assert "0." in result.stdout


def test_cli_stats_json_empty(tmp_path: Path) -> None:
    """--json prints stats even for empty logs (no early Exit)."""
    empty_log = tmp_path / "empty_runs.jsonl"
    empty_log.write_text("", encoding="utf-8")
    result = runner.invoke(fusion_app, ["stats", "--json", "--path", str(empty_log)])
    assert result.exit_code == 0
    assert "count" in result.stdout.lower() or "0" in result.stdout


def test_cli_stats_json_with_runs(tmp_path: Path) -> None:
    log = tmp_path / "runs.jsonl"
    record = {
        "run_id": "abc123",
        "timestamp": "2026-06-15T12:00:00Z",
        "prompt": "hi",
        "prompt_hash": "h1",
        "complexity": "einfach",
        "task_type": "coding",
        "category": "coding",
        "rule_based": True,
        "use_ensemble": False,
        "panel": ["commandcode/deepseek/deepseek-v4-flash"],
        "judge_model": "",
        "judge_type": "standard",
        "answers": [],
        "final_answer": "ok",
        "total_cost_usd": 0.001,
        "total_latency_s": 0.5,
        "success": True,
        "classifier_confidence": 0.9,
        "escalation_recommended": False,
    }
    log.write_text(json.dumps(record) + "\n", encoding="utf-8")
    # single-command Typer app: invoke options without "show"
    result = runner.invoke(stats_app, ["--json", "--path", str(log)])
    assert result.exit_code == 0, result.stdout
    assert "count" in result.stdout or "1" in result.stdout


def test_cli_stats_table_empty(tmp_path: Path) -> None:
    empty_log = tmp_path / "empty.jsonl"
    empty_log.write_text("", encoding="utf-8")
    result = runner.invoke(stats_app, ["--path", str(empty_log)])
    assert result.exit_code == 1
    assert "No runs" in result.stdout or "no runs" in result.stdout.lower()


def test_cli_run_mocked() -> None:
    mock_result = {
        "final_answer": "42",
        "total_cost_usd": 0.001,
        "classification": {"complexity": "einfach"},
        "routing": {},
        "answers": [],
        "judge": {},
        "critique": None,
        "prompt": "What is 2+2?",
    }
    with patch(
        "fusion.core.cli.run_fusion",
        new_callable=AsyncMock,
        return_value=mock_result,
    ):
        result = runner.invoke(fusion_app, ["run", "What is 2+2?"])
    assert result.exit_code == 0
    assert "42" in result.stdout


def test_cli_run_quiet() -> None:
    mock_result = {
        "final_answer": "ONLY_ANSWER",
        "total_cost_usd": 0.001,
        "classification": {},
        "routing": {},
        "answers": [],
        "judge": {},
        "critique": None,
        "prompt": "x",
    }
    with patch(
        "fusion.core.cli.run_fusion",
        new_callable=AsyncMock,
        return_value=mock_result,
    ) as mock_run:
        result = runner.invoke(
            fusion_app,
            ["run", "x", "--quiet", "--force-complexity", "einfach"],
        )
    assert result.exit_code == 0
    assert "ONLY_ANSWER" in result.stdout
    mock_run.assert_awaited_once()
    assert mock_run.await_args.kwargs.get("force_complexity") == "einfach"


def test_cli_run_json() -> None:
    mock_result = {
        "final_answer": "js",
        "total_cost_usd": 0.0,
        "classification": {"complexity": "einfach"},
        "routing": {"category": "coding"},
        "answers": [],
        "judge": {},
        "critique": None,
        "prompt": "p",
    }
    with patch(
        "fusion.core.cli.run_fusion",
        new_callable=AsyncMock,
        return_value=mock_result,
    ):
        result = runner.invoke(fusion_app, ["run", "p", "--json"])
    assert result.exit_code == 0
    assert "final_answer" in result.stdout or "js" in result.stdout


def test_cli_run_invalid_complexity() -> None:
    result = runner.invoke(fusion_app, ["run", "p", "--force-complexity", "nope"])
    assert result.exit_code == 2


def test_cli_estimate_json() -> None:
    mock_est = {
        "prompt": "hi",
        "path": "einfach",
        "estimated_cost_usd": 0.0001,
        "estimated_panel_cost_usd": 0.0001,
        "estimated_judge_cost_usd": 0.0,
        "estimated_critique_cost_usd": 0.0,
        "zero_llm_estimate": True,
        "notes": "test",
        "classification": {"complexity": "einfach"},
        "routing": {
            "category": "coding",
            "use_ensemble": False,
            "use_self_critique": False,
            "primary_model": "m",
            "panel": ["m"],
        },
    }
    with patch(
        "fusion.core.cli.estimate_run",
        new_callable=AsyncMock,
        return_value=mock_est,
    ):
        result = runner.invoke(fusion_app, ["estimate", "hi", "--json"])
    assert result.exit_code == 0
    assert "estimated_cost_usd" in result.stdout or "0.0001" in result.stdout


def test_cli_estimate_table() -> None:
    mock_est = {
        "prompt": "hi",
        "path": "mittel",
        "estimated_cost_usd": 0.002,
        "estimated_panel_cost_usd": 0.0015,
        "estimated_judge_cost_usd": 0.0,
        "estimated_critique_cost_usd": 0.0005,
        "zero_llm_estimate": True,
        "notes": "heuristic",
        "classification": {"complexity": "mittel"},
        "routing": {
            "category": "reasoning",
            "use_ensemble": False,
            "use_self_critique": True,
            "primary_model": "strong",
            "panel": ["strong"],
        },
    }
    with patch(
        "fusion.core.cli.estimate_run",
        new_callable=AsyncMock,
        return_value=mock_est,
    ):
        result = runner.invoke(fusion_app, ["estimate", "hi"])
    assert result.exit_code == 0
    assert "Cost Estimate" in result.stdout or "mittel" in result.stdout


def test_cli_classify_mocked() -> None:
    with patch(
        "fusion.core.cli.classify_main",
        new_callable=AsyncMock,
        return_value=None,
    ) as mock_classify:
        result = runner.invoke(fusion_app, ["classify", "Write a REST API"])
    assert result.exit_code == 0
    mock_classify.assert_awaited_once()


def test_cli_eval_mocked(tmp_path: Path) -> None:
    out = tmp_path / "report.md"
    with patch("fusion.core.cli.eval_run") as mock_eval:
        result = runner.invoke(
            fusion_app,
            ["eval", "--limit", "2", "--mode", "classified", "--output", str(out)],
        )
    assert result.exit_code == 0
    mock_eval.assert_called_once()
    call_kwargs = mock_eval.call_args.kwargs
    assert call_kwargs["limit"] == 2
    assert call_kwargs["mode"] == "classified"


def test_cost_calibrate_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fusion.core.scripts import cost_calibrate

    missing = tmp_path / "no_runs.jsonl"
    monkeypatch.setattr(cost_calibrate, "DEFAULT_RUN_LOG", str(missing))
    monkeypatch.setattr("sys.argv", ["cost_calibrate", "--json"])
    cost_calibrate.main()  # should not raise


def test_cost_calibrate_with_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fusion.core.scripts import cost_calibrate

    log = tmp_path / "runs.jsonl"
    log.write_text("", encoding="utf-8")
    monkeypatch.setattr(cost_calibrate, "DEFAULT_RUN_LOG", str(log))
    monkeypatch.setattr("sys.argv", ["cost_calibrate", "--json"])
    with patch(
        "fusion.core.scripts.cost_calibrate.calibrate_cost_model",
        return_value={
            "runs_analyzed": 0,
            "api_runs": 0,
            "cli_runs": 0,
            "chars_per_token": 4.0,
            "chars_per_token_samples": 0,
            "per_model_accuracy": {},
        },
    ):
        cost_calibrate.main()


def test_smoke_main_mocked() -> None:
    from fusion.core.scripts import smoke

    with patch(
        "fusion.core.scripts.smoke.call_model",
        new_callable=AsyncMock,
        return_value={
            "content": "PONG",
            "error": False,
            "cost_usd": 0.0,
            "latency_s": 0.1,
            "model": "test",
        },
    ):
        code = __import__("asyncio").run(smoke.main())
    assert code == 0


def test_classify_demo_main_mocked() -> None:
    from fusion.core.scripts import classify_demo

    mock_cls = MagicMock()
    mock_cls.to_dict.return_value = {
        "complexity": "einfach",
        "task_type": "coding",
        "confidence": 0.9,
        "classification_source": "rule",
        "risk_level": "low",
        "cost_budget": "low",
    }
    mock_cls.complexity = "einfach"
    mock_cls.task_type = "coding"
    mock_cls.confidence = 0.9
    mock_cls.classification_source = "rule"
    mock_cls.risk_level = "low"
    mock_cls.cost_budget = "low"

    with patch(
        "fusion.core.scripts.classify_demo.classify_with_prefilter",
        new_callable=AsyncMock,
        return_value=mock_cls,
    ):
        # classify_demo.main may take prompt arg
        import inspect

        sig = inspect.signature(classify_demo.main)
        if len(sig.parameters) >= 1:
            __import__("asyncio").run(classify_demo.main("Was ist 2+2?"))
        else:
            __import__("asyncio").run(classify_demo.main())


def test_fusion_demo_main_mocked() -> None:
    from fusion.core.scripts import fusion_demo

    mock_result = {
        "final_answer": "ok",
        "total_cost_usd": 0.001,
        "classification": {"complexity": "einfach", "task_type": "coding"},
        "routing": {
            "use_ensemble": False,
            "use_self_critique": False,
            "primary_model": "m",
            "panel": [],
            "category": "coding",
            "judge_model": "",
            "judge_type": "standard",
            "rule_based": True,
            "cost_budget": "low",
            "cost_optimization": "",
            "panel_estimated_cost": 0.0,
            "judge_estimated_cost": 0.0,
        },
        "answers": [{"content": "ok", "cost_usd": 0.001, "latency_s": 0.1, "error": False}],
        "judge": {},
        "critique": None,
        "prompt": "hi",
    }
    with patch(
        "fusion.core.scripts.fusion_demo.run_fusion",
        new_callable=AsyncMock,
        return_value=mock_result,
    ):
        __import__("asyncio").run(fusion_demo.main("hi"))
