"""Typer CLI entrypoint for fusion (referenced in pyproject).

Exposes classify, run, stats, eval and version subcommands.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich import print as rprint

from fusion.core.fusion_engine import run_fusion
from fusion.core.scripts.classify_demo import main as classify_main
from fusion.core.scripts.eval import run as eval_run
from fusion.core.scripts.stats import show as stats_show
from fusion.core.utils import configure_logging

app = typer.Typer(help="Fusion Workflow CLI — intelligent routing + ensemble via LiteLLM")


@app.command()
def classify(prompt: str) -> None:
    """Classify a prompt and show routing decision (Slice 2+)."""
    asyncio.run(classify_main(prompt))


@app.command()
def run(
    prompt: str = typer.Argument(..., help="The user prompt to process through fusion"),
) -> None:
    """Run the full fusion workflow on a prompt."""
    result = asyncio.run(run_fusion(prompt))
    rprint(result)


@app.command()
def stats(
    json: bool = typer.Option(False, "--json", help="Output raw JSON instead of tables"),
    path: str = typer.Option("fusion_runs.jsonl", "--path", help="Path to the JSONL run log"),
) -> None:
    """Show aggregated Fusion statistics from the run log."""
    stats_show(json=json, path=path)


@app.command()
def eval(
    limit: int = typer.Option(10, "--limit", help="Maximum number of prompts to evaluate"),
    mode: str = typer.Option(
        "classified",
        "--mode",
        help="Evaluation mode: classified or always_ensemble",
    ),
    output: str = typer.Option("eval/report.md", "--output", help="Markdown report output path"),
) -> None:
    """Run the evaluation harness against golden prompts."""
    eval_run(limit=limit, mode=mode, output=Path(output))


@app.command()
def version() -> None:
    """Show version."""
    from fusion import __version__

    rprint(f"fusion {__version__}")


def main() -> None:
    configure_logging()
    app()


if __name__ == "__main__":
    main()
