"""Typer CLI entrypoint for fusion (referenced in pyproject).

Exposes classify, run, estimate, stats, eval and version subcommands.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import typer
from rich import print as rprint
from rich.json import JSON

from fusion.core.fusion_engine import estimate_run, run_fusion
from fusion.core.scripts.classify_demo import main as classify_main
from fusion.core.scripts.eval import run as eval_run
from fusion.core.scripts.stats import show as stats_show
from fusion.core.utils import configure_logging

app = typer.Typer(help="Fusion Workflow CLI — intelligent routing + ensemble via LiteLLM")

_COMPLEXITY_CHOICES = ("einfach", "mittel", "komplex")


def _as_dict(result: object) -> dict[str, Any]:
    """Normalize run/estimate results to a plain dict."""
    if isinstance(result, dict):
        return result
    to_dict = getattr(result, "to_dict", None)
    if callable(to_dict):
        data = to_dict()
        if isinstance(data, dict):
            return data
    model_dump = getattr(result, "model_dump", None)
    if callable(model_dump):
        data = model_dump()
        if isinstance(data, dict):
            return data
    raise TypeError(f"Cannot convert result of type {type(result)!r} to dict")


def _print_result(result: dict[str, Any], *, as_json: bool, quiet: bool) -> None:
    if quiet:
        rprint(result.get("final_answer", ""))
        return
    if as_json:
        rprint(JSON.from_data(result))
        return
    rprint(result)


@app.command()
def classify(prompt: str) -> None:
    """Classify a prompt and show routing decision (Slice 2+)."""
    asyncio.run(classify_main(prompt))


@app.command()
def run(
    prompt: str = typer.Argument(..., help="The user prompt to process through fusion"),
    force_complexity: str | None = typer.Option(
        None,
        "--force-complexity",
        "-c",
        help="Override complexity: einfach | mittel | komplex",
    ),
    as_json: bool = typer.Option(False, "--json", help="Print full result as JSON"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Print only the final answer"),
) -> None:
    """Run the full fusion workflow on a prompt."""
    if force_complexity is not None and force_complexity not in _COMPLEXITY_CHOICES:
        rprint(
            f"[red]Invalid --force-complexity {force_complexity!r}. "
            f"Use one of: {', '.join(_COMPLEXITY_CHOICES)}[/red]"
        )
        raise typer.Exit(2)

    result = _as_dict(asyncio.run(run_fusion(prompt, force_complexity=force_complexity)))
    _print_result(result, as_json=as_json, quiet=quiet)


@app.command()
def estimate(
    prompt: str = typer.Argument(..., help="Prompt to estimate routing + cost for"),
    use_classifier: bool = typer.Option(
        False,
        "--classify",
        help="Use cheap classifier LLM when pre-filter misses (otherwise heuristic)",
    ),
    force_complexity: str | None = typer.Option(
        None,
        "--force-complexity",
        "-c",
        help="Override complexity: einfach | mittel | komplex",
    ),
    as_json: bool = typer.Option(False, "--json", help="Print estimate as JSON"),
) -> None:
    """Estimate path and USD cost without generating an answer (default: zero LLM)."""
    if force_complexity is not None and force_complexity not in _COMPLEXITY_CHOICES:
        rprint(
            f"[red]Invalid --force-complexity {force_complexity!r}. "
            f"Use one of: {', '.join(_COMPLEXITY_CHOICES)}[/red]"
        )
        raise typer.Exit(2)

    result = _as_dict(
        asyncio.run(
            estimate_run(
                prompt,
                use_classifier=use_classifier,
                force_complexity=force_complexity,
            )
        )
    )

    if as_json:
        rprint(JSON.from_data(result))
        return

    routing = result.get("routing") or {}
    rprint("[bold cyan]Fusion Cost Estimate[/bold cyan]")
    rprint(f"  Path:       {result.get('path', '?')}")
    rprint(f"  Category:   {routing.get('category', '?')}")
    rprint(f"  Ensemble:   {routing.get('use_ensemble', False)}")
    rprint(f"  Critique:   {routing.get('use_self_critique', False)}")
    rprint(f"  Primary:    {routing.get('primary_model', '')}")
    if routing.get("panel"):
        rprint(f"  Panel:      {', '.join(routing.get('panel', []))}")
    rprint(f"  Est. cost:  ${float(result.get('estimated_cost_usd', 0)):.6f}")
    rprint(f"  Panel:      ${float(result.get('estimated_panel_cost_usd', 0)):.6f}")
    rprint(f"  Judge:      ${float(result.get('estimated_judge_cost_usd', 0)):.6f}")
    rprint(f"  Critique:   ${float(result.get('estimated_critique_cost_usd', 0)):.6f}")
    rprint(f"  Zero-LLM:   {result.get('zero_llm_estimate', True)}")
    if result.get("notes"):
        rprint(f"  Notes:      {result['notes']}")


@app.command()
def stats(
    json_out: bool = typer.Option(False, "--json", help="Output raw JSON instead of tables"),
    path: str = typer.Option("fusion_runs.jsonl", "--path", help="Path to the JSONL run log"),
) -> None:
    """Show aggregated Fusion statistics from the run log."""
    stats_show(json=json_out, path=path)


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
