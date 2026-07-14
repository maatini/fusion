"""Dynamic weight optimization CLI (Slice 20).

Analyzes fusion runs and feedback to propose and apply weight adjustments
for models in each category using Exponential Moving Average.

Usage (inside devbox):
    devbox run weight-optimize --analyze --last-days 30
    devbox run weight-optimize --apply --dry-run
    devbox run weight-optimize --apply
    devbox run weight-optimize --show
"""

from __future__ import annotations

from typing import Annotated

import typer
from rich import print as rprint
from rich.panel import Panel
from rich.table import Table

from fusion.advanced.utils.weight_optimizer import (
    DYNAMIC_WEIGHTS_PATH,
    EMA_ALPHA,
    MIN_DELTA,
    MIN_SAMPLES,
    DynamicWeights,
    WeightAdjustment,
    apply_adjustments,
    compute_weight_adjustments,
    load_dynamic_weights,
)
from fusion.core.utils import configure_logging
from fusion.core.utils.cost_tracker import load_feedback, load_runs

app = typer.Typer(
    help="Dynamic weight optimization — analyze runs & feedback to adjust model weights"
)


def _render_adjustments_table(adjustments: list[WeightAdjustment]) -> None:
    """Render a rich table of weight adjustments."""
    if not adjustments:
        rprint("[yellow]No adjustments computed (insufficient data)[/yellow]")
        return

    sig = [a for a in adjustments if a.is_significant]
    insig = [a for a in adjustments if not a.is_significant]

    table = Table(
        title="Weight Adjustments",
        caption=f"{len(sig)} significant, {len(insig)} below threshold ({MIN_DELTA})",
    )
    table.add_column("Model", style="cyan", no_wrap=True)
    table.add_column("Category", style="magenta")
    table.add_column("Current", justify="right")
    table.add_column("Proposed", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Confidence", justify="right")
    table.add_column("Samples", justify="right")
    table.add_column("Reason")

    for a in adjustments:
        style = "green" if a.is_significant else "dim"
        sign = "+" if a.delta >= 0 else ""
        table.add_row(
            a.model_id.split("/")[-1] if "/" in a.model_id else a.model_id,
            a.category,
            f"{a.current_weight:.2f}",
            f"[{style}]{a.proposed_weight:.2f}[/{style}]"
            if a.is_significant
            else f"{a.proposed_weight:.2f}",
            f"[{style}]{sign}{a.delta:.3f}[/{style}]"
            if a.is_significant
            else f"{sign}{a.delta:.3f}",
            f"{a.confidence:.0%}",
            str(a.sample_count),
            a.reason[:80],
        )

    rprint(table)


def _render_current_weights(dw: DynamicWeights) -> None:
    """Render a table of currently active dynamic weights."""
    if not dw.weights:
        rprint("[dim]No dynamic weights active — using DEFAULT_WEIGHTS from config.py[/dim]")
        return

    table = Table(title=f"Active Dynamic Weights ({len(dw.weights)} entries)")
    table.add_column("Model", style="cyan")
    table.add_column("Category", style="magenta")
    table.add_column("Weight", justify="right")
    table.add_column("Original", justify="right")
    table.add_column("Confidence", justify="right")
    table.add_column("Samples", justify="right")
    table.add_column("Last Updated")

    for _key, w in sorted(dw.weights.items()):
        short_name = w.model_id.split("/")[-1] if "/" in w.model_id else w.model_id
        delta = w.weight - w.original_weight
        sign = "+" if delta >= 0 else ""
        table.add_row(
            short_name,
            w.category,
            f"[bold]{w.weight:.2f}[/bold] ({sign}{delta:.2f})",
            f"{w.original_weight:.2f}",
            f"{w.confidence:.0%}",
            str(w.samples),
            w.last_updated[:10],
        )

    rprint(table)


@app.command()
def analyze(
    last_days: Annotated[
        int, typer.Option("--last-days", "-d", help="Number of days of runs to analyze")
    ] = 30,
    alpha: Annotated[
        float, typer.Option("--alpha", "-a", help="EMA smoothing factor (0-1)")
    ] = EMA_ALPHA,
    min_samples: Annotated[
        int, typer.Option("--min-samples", "-m", help="Minimum samples per model")
    ] = MIN_SAMPLES,
) -> None:
    """Analyze runs and feedback to compute proposed weight adjustments.

    Reads fusion_runs.jsonl and fusion_feedback.jsonl, computes per-model
    performance metrics, and displays proposed weight changes using EMA.
    No files are modified.

    Examples:
        devbox run weight-optimize --analyze
        devbox run weight-optimize --analyze --last-days 14 --alpha 0.5
    """
    configure_logging()

    rprint(Panel.fit("[bold]Weight Optimization Analysis[/bold]", border_style="blue"))
    rprint(f"  Period: last {last_days} days | EMA alpha: {alpha} | Min samples: {min_samples}")

    runs = load_runs()
    feedback_list = load_feedback()

    if not runs:
        rprint("\n[yellow]No runs found in fusion_runs.jsonl[/yellow]")
        rprint("[dim]Run some fusion demos first to collect data[/dim]")
        return

    rprint(f"\n  Runs loaded: {len(runs)} | Feedback records: {len(feedback_list)}")

    adjustments = compute_weight_adjustments(
        runs=runs,
        feedback_list=feedback_list,
        days=last_days,
        alpha=alpha,
        min_samples=min_samples,
    )

    rprint()
    _render_adjustments_table(adjustments)

    if adjustments:
        sig = [a for a in adjustments if a.is_significant]
        if sig:
            rprint(f"\n[green]{len(sig)} significant adjustment(s) ready to apply[/green]")
            rprint("[dim]Run: devbox run weight-optimize --apply --dry-run[/dim]")
        else:
            rprint("\n[yellow]No significant adjustments (all deltas < {MIN_DELTA})[/yellow]")


@app.command()
def apply(
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Preview changes without applying")
    ] = False,
    last_days: Annotated[
        int, typer.Option("--last-days", "-d", help="Number of days of runs to analyze")
    ] = 30,
    alpha: Annotated[
        float, typer.Option("--alpha", "-a", help="EMA smoothing factor (0-1)")
    ] = EMA_ALPHA,
    min_samples: Annotated[
        int, typer.Option("--min-samples", "-m", help="Minimum samples per model")
    ] = MIN_SAMPLES,
    force: Annotated[
        bool, typer.Option("--force", "-f", help="Apply even without confirmation")
    ] = False,
) -> None:
    """Apply dynamic weight adjustments to config/dynamic_weights.json.

    Computes weight adjustments from run and feedback data, then persists
    significant changes. Use --dry-run to preview without writing.

    Examples:
        devbox run weight-optimize --apply --dry-run
        devbox run weight-optimize --apply
        devbox run weight-optimize --apply --force
    """
    configure_logging()

    rprint(Panel.fit("[bold]Apply Dynamic Weights[/bold]", border_style="blue"))
    rprint(f"  Period: last {last_days} days | EMA alpha: {alpha} | Min samples: {min_samples}")

    runs = load_runs()
    feedback_list = load_feedback()

    if not runs:
        rprint("\n[yellow]No runs found. Cannot compute adjustments.[/yellow]")
        return

    rprint(f"\n  Runs loaded: {len(runs)} | Feedback records: {len(feedback_list)}")

    adjustments = compute_weight_adjustments(
        runs=runs,
        feedback_list=feedback_list,
        days=last_days,
        alpha=alpha,
        min_samples=min_samples,
    )

    rprint()
    _render_adjustments_table(adjustments)

    sig = [a for a in adjustments if a.is_significant]
    if not sig:
        rprint("\n[yellow]No significant adjustments to apply[/yellow]")
        return

    rprint(f"\n[bold]{len(sig)} significant adjustment(s) to apply[/bold]")

    if dry_run:
        rprint("[bold yellow]DRY RUN — no changes written to disk[/bold yellow]")
        return

    # Show existing dynamic weights for context
    existing = load_dynamic_weights()
    if existing.weights:
        rprint(f"\n[dim]Currently active dynamic weights: {len(existing.weights)} entries[/dim]")

    if not force and not typer.confirm(
        f"\nApply {len(sig)} weight adjustments to {DYNAMIC_WEIGHTS_PATH}?",
        default=False,
    ):
        rprint("[dim]Cancelled[/dim]")
        return

    updated = apply_adjustments(sig)
    rprint(f"\n[green]Applied {len(sig)} adjustments to {DYNAMIC_WEIGHTS_PATH}[/green]")
    rprint(f"  Total dynamic weight entries: {len(updated.weights)}")
    rprint(f"  Last updated: {updated.last_updated}")

    # Invalidate the config.py cache so next routing uses new weights
    from fusion.core.config import invalidate_dynamic_weights_cache

    invalidate_dynamic_weights_cache()
    rprint("  [dim]Dynamic weight cache invalidated — next routing reads new weights[/dim]")


@app.command()
def show() -> None:
    """Display currently active dynamic weights.

    Shows entries from config/dynamic_weights.json with their
    current weight, original weight, and metadata.

    Example:
        devbox run weight-optimize --show
    """
    configure_logging()

    dw = load_dynamic_weights()

    rprint(Panel.fit("[bold]Dynamic Weights Summary[/bold]", border_style="blue"))

    if dw.weights:
        rprint(f"  Version: {dw.version} | Last updated: {dw.last_updated}")
        rprint(f"  Period: {dw.analysis_period_days} days")
        rprint(f"  Data: {dw.runs_analyzed} runs, {dw.feedback_analyzed} feedback records")
        rprint()

    _render_current_weights(dw)


if __name__ == "__main__":
    app()
