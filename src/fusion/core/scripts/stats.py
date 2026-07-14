"""Slice 5 vertical demo: show aggregated stats from fusion_runs.jsonl.

Usage inside devbox:
    devbox run stats
    devbox run stats --json
"""

from __future__ import annotations

import typer
from rich import box
from rich import print as rprint
from rich.console import Console
from rich.json import JSON
from rich.table import Table

from fusion.core.utils import configure_logging
from fusion.core.utils.cost_tracker import DEFAULT_RUN_LOG, compute_stats, load_runs

app = typer.Typer(help="Show Fusion run statistics")
console = Console()


@app.command()
def show(
    json: bool = typer.Option(False, "--json", help="Output raw JSON instead of tables"),
    path: str = typer.Option(str(DEFAULT_RUN_LOG), "--path", help="Path to the JSONL run log"),
) -> None:
    """Load run records and print aggregated stats."""
    runs = load_runs(path)
    stats = compute_stats(runs)

    if json:
        rprint(JSON.from_data(stats))
        return

    if stats.get("count", 0) == 0:
        rprint(f"[yellow]No runs found in {path}. Run a few prompts first.[/yellow]")
        raise typer.Exit(1)

    rprint(f"[bold cyan]Fusion Stats[/bold cyan] — source: {path}")

    summary = Table(box=box.MINIMAL_DOUBLE_HEAD)
    summary.add_column("Metric", style="bold")
    summary.add_column("Value")
    summary.add_row("Runs", str(stats["count"]))
    summary.add_row("Total cost", f"${stats['total_cost_usd']:.6f}")
    summary.add_row("Avg cost/run", f"${stats['avg_cost_usd']:.6f}")
    summary.add_row("Avg latency", f"{stats['avg_latency_s']:.3f}s")
    summary.add_row("Rule-based rate", f"{stats['rule_based_rate']:.0%}")
    summary.add_row("Ensemble rate", f"{stats['ensemble_rate']:.0%}")
    summary.add_row("Success rate", f"{stats['success_rate']:.0%}")
    console.print(summary)

    by_category = stats.get("by_category", {})
    if by_category:
        cat_table = Table(title="By category", box=box.SIMPLE)
        cat_table.add_column("Category")
        cat_table.add_column("Runs")
        cat_table.add_column("Avg cost")
        cat_table.add_column("Avg latency")
        cat_table.add_column("Rule %")
        cat_table.add_column("Ensemble %")
        cat_table.add_column("Success %")
        for category, bucket in by_category.items():
            cat_table.add_row(
                category,
                str(bucket["count"]),
                f"${bucket['avg_cost_usd']:.6f}",
                f"{bucket['avg_latency_s']:.3f}s",
                f"{bucket['rule_based_rate']:.0%}",
                f"{bucket['ensemble_rate']:.0%}",
                f"{bucket['success_rate']:.0%}",
            )
        console.print(cat_table)

    by_complexity = stats.get("by_complexity", {})
    if by_complexity:
        comp_table = Table(title="By complexity", box=box.SIMPLE)
        comp_table.add_column("Complexity")
        comp_table.add_column("Runs")
        comp_table.add_column("Avg cost")
        comp_table.add_column("Avg latency")
        comp_table.add_column("Rule %")
        comp_table.add_column("Ensemble %")
        comp_table.add_column("Success %")
        for complexity, bucket in by_complexity.items():
            comp_table.add_row(
                complexity,
                str(bucket["count"]),
                f"${bucket['avg_cost_usd']:.6f}",
                f"{bucket['avg_latency_s']:.3f}s",
                f"{bucket['rule_based_rate']:.0%}",
                f"{bucket['ensemble_rate']:.0%}",
                f"{bucket['success_rate']:.0%}",
            )
        console.print(comp_table)


def main() -> None:
    configure_logging()
    app()


if __name__ == "__main__":
    main()
