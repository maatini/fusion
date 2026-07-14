"""Cost calibration script — analyzes fusion_runs.jsonl for estimation accuracy.

Usage:
    devbox run cost-calibrate              # Print calibration report
    devbox run cost-calibrate --json       # Machine-readable JSON output
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from fusion.core.utils.cost_tracker import DEFAULT_RUN_LOG, calibrate_cost_model

console = Console()


def main() -> None:
    json_mode = "--json" in sys.argv
    path = DEFAULT_RUN_LOG

    if not Path(path).exists():
        if json_mode:
            print(json.dumps({"error": "no runs file", "runs_analyzed": 0}))
        else:
            console.print(
                "[yellow]No fusion_runs.jsonl found.[/yellow] "
                "Run `devbox run fusion-demo` a few times first."
            )
        return

    result = calibrate_cost_model(path)

    if json_mode:
        print(json.dumps(result, indent=2, default=str))
        return

    # Rich-formatted output
    console.print()
    console.print("[bold]🔬 Cost Calibration Report[/bold]\n")

    console.print(f"Runs analyzed: [cyan]{result['runs_analyzed']}[/cyan]")
    console.print(f"  API runs (real usage): {result['api_runs']}")
    console.print(f"  CLI runs (heuristic):  {result['cli_runs']}")
    console.print()

    # chars-per-token
    console.print("[bold]Chars per Token Ratio[/bold]")
    console.print(
        f"  Observed avg: [green]{result['chars_per_token']}[/green] "
        f"(from {result['chars_per_token_samples']} samples)"
    )
    console.print(
        "  Current default: 4.0 (for plain text), 3.5 (for code) — "
        f"{'higher' if result['chars_per_token'] > 4.0 else 'lower'} than observed"
    )
    console.print()

    # CLI heuristic bias
    if result.get("cli_bias_samples", 0) > 0:
        console.print("[bold]CLI Heuristic Accuracy[/bold]")
        bias = result["cli_heuristic_bias"]
        color = "green" if 0.8 <= bias <= 1.25 else "yellow"
        console.print(f"  Bias factor: [{color}]{bias}[/{color}]")
        console.print(f"  Interpretation: {result['cli_bias_interpretation']}")
        console.print()

    # Per-model accuracy
    model_stats = result.get("per_model_accuracy", {})
    if model_stats:
        console.print("[bold]Per-Model Cost Accuracy[/bold]")
        table = Table(title="ModelWeight vs Actual Cost Ratio")
        table.add_column("Model", style="cyan")
        table.add_column("Samples", justify="right")
        table.add_column("Avg Ratio", justify="right")
        table.add_column("Range", justify="right")

        for name, stats in sorted(model_stats.items()):
            ratio = stats["avg_ratio"]
            color = "green" if 0.7 <= ratio <= 1.3 else "yellow"
            table.add_row(
                name,
                str(stats["samples"]),
                f"[{color}]{ratio}[/{color}]",
                f"{stats['range'][0]}–{stats['range'][1]}",
            )

        console.print(table)

    console.print()
    console.print("[dim]Tip: Run more fusion-demo calls to improve calibration accuracy.[/dim]")


if __name__ == "__main__":
    main()
