"""End-to-end fusion demo (grows with each slice).

Usage inside devbox:
    devbox run fusion-demo "your prompt"
"""

import asyncio
import sys

from rich import print as rprint
from rich.json import JSON
from rich.table import Table

from fusion.core.fusion_engine import run_fusion
from fusion.core.utils import configure_logging


async def main(prompt: str) -> None:
    configure_logging()
    rprint("[bold cyan]Running Fusion Workflow[/bold cyan]")
    result = await run_fusion(prompt)

    routing = result.get("routing", {})

    # Cost estimate table
    if routing.get("use_ensemble"):
        cost_table = Table(title="Kostenschätzung (Pre-Execution)", show_header=True)
        cost_table.add_column("Komponente", style="dim")
        cost_table.add_column("Geschätzte Kosten", justify="right", style="yellow")
        cost_table.add_row(
            "Panel",
            f"${routing.get('panel_estimated_cost', 0):.6f}",
        )
        cost_table.add_row(
            "Judge",
            f"${routing.get('judge_estimated_cost', 0):.6f}",
        )
        cost_table.add_row(
            "Geschätzt Total",
            f"${routing.get('panel_estimated_cost', 0) + routing.get('judge_estimated_cost', 0):.6f}",
        )
        cost_table.add_row("Tatsächlich Total", f"${result.get('total_cost_usd', 0):.6f}")
        opt = routing.get("cost_optimization", "")
        if opt:
            cost_table.add_row("Optimierung", f"[bold green]{opt}[/bold green]")
        rprint(cost_table)

    rprint(JSON.from_data(result))


if __name__ == "__main__":
    prompt = " ".join(sys.argv[1:]) or "What is 2+2? Explain briefly."
    asyncio.run(main(prompt))
