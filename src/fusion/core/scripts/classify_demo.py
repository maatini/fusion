"""Slice 2 vertical demo: classify any prompt.

Usage:
    devbox run classify-demo "Explain how fusion engines work in LLMs"
    uv run python -m fusion.core.scripts.classify_demo "your prompt here"
"""

import asyncio
import sys

from rich import print as rprint
from rich.json import JSON

from fusion.core.classifier import classify_with_prefilter
from fusion.core.config import get_routing
from fusion.core.utils import configure_logging


async def main(prompt: str) -> None:
    configure_logging()
    rprint("[bold]Classifying prompt...[/bold]")
    classification = await classify_with_prefilter(prompt)
    rprint(JSON.from_data(classification.to_dict()))

    decision = get_routing(classification.complexity, classification.task_type, prompt=prompt)
    rprint("\n[bold]Routing decision:[/bold]")
    rprint(
        JSON.from_data(
            {
                "use_ensemble": decision.use_ensemble,
                "primary_model": decision.primary_model,
                "panel": decision.panel,
                "judge_model": decision.judge_model,
                "rule_based": decision.rule_based,
            }
        )
    )


if __name__ == "__main__":
    prompt = " ".join(sys.argv[1:]) or "Write a hello world in Python"
    asyncio.run(main(prompt))
