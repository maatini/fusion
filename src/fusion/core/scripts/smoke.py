"""Slice 1 vertical smoke test.

Usage (inside devbox):
    devbox run smoke
    # or
    uv run python -m fusion.core.scripts.smoke
"""

import asyncio
import sys

from rich import print as rprint

from fusion.core.config import settings
from fusion.core.llm import call_model
from fusion.core.utils import configure_logging


async def main() -> int:
    configure_logging()
    rprint("[bold cyan]Fusion Smoke Test[/bold cyan]")
    rprint(f"Default cheap model: {settings.default_cheap_model}")
    rprint(f"Commandcode base: {settings.commandcode_api_base}")

    # A very cheap test prompt
    messages = [{"role": "user", "content": "Reply with the single word: PONG"}]

    result = await call_model(
        model=settings.default_cheap_model,
        messages=messages,
        temperature=0.0,
        max_tokens=10,
    )

    rprint("Result:", result)

    if result.get("error"):
        err = result.get("error_message", "")
        if "Provider NOT provided" in err or (
            "commandcode" in err.lower() and "not" in err.lower()
        ):
            rprint(
                "[yellow]SLICE 1 DIAGNOSIS[/yellow]: LiteLLM reached but does not "
                "know how to route "
                f"'{settings.default_cheap_model}'.\n"
                "Update your model names in config or .env."
            )
        elif (
            "auth" in err.lower()
            or "key" in err.lower()
            or "401" in err
            or "403" in err
            or "authentication" in err.lower()
        ):
            rprint(
                "[yellow]SLICE 1 PROGRESS[/yellow]: Provider routing for commandcode/ works!\n"
                "We reached the commandcode.ai endpoint. Set a valid COMMANDCODE_API_KEY in "
                "your shell profile (~/.zshrc) or run `cmd login` for CLI-only access.\n"
                "This completes the core of Slice 1 connectivity."
            )
        elif "404" in err or "Not found" in err or "routes" in err.lower():
            rprint(
                "[yellow]SLICE 1 DIAGNOSIS[/yellow]: Routing + normalization for "
                "'commandcode/...' aliases works (effective openai/ call was sent).\n"
                f"The configured base ({settings.commandcode_api_base}) returned 404 "
                "on chat routes.\n"
                "commandcode is primarily a CLI coding agent (see `commandcode --list-models` "
                "inside devbox).\n"
                "For LiteLLM use you likely need either (a) the correct hosted REST "
                "base for your commandcode account, or (b) map logical 'commandcode/xxx' "
                "names to direct provider keys (deepseek etc.) you have.\n"
                "Update COMMANDCODE_API_BASE in your shell profile and re-run. "
                "This validates the dispatch part of Slice 1."
            )
        else:
            rprint(
                "[red]SMOKE FAILED[/red] — check shell API keys "
                "and commandcode connectivity. Error:",
                err[:200],
            )
        return 1

    content = (result.get("content") or "").strip().upper()
    if "PONG" in content:
        rprint("[green]SMOKE SUCCESS[/green] — LiteLLM + primary provider works.")
        rprint(f"Cost: ${result['cost_usd']} | Latency: {result['latency_s']}s")
        return 0

    rprint("[yellow]SMOKE PARTIAL[/yellow] — model answered but not the expected PONG.")
    return 2


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
