"""Thin, resilient LiteLLM wrapper with cost tracking and logging.

All LLM calls in the project should go through here (or the future proxy).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import litellm
import structlog
from litellm import acompletion

from fusion.core.config import (
    COMMANDCODE_PROVIDER_API_BASE,
    normalize_commandcode_api_base,
    settings,
)
from fusion.core.utils.cost_tracker import _estimate_cost_for_usage

DEFAULT_TIMEOUT = 120
DEFAULT_MAX_RETRIES = 2

logger = structlog.get_logger(__name__)


def _is_cli_recoverable(error_message: str) -> bool:
    """True when CLI failed but REST API (COMMANDCODE_API_KEY) may work."""
    err = error_message.lower()
    markers = (
        "authentication",
        "auth",
        "cmd login",
        "command not found",
        "no such file",
        "no such binary",
    )
    return any(marker in err for marker in markers)


def _commandcode_litellm_model(sub_model: str) -> str:
    """Map logical commandcode/ IDs to the OpenAI-compatible provider route."""
    return f"openai/{sub_model}"


def _estimate_tokens_improved(text: str) -> int:
    """Improved token estimate using weighted character-count heuristic.

    Uses slightly different ratios for code-like vs natural-language text.
    Falls back to chars/4 for backward compatibility.
    """
    if not text:
        return 0
    # Code indicators: braces, indentation, def/class keywords
    code_indicators = ("def ", "class ", "    ", "```", "import ", "return ", "{", "}")
    is_code = any(ind in text for ind in code_indicators)
    ratio = 3.5 if is_code else 4.0
    return max(1, int(len(text) / ratio))


async def _call_commandcode_cli(sub_model: str, query: str) -> dict[str, Any]:
    """Use the locally installed commandcode CLI as backend for commandcode/ models.

    This makes "commandcode.ai as Primary Provider" work using the actual tool
    the user has configured (with taste, available models from `commandcode --list-models`, etc.).
    """
    cmd = ["commandcode", "--print", query, "-m", sub_model]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=180)
        if proc.returncode != 0:
            err = (stderr.decode(errors="ignore") or stdout.decode(errors="ignore")).strip()
            raise RuntimeError(f"commandcode exited {proc.returncode}: {err[:400]}")

        content = stdout.decode(errors="ignore").strip()
        # Improved token estimation: separate input/output with code-aware ratios
        prompt_tokens = _estimate_tokens_improved(query)
        completion_tokens = _estimate_tokens_improved(content)
        estimated_cost = _estimate_cost_for_usage(
            f"commandcode/{sub_model}",
            {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        )
        return {
            "content": content,
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
            "cost_usd": estimated_cost,
            "model": f"commandcode/{sub_model}",
            "latency_s": 0.0,  # filled by caller
            "error": False,
            "via": "commandcode-cli",
            "estimation_method": "cli_heuristic",
        }
    except Exception as exc:
        return {
            "content": f"[ERROR via commandcode CLI for {sub_model}: {exc}]",
            "usage": {},
            "cost_usd": 0.0,
            "model": f"commandcode/{sub_model}",
            "latency_s": 0.0,
            "error": True,
            "error_message": str(exc),
            "via": "commandcode-cli",
        }


async def _complete_via_litellm(
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int | None,
    start: float,
    *,
    via: str | None = None,
    log_model: str | None = None,
    **kwargs: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Shared LiteLLM completion path."""
    effective_model = model
    effective_api_base = kwargs.pop("api_base", None)
    effective_api_key = kwargs.pop("api_key", None)

    resp = await acompletion(
        model=effective_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=kwargs.pop("timeout", DEFAULT_TIMEOUT),
        max_retries=kwargs.pop("max_retries", DEFAULT_MAX_RETRIES),
        api_base=effective_api_base,
        api_key=effective_api_key,
        **kwargs,
    )

    content = resp.choices[0].message.content if resp.choices else ""
    usage = resp.usage.model_dump() if hasattr(resp, "usage") and resp.usage else {}

    cost = 0.0
    try:
        cost = litellm.completion_cost(completion_response=resp)
    except Exception:
        cost = _estimate_cost_for_usage(log_model or model, usage)

    latency = time.perf_counter() - start
    result: dict[str, Any] = {
        "content": content,
        "usage": usage,
        "cost_usd": round(cost, 6),
        "model": log_model or model,
        "latency_s": round(latency, 3),
        "error": False,
        "estimation_method": "api_usage" if usage else "model_weight",
    }
    if via:
        result["via"] = via

    logger.info(
        "llm.call.success",
        model=log_model or model,
        cost=result["cost_usd"],
        latency=result["latency_s"],
        tokens=usage.get("total_tokens"),
        via=via,
    )
    return result


async def _call_commandcode_api(
    model: str,
    sub_model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int | None,
    start: float,
    **kwargs: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Call commandcode.ai via OpenAI-compatible REST API (COMMANDCODE_API_KEY)."""
    api_key = settings.commandcode_api_key
    if not api_key:
        latency = time.perf_counter() - start
        msg = (
            "COMMANDCODE_API_KEY not set. Export it in your shell profile "
            "(~/.zshrc) or run `cmd login` for CLI access."
        )
        return {
            "content": f"[ERROR via commandcode API for {sub_model}: {msg}]",
            "usage": {},
            "cost_usd": 0.0,
            "model": model,
            "latency_s": round(latency, 3),
            "error": True,
            "error_message": msg,
            "via": "commandcode-api",
        }

    api_base = normalize_commandcode_api_base(settings.commandcode_api_base)
    litellm_model = _commandcode_litellm_model(sub_model)

    try:
        return await _complete_via_litellm(
            litellm_model,
            messages,
            temperature,
            max_tokens,
            start,
            via="commandcode-api",
            log_model=model,
            api_base=api_base,
            api_key=api_key,
            **kwargs,
        )
    except Exception as exc:
        latency = time.perf_counter() - start
        err = str(exc)
        if "404" in err and "available routes" in err.lower():
            err += (
                f" Use COMMANDCODE_API_BASE={COMMANDCODE_PROVIDER_API_BASE} "
                "(legacy https://api.commandcode.ai/v1 is not a valid route)."
            )
        logger.error(
            "llm.call.error",
            model=model,
            error=err,
            latency=round(latency, 3),
            via="commandcode-api",
            api_base=api_base,
        )
        return {
            "content": f"[ERROR via commandcode API for {sub_model}: {err}]",
            "usage": {},
            "cost_usd": 0.0,
            "model": model,
            "latency_s": round(latency, 3),
            "error": True,
            "error_message": err,
            "via": "commandcode-api",
        }


# Sensible defaults for resilience (can be tuned per call site)
DEFAULT_TIMEOUT = 120
DEFAULT_MAX_RETRIES = 2


async def call_model(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int | None = None,
    **kwargs: Any,  # noqa: ANN401  # dynamic passthrough to litellm
) -> dict[str, Any]:
    """Core call. Returns dict with content, usage, cost (if available), model, latency."""
    start = time.perf_counter()
    try:
        if model.startswith("commandcode/"):
            sub_model = model[len("commandcode/") :]

            # Prefer REST API when COMMANDCODE_API_KEY is available (devbox / shell profile workflow).
            if settings.commandcode_api_key:
                return await _call_commandcode_api(
                    model,
                    sub_model,
                    messages,
                    temperature,
                    max_tokens,
                    start,
                    **kwargs,
                )

            # No API key: fall back to locally installed commandcode CLI (`cmd login` required).
            last_user = ""
            for m in reversed(messages or []):
                if m.get("role") == "user":
                    last_user = m.get("content", "")
                    break
            query = last_user or "\n".join(str(m) for m in (messages or []))

            cli_result = await _call_commandcode_cli(sub_model, query)
            latency = time.perf_counter() - start
            cli_result["latency_s"] = round(latency, 3)

            if not cli_result.get("error"):
                logger.info(
                    "llm.call.success",
                    model=model,
                    cost=cli_result["cost_usd"],
                    latency=cli_result["latency_s"],
                    via="commandcode-cli",
                )
            else:
                err = cli_result.get("error_message", "")
                if _is_cli_recoverable(err):
                    hint = (
                        " Set COMMANDCODE_API_KEY in your shell profile (~/.zshrc) "
                        "for REST API access, or run `cmd login` for CLI."
                    )
                    cli_result["error_message"] = err + hint
                    cli_result["content"] = (
                        f"[ERROR via commandcode CLI for {sub_model}: {err}{hint}]"
                    )
                logger.error(
                    "llm.call.error",
                    model=model,
                    error=cli_result.get("error_message"),
                    latency=cli_result["latency_s"],
                    via="commandcode-cli",
                )
            return cli_result

        return await _complete_via_litellm(
            model,
            messages,
            temperature,
            max_tokens,
            start,
            **kwargs,
        )

    except Exception as exc:
        latency = time.perf_counter() - start
        logger.error("llm.call.error", model=model, error=str(exc), latency=round(latency, 3))
        return {
            "content": f"[ERROR from {model}: {exc}]",
            "usage": {},
            "cost_usd": 0.0,
            "model": model,
            "latency_s": round(latency, 3),
            "error": True,
            "error_message": str(exc),
        }


async def call_many(
    calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run multiple model calls concurrently. Each item: {"model": , "messages": , ...}"""
    tasks = [call_model(**c) for c in calls]
    return await asyncio.gather(*tasks)
