"""Slice 9: compare Fusion routing against single-model baselines.

Usage inside devbox:
    devbox run eval-compare --limit 15 --modes fusion,single_oracle
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import typer
from rich import print as rprint

from fusion.core.classifier import classify_with_prefilter
from fusion.core.config import canonical_model, get_routing, settings
from fusion.core.eval_rubric import compute_ensemble_roi, score_rubric, summarize_roi
from fusion.core.fusion_engine import run_fusion
from fusion.core.llm import call_model
from fusion.core.scripts.eval import GOLDEN_PATH, EvalCase, load_golden
from fusion.core.utils import configure_logging
from fusion.core.utils.async_helpers import gather_bounded

app = typer.Typer(help="Fusion A/B comparison (Fusion vs single baselines)")

DEFAULT_OUTPUT = Path("eval/compare_report.md")
DEFAULT_JSON = Path("eval/compare_report.json")
DEFAULT_LIMIT = 15
DEFAULT_MODES = ("fusion", "single_oracle")
VALID_MODES = frozenset({"fusion", "single_cheap", "single_strong", "single_oracle"})


@dataclass
class ModeRun:
    mode: str
    final_answer: str
    total_cost_usd: float
    rubric_score: float
    complexity: str
    model: str
    latency_s: float
    call_count: int = 1


@dataclass
class CompareRow:
    case: EvalCase
    modes: dict[str, ModeRun] = field(default_factory=dict)


async def _run_single_model(prompt: str, model: str, mode: str = "single") -> ModeRun:
    model = canonical_model(model)
    result = await call_model(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    answer = result.get("content", "") or ""
    return ModeRun(
        mode=mode,
        final_answer=answer,
        total_cost_usd=float(result.get("cost_usd", 0.0)),
        rubric_score=0.0,
        complexity="",
        model=model,
        latency_s=float(result.get("latency_s", 0.0)),
        call_count=1,
    )


async def _run_single_oracle(prompt: str) -> ModeRun:
    classification = await classify_with_prefilter(prompt)
    decision = get_routing(
        classification.complexity,
        classification.task_type,
        prompt=prompt,
        risk_level=classification.risk_level,
        confidence=classification.confidence,
        cost_budget=classification.cost_budget,
    )
    primary = canonical_model(decision.primary_model)
    run = await _run_single_model(prompt, primary, mode="single_oracle")
    run.complexity = decision.complexity
    return run


async def _run_fusion_mode(prompt: str) -> ModeRun:
    result = await run_fusion(prompt)
    classification = result.get("classification", {})
    routing = result.get("routing", {})
    answer = result.get("final_answer", "") or ""
    answers = result.get("answers", [])
    latency = sum(float(a.get("latency_s", 0.0) or 0.0) for a in answers)
    judge = result.get("judge") or {}
    latency += float(judge.get("judge_latency_s", 0.0) or 0.0)
    call_count = len(answers) + (1 if judge.get("judge_model") or routing.get("judge_model") else 0)
    if routing.get("use_self_critique") and result.get("critique"):
        call_count = max(call_count, 2)

    return ModeRun(
        mode="fusion",
        final_answer=answer,
        total_cost_usd=float(result.get("total_cost_usd", 0.0)),
        rubric_score=0.0,
        complexity=classification.get("complexity", ""),
        model=routing.get("primary_model", ""),
        latency_s=latency,
        call_count=call_count,
    )


async def run_eval_mode(prompt: str, mode: str) -> ModeRun:
    """Dispatch one comparison mode for a prompt."""
    if mode == "fusion":
        run = await _run_fusion_mode(prompt)
    elif mode == "single_cheap":
        run = await _run_single_model(prompt, canonical_model(settings.default_cheap_model))
        run.mode = "single_cheap"
    elif mode == "single_strong":
        run = await _run_single_model(prompt, canonical_model(settings.default_strong_model))
        run.mode = "single_strong"
    elif mode == "single_oracle":
        run = await _run_single_oracle(prompt)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return run


async def _compare_one(case: EvalCase, modes: tuple[str, ...]) -> CompareRow:
    row = CompareRow(case=case)
    for mode in modes:
        run = await run_eval_mode(case.prompt, mode)
        run.rubric_score = score_rubric(run.final_answer, case.quality_rubric)
        row.modes[mode] = run
    return row


async def _compare_all(
    cases: list[EvalCase],
    modes: tuple[str, ...],
    max_concurrency: int,
) -> list[CompareRow]:
    async def _compare(case: EvalCase) -> CompareRow:
        return await _compare_one(case, modes)

    return await gather_bounded(_compare, cases, max_concurrency)


def _row_to_dict(row: CompareRow) -> dict[str, Any]:
    return {
        "description": row.case.description,
        "expected_complexity": row.case.expected_complexity,
        "expected_category": row.case.expected_category,
        "quality_rubric": row.case.quality_rubric,
        "modes": {
            name: {
                "cost_usd": run.total_cost_usd,
                "rubric_score": run.rubric_score,
                "answer_len": len(run.final_answer),
                "complexity": run.complexity,
                "model": run.model,
                "latency_s": run.latency_s,
                "call_count": run.call_count,
            }
            for name, run in row.modes.items()
        },
    }


def _render_markdown(
    rows: list[CompareRow],
    modes: tuple[str, ...],
    baseline_mode: str,
) -> str:
    dict_rows = [_row_to_dict(r) for r in rows]
    summary = summarize_roi(dict_rows, baseline_mode=baseline_mode)

    lines = [
        "# Fusion A/B Comparison Report",
        "",
        f"- **Modes:** `{', '.join(modes)}`",
        f"- **Baseline for ROI:** `{baseline_mode}`",
        f"- **Prompts:** {len(rows)}",
        "",
        "## Summary",
        "",
        f"- **{summary['recommendation']}**",
        f"- Komplex prompts with rubric: {summary['eligible_count']}",
        f"- Worth-it rate (ROI > 0.5): {summary.get('worth_it_rate', 0):.1%}",
        f"- Average ROI: {summary.get('avg_roi', 0):.3f}",
    ]
    if summary.get("skipped_broken_baselines"):
        lines.append(
            f"- Skipped broken baselines (0-cost / errors): {summary['skipped_broken_baselines']}"
        )
    lines += [
        "",
        "## Per-prompt comparison",
        "",
    ]

    if "fusion" in modes and baseline_mode in modes:
        lines.append(
            "| # | Description | Fusion $ | "
            f"{baseline_mode} $ | Δ Cost | Fusion score | "
            f"{baseline_mode} score | ROI |"
        )
        lines.append(
            "|---|-------------|----------|----------|--------|--------------|---------------|-----|"
        )
        for idx, row in enumerate(rows, 1):
            fusion = row.modes.get("fusion")
            base = row.modes.get(baseline_mode)
            if not fusion or not base:
                continue
            # Skip rows with clearly broken baseline in the table (summary already counts them)
            b_cost = float(base.total_cost_usd or 0)
            b_ans = len(base.final_answer or "")
            if b_cost < 0.00001 and b_ans < 300:
                continue
            delta_cost = fusion.total_cost_usd - base.total_cost_usd
            roi = compute_ensemble_roi(
                fusion.rubric_score,
                base.rubric_score,
                fusion.total_cost_usd,
                base.total_cost_usd,
            )
            lines.append(
                f"| {idx} | {row.case.description} | "
                f"${fusion.total_cost_usd:.6f} | ${base.total_cost_usd:.6f} | "
                f"${delta_cost:+.6f} | {fusion.rubric_score:.2f} | "
                f"{base.rubric_score:.2f} | {roi:.2f} |"
            )
    else:
        header = "| # | Description | " + " | ".join(f"{m} $" for m in modes) + " |"
        lines.append(header)
        lines.append("|---|-------------|" + "|".join(["---"] * len(modes)) + "|")
        for idx, row in enumerate(rows, 1):
            costs = " | ".join(
                f"${row.modes[m].total_cost_usd:.6f}" for m in modes if m in row.modes
            )
            lines.append(f"| {idx} | {row.case.description} | {costs} |")

    lines.append("")
    return "\n".join(lines)


def _parse_modes(modes_str: str) -> tuple[str, ...]:
    modes = tuple(m.strip() for m in modes_str.split(",") if m.strip())
    unknown = [m for m in modes if m not in VALID_MODES]
    if unknown:
        raise typer.BadParameter(f"Unknown modes: {unknown}. Valid: {sorted(VALID_MODES)}")
    if not modes:
        raise typer.BadParameter("At least one mode required")
    return modes


@app.command()
def run(
    limit: Annotated[int, typer.Option("--limit", help="Max prompts to compare")] = DEFAULT_LIMIT,
    modes: Annotated[
        str,
        typer.Option("--modes", help="Comma-separated modes"),
    ] = ",".join(DEFAULT_MODES),
    baseline: Annotated[
        str,
        typer.Option("--baseline", help="Baseline mode for ROI summary"),
    ] = "single_oracle",
    output: Annotated[Path, typer.Option("--output")] = DEFAULT_OUTPUT,
    json_report: Annotated[
        Path | None,
        typer.Option("--json-report"),
    ] = DEFAULT_JSON,
    max_concurrency: Annotated[int, typer.Option("--max-concurrency")] = 2,
    rubric_only: Annotated[
        bool,
        typer.Option("--rubric-only", help="Only prompts with quality_rubric"),
    ] = False,
) -> None:
    """Compare Fusion against single-model baselines on golden prompts."""
    if not GOLDEN_PATH.exists():
        rprint(f"[red]Golden file not found: {GOLDEN_PATH}[/red]")
        raise typer.Exit(1)

    mode_tuple = _parse_modes(modes)
    if baseline not in mode_tuple:
        rprint(
            f"[yellow]Baseline '{baseline}' not in modes — ROI uses available modes only[/yellow]"
        )

    cases = load_golden(GOLDEN_PATH)
    if rubric_only:
        cases = [c for c in cases if c.quality_rubric]
    cases = cases[:limit]

    rprint(f"[bold]Comparing {len(cases)} prompts: {mode_tuple}[/bold]")
    rows = asyncio.run(_compare_all(cases, mode_tuple, max_concurrency))

    markdown = _render_markdown(rows, mode_tuple, baseline)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown, encoding="utf-8")
    rprint(f"[green]Report written to {output}[/green]")

    if json_report:
        payload = {
            "modes": list(mode_tuple),
            "baseline": baseline,
            "total": len(rows),
            "summary": summarize_roi([_row_to_dict(r) for r in rows], baseline_mode=baseline),
            "rows": [_row_to_dict(r) for r in rows],
        }
        json_report.parent.mkdir(parents=True, exist_ok=True)
        json_report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        rprint(f"[green]JSON written to {json_report}[/green]")


def main() -> None:
    configure_logging()
    app()


if __name__ == "__main__":
    main()
