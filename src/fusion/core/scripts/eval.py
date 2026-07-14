"""Slice 7+ evaluation harness: run golden prompts and measure accuracy/cost.

Slice 18 additions: eval-regression command, score distribution, weak category analysis.

Usage inside devbox:
    devbox run eval
    devbox run eval-baseline
    devbox run eval-regression
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import typer
from rich import print as rprint
from rich.table import Table

from fusion.core.config import resolve_category
from fusion.core.eval_metrics import build_extended_metrics, report_to_json_dict
from fusion.core.eval_rubric import score_rubric
from fusion.core.fusion_engine import run_fusion
from fusion.core.utils import configure_logging
from fusion.core.utils.async_helpers import gather_bounded
from fusion.core.utils.cost_tracker import compute_stats, make_run_record

app = typer.Typer(help="Fusion evaluation harness")

GOLDEN_PATH = Path("eval/golden.jsonl")
DEFAULT_REPORT = Path("eval/report.md")
DEFAULT_BASELINE_JSON = Path("eval/baseline.json")
DEFAULT_REGRESSION_JSON = Path("eval/regression_report.json")
DEFAULT_LIMIT = 10
BASELINE_LIMIT = 9999  # Full golden set (was 50)


@dataclass
class EvalCase:
    prompt: str
    expected_complexity: str
    expected_category: str
    description: str
    quality_rubric: str = ""


@dataclass
class EvalResult:
    case: EvalCase
    fusion_result: dict[str, Any]
    complexity_match: bool
    category_match: bool


@dataclass
class EvalReport:
    mode: str
    total: int
    complexity_accuracy: float
    category_accuracy: float
    rule_based_rate: float
    ensemble_rate: float
    avg_cost: float
    avg_latency: float
    total_cost: float
    prefilter_hit_rate: float = 0.0
    path_distribution: dict[str, float] = field(default_factory=dict)
    avg_cost_by_path: dict[str, float] = field(default_factory=dict)
    judge_optimization_rate: float = 0.0
    self_critique_rate: float = 0.0
    by_complexity: dict[str, Any] = field(default_factory=dict)
    by_category: dict[str, Any] = field(default_factory=dict)
    results: list[EvalResult] = field(default_factory=list)
    # Slice 18: score distribution and weak categories
    avg_rubric_score: float = 0.0
    score_distribution: dict[str, float] = field(default_factory=dict)
    weak_categories: list[dict[str, Any]] = field(default_factory=list)
    complexity_mismatches: list[dict[str, str]] = field(default_factory=list)


@dataclass
class RegressionResult:
    """Result of comparing current eval against a baseline."""

    passed: bool
    baseline_total: int
    current_total: int
    threshold: float
    metrics: dict[str, Any]
    regressions: list[dict[str, Any]]
    improvements: list[dict[str, Any]]
    recommendation: str


def load_golden(path: Path = GOLDEN_PATH) -> list[EvalCase]:
    cases: list[EvalCase] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            cases.append(
                EvalCase(
                    prompt=data["prompt"],
                    expected_complexity=data.get("expected_complexity", "mittel"),
                    expected_category=data.get("expected_category", "other"),
                    description=data.get("description", ""),
                    quality_rubric=data.get("quality_rubric", ""),
                )
            )
    return cases


async def _run_one(case: EvalCase, mode: str) -> EvalResult:
    force_complexity = "komplex" if mode == "always_ensemble" else None
    result = await run_fusion(case.prompt, force_complexity=force_complexity)
    classification = result.get("classification", {})
    routing = result.get("routing", {})
    complexity_match = classification.get("complexity", "") == case.expected_complexity
    category_match = resolve_category(routing.get("category", "")) == resolve_category(
        case.expected_category
    )
    return EvalResult(
        case=case,
        fusion_result=result,
        complexity_match=complexity_match,
        category_match=category_match,
    )


async def _run_all(cases: list[EvalCase], mode: str, max_concurrency: int = 3) -> list[EvalResult]:
    async def _run(case: EvalCase) -> EvalResult:
        return await _run_one(case, mode)

    return await gather_bounded(_run, cases, max_concurrency)


def _build_report(results: list[EvalResult], mode: str) -> EvalReport:
    if not results:
        return EvalReport(
            mode=mode,
            total=0,
            complexity_accuracy=0.0,
            category_accuracy=0.0,
            rule_based_rate=0.0,
            ensemble_rate=0.0,
            avg_cost=0.0,
            avg_latency=0.0,
            total_cost=0.0,
        )

    records = [make_run_record(r.fusion_result) for r in results]
    stats = compute_stats(records)
    extended = build_extended_metrics([r.fusion_result for r in results])

    total = len(results)
    complexity_accuracy = sum(1 for r in results if r.complexity_match) / total
    category_accuracy = sum(1 for r in results if r.category_match) / total

    # Slice 18: rubric scores and weak categories
    rubric_scores: list[float] = []
    score_dist: dict[str, float] = {}
    weak_cats: list[dict[str, Any]] = []
    cat_scores: dict[str, list[float]] = {}

    for r in results:
        if r.case.quality_rubric:
            answer = r.fusion_result.get("final_answer", "") or ""
            score = score_rubric(answer, r.case.quality_rubric)
            rubric_scores.append(score)

            cat = resolve_category(r.case.expected_category)
            cat_scores.setdefault(cat, []).append(score)

    if rubric_scores:
        avg_score = sum(rubric_scores) / len(rubric_scores)
        for s in rubric_scores:
            bucket = f"{int(s * 10) / 10:.1f}"
            score_dist[bucket] = score_dist.get(bucket, 0.0) + 1.0 / len(rubric_scores)

        # Identify weak categories (avg score < 0.5)
        for cat, scores in sorted(cat_scores.items()):
            cat_avg = sum(scores) / len(scores)
            if cat_avg < 0.6:
                weak_cats.append(
                    {
                        "category": cat,
                        "avg_score": round(cat_avg, 3),
                        "count": len(scores),
                        "severity": "high" if cat_avg < 0.4 else "medium",
                    }
                )
    else:
        avg_score = 0.0

    # Complexity mismatches for analysis
    mismatches: list[dict[str, str]] = []
    for r in results:
        if not r.complexity_match:
            classification = r.fusion_result.get("classification", {})
            mismatches.append(
                {
                    "description": r.case.description,
                    "expected": r.case.expected_complexity,
                    "actual": classification.get("complexity", ""),
                    "prompt": r.case.prompt[:100],
                }
            )

    return EvalReport(
        mode=mode,
        total=total,
        complexity_accuracy=complexity_accuracy,
        category_accuracy=category_accuracy,
        rule_based_rate=stats.get("rule_based_rate", 0.0),
        ensemble_rate=stats.get("ensemble_rate", 0.0),
        avg_cost=stats.get("avg_cost_usd", 0.0),
        avg_latency=stats.get("avg_latency_s", 0.0),
        total_cost=stats.get("total_cost_usd", 0.0),
        prefilter_hit_rate=extended["prefilter_hit_rate"],
        path_distribution=extended["path_distribution"],
        avg_cost_by_path=extended["avg_cost_by_path"],
        judge_optimization_rate=extended["judge_optimization_rate"],
        self_critique_rate=extended["self_critique_rate"],
        by_complexity=extended["by_complexity"],
        by_category=extended["by_category"],
        results=results,
        avg_rubric_score=round(avg_score, 3),
        score_distribution=score_dist,
        weak_categories=weak_cats,
        complexity_mismatches=mismatches,
    )


def _render_markdown(report: EvalReport) -> str:
    lines: list[str] = [
        "# Fusion Evaluation Report",
        "",
        f"- **Mode:** `{report.mode}`",
        f"- **Total prompts:** {report.total}",
        f"- **Complexity accuracy:** {report.complexity_accuracy:.1%}",
        f"- **Category accuracy:** {report.category_accuracy:.1%}",
        f"- **Pre-filter hit rate:** {report.prefilter_hit_rate:.1%}",
        f"- **Rule-based routing rate:** {report.rule_based_rate:.1%}",
        f"- **Ensemble rate:** {report.ensemble_rate:.1%}",
        f"- **Self-critique rate:** {report.self_critique_rate:.1%}",
        f"- **Judge optimization rate:** {report.judge_optimization_rate:.1%}",
        f"- **Average cost:** ${report.avg_cost:.6f}",
        f"- **Average latency:** {report.avg_latency:.3f}s",
        f"- **Total cost:** ${report.total_cost:.6f}",
    ]

    # Slice 18: rubric score
    if report.avg_rubric_score > 0:
        lines.append(f"- **Avg rubric score:** {report.avg_rubric_score:.2f}")

    lines.extend(
        [
            "",
            "## Path distribution",
            "",
            "| Path | Share | Avg cost |",
            "|------|-------|----------|",
        ]
    )
    for path in ("einfach", "mittel", "komplex"):
        share = report.path_distribution.get(path, 0.0)
        avg = report.avg_cost_by_path.get(path, 0.0)
        lines.append(f"| `{path}` | {share:.1%} | ${avg:.6f} |")

    # Slice 18: score distribution
    if report.score_distribution:
        lines.extend(
            [
                "",
                "## Rubric Score Distribution",
                "",
                "| Score Range | Share |",
                "|-------------|-------|",
            ]
        )
        for bucket in sorted(report.score_distribution, reverse=True):
            lines.append(f"| {bucket} | {report.score_distribution[bucket]:.1%} |")

    # Slice 18: weak categories
    if report.weak_categories:
        lines.extend(
            [
                "",
                "## Weak Categories (avg rubric score < 0.6)",
                "",
                "| Category | Avg Score | Count | Severity |",
                "|----------|-----------|-------|----------|",
            ]
        )
        for wc in report.weak_categories:
            lines.append(
                f"| {wc['category']} | {wc['avg_score']:.2f} | {wc['count']} | {wc['severity']} |"
            )

    # Slice 18: complexity mismatches
    if report.complexity_mismatches:
        lines.extend(
            [
                "",
                "## Complexity Mismatches",
                "",
                "| # | Description | Expected | Actual |",
                "|---|-------------|----------|--------|",
            ]
        )
        for idx, mm in enumerate(report.complexity_mismatches[:15], 1):
            lines.append(f"| {idx} | {mm['description']} | {mm['expected']} | {mm['actual']} |")
        if len(report.complexity_mismatches) > 15:
            lines.append(f"| ... | ({len(report.complexity_mismatches) - 15} more) | | |")

    has_rubric = any(r.case.quality_rubric for r in report.results)
    lines.extend(
        [
            "",
            "## Per-prompt results",
            "",
        ]
    )
    if has_rubric:
        lines.append(
            "| # | Description | Expected | Actual | Complexity | Category | Cost | Rubric |"
        )
        lines.append(
            "|---|-------------|----------|--------|------------|----------|------|--------|"
        )
    else:
        lines.append(
            "| # | Description | Expected | Actual | Complexity Match | Category Match | Cost |"
        )
        lines.append(
            "|---|-------------|----------|--------|------------------|----------------|------|"
        )

    for idx, r in enumerate(report.results, 1):
        classification = r.fusion_result.get("classification", {})
        routing = r.fusion_result.get("routing", {})
        actual_complexity = classification.get("complexity", "")
        actual_category = routing.get("category", "")
        expected = f"{r.case.expected_complexity}/{r.case.expected_category}"
        actual = f"{actual_complexity}/{actual_category}"
        cost = r.fusion_result.get("total_cost_usd", 0.0)
        if has_rubric:
            rubric = "yes" if r.case.quality_rubric else "—"
            lines.append(
                f"| {idx} | {r.case.description} | {expected} | {actual} | "
                f"{'✅' if r.complexity_match else '❌'} | "
                f"{'✅' if r.category_match else '❌'} | ${cost:.6f} | {rubric} |"
            )
        else:
            lines.append(
                f"| {idx} | {r.case.description} | {expected} | {actual} | "
                f"{'✅' if r.complexity_match else '❌'} | "
                f"{'✅' if r.category_match else '❌'} | ${cost:.6f} |"
            )
    lines.append("")
    return "\n".join(lines)


def _execute_eval(
    limit: int,
    mode: str,
    output: Path,
    max_concurrency: int,
    json_report: Path | None,
) -> EvalReport:
    if not GOLDEN_PATH.exists():
        rprint(f"[red]Golden file not found: {GOLDEN_PATH}[/red]")
        raise typer.Exit(1)

    cases = load_golden(GOLDEN_PATH)[:limit]
    rprint(f"[bold]Evaluating {len(cases)} prompts in mode '{mode}'...[/bold]")

    results = asyncio.run(_run_all(cases, mode, max_concurrency))
    report = _build_report(results, mode)
    _write_outputs(report, output, json_report)

    rprint(
        f"[bold]Summary:[/bold] complexity {report.complexity_accuracy:.1%}, "
        f"category {report.category_accuracy:.1%}, "
        f"pre-filter {report.prefilter_hit_rate:.1%}, "
        f"total cost ${report.total_cost:.6f}"
    )
    return report


def _write_outputs(
    report: EvalReport,
    output: Path,
    json_report: Path | None,
) -> None:
    markdown = _render_markdown(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown, encoding="utf-8")
    rprint(f"[green]Markdown report written to {output}[/green]")

    if json_report:
        json_report.parent.mkdir(parents=True, exist_ok=True)
        json_report.write_text(
            json.dumps(report_to_json_dict(report), indent=2),
            encoding="utf-8",
        )
        rprint(f"[green]JSON report written to {json_report}[/green]")


@app.command()
def run(
    limit: Annotated[
        int,
        typer.Option("--limit", help="Maximum number of prompts to evaluate"),
    ] = DEFAULT_LIMIT,
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help="Evaluation mode: 'classified' uses fusion routing, "
            "'always_ensemble' forces komplex",
        ),
    ] = "classified",
    output: Annotated[
        Path,
        typer.Option("--output", help="Markdown report output path"),
    ] = DEFAULT_REPORT,
    max_concurrency: Annotated[
        int,
        typer.Option("--max-concurrency", help="Concurrent fusion runs"),
    ] = 3,
    json_report: Annotated[
        Path | None,
        typer.Option("--json-report", help="Optional JSON report path"),
    ] = None,
) -> None:
    """Run golden prompts through Fusion and write a report."""
    _execute_eval(limit, mode, output, max_concurrency, json_report)


@app.command("baseline")
def baseline(
    max_concurrency: Annotated[
        int,
        typer.Option("--max-concurrency", help="Concurrent fusion runs"),
    ] = 3,
) -> None:
    """Run full golden set and write eval/baseline.json + report."""
    _execute_eval(
        BASELINE_LIMIT,
        "classified",
        DEFAULT_REPORT,
        max_concurrency,
        DEFAULT_BASELINE_JSON,
    )


@app.command("regression")
def regression(
    baseline_path: Annotated[
        Path,
        typer.Option("--baseline", help="Path to baseline JSON (from eval-baseline)"),
    ] = DEFAULT_BASELINE_JSON,
    threshold: Annotated[
        float,
        typer.Option("--threshold", help="Max allowed degradation per metric (0.0-1.0)"),
    ] = 0.05,
    max_concurrency: Annotated[
        int,
        typer.Option("--max-concurrency", help="Concurrent fusion runs"),
    ] = 3,
    output: Annotated[
        Path,
        typer.Option("--output", help="Regression report output path"),
    ] = DEFAULT_REGRESSION_JSON,
) -> None:
    """Compare current eval results against a baseline and detect regressions.

    Exit code 1 if any metric regressed beyond threshold (CI-ready).
    """
    if not baseline_path.exists():
        rprint(f"[red]Baseline not found: {baseline_path}[/red]")
        rprint("[yellow]Run `devbox run eval-baseline` first.[/yellow]")
        raise typer.Exit(1)

    if not GOLDEN_PATH.exists():
        rprint(f"[red]Golden file not found: {GOLDEN_PATH}[/red]")
        raise typer.Exit(1)

    # Load baseline
    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))

    # Run current eval on full golden set
    cases = load_golden(GOLDEN_PATH)[:BASELINE_LIMIT]
    rprint(f"[bold]Running regression test against baseline ({len(cases)} prompts)...[/bold]")

    results = asyncio.run(_run_all(cases, "classified", max_concurrency))
    report = _build_report(results, "classified")

    # Compare key metrics
    metrics_map = {
        "complexity_accuracy": "Complexity accuracy",
        "category_accuracy": "Category accuracy",
        "prefilter_hit_rate": "Pre-filter hit rate",
        "avg_cost": "Avg cost",
    }

    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    has_regression = False

    for key, label in metrics_map.items():
        baseline_value = baseline_data.get(key, 0.0)
        if key == "avg_cost":
            current_value = report.avg_cost
            delta = current_value - baseline_value
            # Cost regression: current > baseline + threshold (absolute increase)
            if delta > 0.001 and current_value > baseline_value * 1.1:
                regressions.append(
                    {
                        "metric": key,
                        "label": label,
                        "baseline": baseline_value,
                        "current": current_value,
                        "delta": delta,
                        "pct_change": round(delta / max(baseline_value, 1e-9) * 100, 1),
                    }
                )
                has_regression = True
            elif delta < -0.0001:
                improvements.append(
                    {
                        "metric": key,
                        "label": label,
                        "baseline": baseline_value,
                        "current": current_value,
                        "delta": delta,
                    }
                )
        else:
            current_value = getattr(report, key, 0.0)
            delta = current_value - baseline_value
            pct_change = round(abs(delta) * 100, 1)
            if delta < -threshold:
                regressions.append(
                    {
                        "metric": key,
                        "label": label,
                        "baseline": baseline_value,
                        "current": current_value,
                        "delta": delta,
                        "pct_change": pct_change,
                    }
                )
                has_regression = True
            elif delta > 0.01:
                improvements.append(
                    {
                        "metric": key,
                        "label": label,
                        "baseline": baseline_value,
                        "current": current_value,
                        "delta": delta,
                    }
                )

    # Check rubric score regression
    if baseline_data.get("avg_rubric_score", 0) > 0 and report.avg_rubric_score > 0:
        base_rubric = baseline_data.get("avg_rubric_score", 0.0)
        rubric_delta = report.avg_rubric_score - base_rubric
        if rubric_delta < -threshold:
            regressions.append(
                {
                    "metric": "avg_rubric_score",
                    "label": "Avg rubric score",
                    "baseline": base_rubric,
                    "current": report.avg_rubric_score,
                    "delta": rubric_delta,
                    "pct_change": round(abs(rubric_delta) * 100, 1),
                }
            )
            has_regression = True

    # Build regression result
    result = RegressionResult(
        passed=not has_regression,
        baseline_total=baseline_data.get("total", 0),
        current_total=report.total,
        threshold=threshold,
        metrics={
            "complexity_accuracy": {
                "baseline": baseline_data.get("complexity_accuracy", 0),
                "current": report.complexity_accuracy,
            },
            "category_accuracy": {
                "baseline": baseline_data.get("category_accuracy", 0),
                "current": report.category_accuracy,
            },
            "avg_cost": {"baseline": baseline_data.get("avg_cost", 0), "current": report.avg_cost},
            "avg_rubric_score": {
                "baseline": baseline_data.get("avg_rubric_score", 0),
                "current": report.avg_rubric_score,
            },
        },
        regressions=regressions,
        improvements=improvements,
        recommendation="",
    )

    if has_regression:
        result.recommendation = (
            f"Regression detected in {len(regressions)} metrics. Review and fix before merging."
        )
    else:
        result.recommendation = "No significant regressions detected. All metrics within threshold."

    # Render and write output
    _render_regression_output(result, output)

    # Rich output
    if has_regression:
        rprint(f"[bold red]REGRESSION DETECTED[/bold red] — {len(regressions)} metrics degraded")
        table = Table(title="Regressions")
        table.add_column("Metric", style="cyan")
        table.add_column("Baseline", style="yellow")
        table.add_column("Current", style="red")
        table.add_column("Change", style="red")
        for r in regressions:
            table.add_row(
                r["label"],
                f"{r['baseline']:.4f}" if isinstance(r["baseline"], float) else str(r["baseline"]),
                f"{r['current']:.4f}" if isinstance(r["current"], float) else str(r["current"]),
                f"{r.get('pct_change', '—')}%",
            )
        rprint(table)
        rprint(f"\n[bold]Recommendation:[/bold] {result.recommendation}")
        raise typer.Exit(1)
    else:
        rprint("[bold green]PASSED[/bold green] — no regressions detected")
        if improvements:
            rprint(f"[green]{len(improvements)} metrics improved[/green]")
        rprint(f"\n[bold]Recommendation:[/bold] {result.recommendation}")


def _render_regression_output(result: RegressionResult, output: Path) -> None:
    """Write regression report as JSON."""
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "passed": result.passed,
        "threshold": result.threshold,
        "baseline_total": result.baseline_total,
        "current_total": result.current_total,
        "metrics": result.metrics,
        "regressions": result.regressions,
        "improvements": result.improvements,
        "recommendation": result.recommendation,
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    rprint(f"[green]Regression report written to {output}[/green]")


def main() -> None:
    configure_logging()
    app()


if __name__ == "__main__":
    main()
