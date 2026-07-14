"""Self-Refinement analysis tool (Slice 16, extended Slice 19).

Analyzes recent Fusion runs and feedback to suggest prompt/routing
improvements. Uses DeepSeek V4 Pro to evaluate its own performance.

Slice 19 additions: --apply/--yes flags, feedback stats integration.

Usage (inside devbox):
    devbox run self-refine --limit 5
    devbox run self-refine --limit 10 --dry-run
    devbox run self-refine --apply --yes
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import typer
from rich import print as rprint
from rich.panel import Panel
from rich.table import Table

from fusion.core.llm import call_model
from fusion.core.utils.cost_tracker import (
    RunFeedback,
    RunRecord,
    compute_feedback_stats,
    load_feedback,
    load_runs,
)

app = typer.Typer(help="Fusion Self-Refinement — analyze own runs and suggest improvements")


def _build_analysis_prompt(
    runs: list[RunRecord],
    feedback_list: list[RunFeedback],
) -> str:
    """Build a prompt for DeepSeek V4 Pro to analyze Fusion's own performance."""
    runs_summary: list[str] = []
    for r in runs[:10]:  # limit context
        runs_summary.append(
            f"- {r.run_id}: complexity={r.complexity}, category={r.category}, "
            f"cost=${r.total_cost_usd:.6f}, confidence={r.classifier_confidence:.2f}, "
            f"ensemble={r.use_ensemble}, success={r.success}"
        )

    # Link feedback
    feedback_by_run: dict[str, list[int]] = {}
    for fb in feedback_list:
        feedback_by_run.setdefault(fb.run_id, []).append(fb.score)

    feedback_summary: list[str] = []
    for run_id, scores in feedback_by_run.items():
        avg = sum(scores) / len(scores)
        feedback_summary.append(
            f"- {run_id}: avg_score={avg:.1f} ({len(scores)} ratings): {scores}"
        )

    prompt = f"""You are analyzing the performance of "Fusion",
an intelligent LLM routing system that classifies prompts by complexity
and routes them to appropriate models.

## Recent Runs
{chr(10).join(runs_summary) if runs_summary else "(no runs)"}

## Human Feedback
{chr(10).join(feedback_summary) if feedback_summary else "(no feedback yet)"}

## Task
Analyze these runs and feedback. Identify:
1. **Worst Performers**: Runs with low confidence, high cost, or poor feedback.
2. **Patterns**: Are certain categories or complexity levels consistently underperforming?
3. **Suggestions**: What concrete changes would improve quality or reduce cost?
   - Classifier prompt improvements?
   - Routing rule adjustments?
   - Panel/model selection changes?
   - Weight adjustments (which models should have higher/lower weight in which category)?

Output valid minified JSON:
{{
  "worst_performers": ["run_id1", "run_id2"],
  "patterns": ["pattern description 1", "pattern description 2"],
  "suggestions": [
    {{"target": "classifier_prompt|routing|panel|judge", "issue": "...", "fix": "..."}}
  ],
  "overall_assessment": "1-2 sentence summary"
}}"""
    return prompt


def _parse_analysis(raw: str) -> dict[str, Any]:
    """Extract JSON from model response, handling markdown code fences."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first (```json) and last (```) lines
        text = "\n".join(lines[1:-1]) if len(lines) > 2 else text
    try:
        result: dict[str, Any] = json.loads(text)
        return result
    except json.JSONDecodeError:
        return {
            "error": "Failed to parse analysis",
            "raw": raw[:500],
            "worst_performers": [],
            "patterns": [],
            "suggestions": [],
            "overall_assessment": "Parse error — see raw output",
        }


async def run_analysis(
    limit: int = 10,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the self-refinement analysis.

    Args:
        limit: Max number of recent runs to analyze.
        dry_run: If True, print the analysis prompt but don't call the model.

    Returns:
        Analysis result dict.
    """
    runs = load_runs()
    feedback_list = load_feedback()

    if not runs:
        rprint("[yellow]No runs found in fusion_runs.jsonl[/yellow]")
        return {"error": "no_runs"}

    # Take most recent runs (runs are appended, last = newest)
    recent = runs[-limit:] if len(runs) > limit else runs

    rprint(f"[bold]Analyzing {len(recent)} recent runs[/bold]")
    rprint(f"  Feedback records available: {len(feedback_list)}")

    prompt = _build_analysis_prompt(recent, feedback_list)

    if dry_run:
        rprint("\n[bold cyan]--- Analysis Prompt (dry-run) ---[/bold cyan]")
        rprint(Panel(prompt[:2000], title="Prompt Preview"))
        return {"dry_run": True, "prompt_length": len(prompt)}

    rprint("\n[bold]Calling DeepSeek V4 Pro for self-analysis...[/bold]")
    result = await call_model(
        model="commandcode/deepseek/deepseek-v4-pro",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=2000,
    )

    if result.get("error"):
        rprint(f"[red]Analysis failed: {result.get('error_message', 'unknown')}[/red]")
        return {"error": result.get("error_message", "analysis_failed")}

    analysis = _parse_analysis(result["content"])

    # Display results
    rprint(f"\n[bold green]Analysis complete (${result.get('cost_usd', 0):.6f})[/bold green]")

    if analysis.get("overall_assessment"):
        rprint(f"\n[bold]Overall:[/bold] {analysis['overall_assessment']}")

    if analysis.get("worst_performers"):
        table = Table(title="Worst Performers")
        table.add_column("Run ID", style="red")
        for rid in analysis["worst_performers"]:
            # Find the run for context
            run = next((r for r in recent if r.run_id == rid), None)
            if run:
                table.add_row(
                    f"{rid} (${run.total_cost_usd:.6f}, {run.complexity}, "
                    f"conf={run.classifier_confidence:.2f})"
                )
            else:
                table.add_row(rid)
        rprint(table)

    if analysis.get("patterns"):
        rprint("\n[bold]Patterns Detected:[/bold]")
        for p in analysis["patterns"]:
            rprint(f"  - {p}")

    if analysis.get("suggestions"):
        rprint("\n[bold]Suggestions:[/bold]")
        for s in analysis["suggestions"]:
            target = s.get("target", "?")
            issue = s.get("issue", "?")
            fix = s.get("fix", "?")
            rprint(f"  [[bold]{target}[/bold]] {issue}")
            rprint(f"    → {fix}")

    return analysis


@app.command()
def refine(
    limit: int = typer.Option(10, "--limit", "-n", help="Number of recent runs to analyze"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show analysis prompt without calling model"
    ),
    apply_changes: bool = typer.Option(
        False, "--apply", help="Apply suggested changes after analysis"
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompts"),
    json_output: bool = typer.Option(False, "--json", help="Output raw JSON"),
) -> None:
    """Analyze recent Fusion runs and suggest improvements.

    Integrates user feedback stats and eval metrics for richer analysis.
    With --apply, prompts can be automatically improved after analysis.
    """
    # Show feedback stats context
    fb_stats = compute_feedback_stats()
    if fb_stats.get("total_feedback", 0) > 0:
        rprint(
            f"[bold]Feedback Stats:[/bold] {fb_stats['total_feedback']} ratings, "
            f"avg {fb_stats.get('avg_score', 'N/A')}/5"
        )
        dist = fb_stats.get("score_distribution", {})
        if dist:
            dist_str = " | ".join(f"{k}: {v}" for k, v in sorted(dist.items()))
            rprint(f"  Distribution: {dist_str}")
        rprint()

    result = asyncio.run(run_analysis(limit=limit, dry_run=dry_run))

    if json_output:
        rprint(json.dumps(result, indent=2, default=str))

    # Auto-apply suggestions if requested
    if apply_changes and not dry_run and result.get("suggestions"):
        suggestions = result["suggestions"]
        rprint(f"\n[bold]Found {len(suggestions)} suggestion(s)[/bold]")

        for i, s in enumerate(suggestions, 1):
            target = s.get("target", "?")
            issue = s.get("issue", "?")
            fix = s.get("fix", "?")
            rprint(f"\n  [bold]#{i}[/bold] [{target}] {issue}")
            rprint(f"    Fix: {fix}")

        if yes or typer.confirm("\nApply these suggestions to prompt files?", default=False):
            # Import here to avoid circular imports
            from fusion.advanced.scripts.prompt_optimizer import (
                PROMPT_FILES as OPT_PROMPT_FILES,
            )
            from fusion.advanced.scripts.prompt_optimizer import (
                apply_prompt_change,
                backup_prompt,
            )

            applied = []
            for s in suggestions:
                target = s.get("target", "")
                if "classifier" in target and "classifier" in OPT_PROMPT_FILES:
                    prompt_name = "classifier"
                elif "judge" in target and "judge" in OPT_PROMPT_FILES:
                    prompt_name = "judge"
                elif "self_critique" in target and "self_critique" in OPT_PROMPT_FILES:
                    prompt_name = "self_critique"
                else:
                    rprint(f"  [yellow]Cannot map '{target}' to a prompt file[/yellow]")
                    continue

                path = OPT_PROMPT_FILES[prompt_name]
                text = path.read_text(encoding="utf-8")
                backup_prompt(prompt_name)
                improved = apply_prompt_change(
                    text,
                    {
                        "root_cause": issue,
                        "suggested_change": fix,
                        "expected_impact": "Applied from self-refine analysis",
                    },
                )
                path.write_text(improved, encoding="utf-8")
                applied.append(prompt_name)
                rprint(f"  [green]Applied to {prompt_name}[/green]")

            if applied:
                rprint(f"\n[green]Applied suggestions to: {', '.join(applied)}[/green]")
                rprint("[dim]Originals backed up to prompts/_backups/[/dim]")
            else:
                rprint("[yellow]No suggestions applied[/yellow]")
        else:
            rprint("[dim]Skipped application[/dim]")


if __name__ == "__main__":
    app()
