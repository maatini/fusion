"""Self-Improvement Loop (Slice 19) — fully automated prompt optimization orchestrator.

Coordinates analysis, mini-A/B validation, prompt changes, git versioning,
and rollback into a single command: `devbox run self-improve`.

Usage (inside devbox):
    devbox run self-improve --auto --apply      # Full automated loop
    devbox run self-improve --limit 10 --dry-run # Analyze + validate only
    devbox run self-improve rollback --list      # List available backups
    devbox run self-improve rollback -p classifier  # Rollback a prompt
"""

from __future__ import annotations

import asyncio
import json
import re as regex
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from fusion.advanced.utils.weight_optimizer import (
    compute_weight_adjustments,
)
from fusion.core.eval_rubric import score_rubric
from fusion.core.fusion_engine import run_fusion
from fusion.core.llm import call_model
from fusion.core.utils import configure_logging
from fusion.core.utils.cost_tracker import compute_feedback_stats
from fusion.core.utils.cost_tracker import load_runs as load_tracker_runs

app = typer.Typer(help="Self-Improvement Loop — analyze, validate, apply prompt changes")

console = Console()

# Paths
REPO_ROOT = Path(__file__).parent.parent.parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"
EVAL_DIR = REPO_ROOT / "eval"
GOLDEN_PATH = EVAL_DIR / "golden.jsonl"
BACKUP_DIR = PROMPTS_DIR / "_backups"

PROMPT_FILES = {
    "classifier": PROMPTS_DIR / "classifier_prompt.txt",
    "judge": PROMPTS_DIR / "judge_weighted_prompt.txt",
    "self_critique": PROMPTS_DIR / "self_critique_prompt.txt",
}

ANALYSIS_MODEL = "commandcode/deepseek/deepseek-v4-pro"
MINI_AB_SAMPLE_SIZE = 5
MIN_IMPROVEMENT_THRESHOLD = 0.02


# --- Data structures ---


@dataclass
class AbResult:
    """Result of a mini-A/B test comparing prompt versions."""

    prompt_name: str
    before_scores: list[float] = field(default_factory=list)
    after_scores: list[float] = field(default_factory=list)
    before_avg: float = 0.0
    after_avg: float = 0.0
    before_costs: list[float] = field(default_factory=list)
    after_costs: list[float] = field(default_factory=list)
    before_avg_cost: float = 0.0
    after_avg_cost: float = 0.0
    roi_positive: bool = False
    quality_improved: bool = False
    sample_count: int = 0

    @property
    def score_delta(self) -> float:
        return self.after_avg - self.before_avg

    @property
    def cost_delta(self) -> float:
        return self.after_avg_cost - self.before_avg_cost

    @property
    def summary(self) -> str:
        if self.sample_count == 0:
            return "No samples evaluated"
        return (
            f"Score: {self.before_avg:.3f} -> {self.after_avg:.3f} "
            f"({self.score_delta:+.3f}) | "
            f"Cost: ${self.before_avg_cost:.6f} -> ${self.after_avg_cost:.6f} "
            f"(${self.cost_delta:+.6f}) | "
            f"ROI positive: {self.roi_positive}"
        )


# --- Golden set helpers ---


def _load_golden_samples(limit: int = MINI_AB_SAMPLE_SIZE) -> list[dict[str, Any]]:
    """Load a small sample of golden prompts for mini-A/B testing."""
    if not GOLDEN_PATH.exists():
        return []

    samples: list[dict[str, Any]] = []
    with GOLDEN_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if data.get("quality_rubric"):
                    samples.append(data)
            except json.JSONDecodeError:
                continue

    complexity_order = {"komplex": 0, "mittel": 1, "einfach": 2}
    samples.sort(key=lambda s: complexity_order.get(s.get("expected_complexity", ""), 3))
    return samples[:limit]


async def _run_mini_eval(
    samples: list[dict[str, Any]],
) -> tuple[list[float], list[float]]:
    """Run fusion on each sample and compute rubric scores. Returns (scores, costs)."""
    scores: list[float] = []
    costs: list[float] = []

    for sample in samples:
        rubric = sample.get("quality_rubric", "")
        if not rubric:
            continue
        try:
            result = await run_fusion(sample["prompt"])
            answer = result.get("final_answer", "") or ""
            score = score_rubric(answer, rubric)
            scores.append(score)
            costs.append(float(result.get("total_cost_usd", 0.0)))
        except Exception:
            continue

    return scores, costs


# --- Mini-A/B Testing ---


async def run_mini_ab_test(
    prompt_name: str,
    original_text: str,
    modified_text: str,
    sample_count: int = MINI_AB_SAMPLE_SIZE,
) -> AbResult:
    """Run a mini-A/B test comparing original vs modified prompt."""
    samples = _load_golden_samples(sample_count)
    if not samples:
        console.print("[yellow]No golden samples with rubrics available for A/B test[/yellow]")
        return AbResult(prompt_name=prompt_name)

    prompt_path = PROMPT_FILES.get(prompt_name)
    if not prompt_path:
        return AbResult(prompt_name=prompt_name)

    # Before (current prompt)
    console.print(f"  [dim]Evaluating BEFORE state on {len(samples)} samples...[/dim]")
    before_scores, before_costs = await _run_mini_eval(samples)
    before_avg = sum(before_scores) / len(before_scores) if before_scores else 0.0
    before_avg_cost = sum(before_costs) / len(before_costs) if before_costs else 0.0

    # After (modified prompt)
    console.print(f"  [dim]Evaluating AFTER state on {len(samples)} samples...[/dim]")
    prompt_path.write_text(modified_text, encoding="utf-8")
    try:
        after_scores, after_costs = await _run_mini_eval(samples)
    finally:
        prompt_path.write_text(original_text, encoding="utf-8")

    after_avg = sum(after_scores) / len(after_scores) if after_scores else 0.0
    after_avg_cost = sum(after_costs) / len(after_costs) if after_costs else 0.0

    score_delta = after_avg - before_avg
    cost_delta = after_avg_cost - before_avg_cost
    roi_positive = score_delta >= MIN_IMPROVEMENT_THRESHOLD and (
        cost_delta <= 0 or score_delta / max(cost_delta, 1e-9) > 0.5
    )

    return AbResult(
        prompt_name=prompt_name,
        before_scores=before_scores,
        after_scores=after_scores,
        before_avg=before_avg,
        after_avg=after_avg,
        before_costs=before_costs,
        after_costs=after_costs,
        before_avg_cost=before_avg_cost,
        after_avg_cost=after_avg_cost,
        roi_positive=roi_positive,
        quality_improved=score_delta >= MIN_IMPROVEMENT_THRESHOLD,
        sample_count=len(samples),
    )


# --- Rollback ---


def rollback_prompt(prompt_name: str) -> bool:
    """Restore a prompt from its latest backup. Returns True if successful."""
    prompt_path = PROMPT_FILES.get(prompt_name)
    if not prompt_path:
        console.print(f"[red]Unknown prompt: {prompt_name}[/red]")
        return False

    if not BACKUP_DIR.exists():
        console.print(f"[yellow]No backups found in {BACKUP_DIR}[/yellow]")
        return False

    backups = sorted(
        BACKUP_DIR.glob(f"{prompt_name}_*.txt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not backups:
        console.print(f"[yellow]No backups found for {prompt_name}[/yellow]")
        return False

    latest = backups[0]
    current_text = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""

    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    pre_rollback_backup = BACKUP_DIR / f"{prompt_name}_pre_rollback_{ts}.txt"
    pre_rollback_backup.write_text(current_text, encoding="utf-8")

    prompt_path.write_text(latest.read_text(encoding="utf-8"), encoding="utf-8")
    console.print(f"[green]Rolled back {prompt_name} -> {latest.name}[/green]")
    console.print(f"  [dim]Pre-rollback state saved to {pre_rollback_backup.name}[/dim]")
    return True


def list_backups() -> list[Path]:
    """List all backups, sorted by modification time (newest first)."""
    if not BACKUP_DIR.exists():
        return []
    return sorted(
        BACKUP_DIR.glob("*.txt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


# --- Git helpers ---


def _create_git_branch(branch_name: str) -> bool:
    """Create and checkout a new git branch."""
    try:
        subprocess.run(
            ["git", "checkout", "-b", branch_name],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return True
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Git branch creation failed: {e.stderr}[/red]")
        return False


def _git_commit(message: str, files: list[Path]) -> bool:
    """Stage and commit the given files with a message."""
    try:
        for f in files:
            subprocess.run(
                ["git", "add", str(f.relative_to(REPO_ROOT))],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
        subprocess.run(
            ["git", "commit", "-m", message],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return True
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Git commit failed: {e.stderr}[/red]")
        return False


def _get_current_branch() -> str:
    """Return the current git branch name."""
    try:
        result = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError:
        return "unknown"


# --- Prompt Improvement Logic ---


async def _analyze_with_llm(
    prompt_name: str,
    prompt_text: str,
    analysis_context: str,
    dry_run: bool = False,
) -> list[dict[str, str]]:
    """Use DeepSeek V4 Pro to analyze a prompt and suggest improvements."""
    prompt = f"""You are analyzing a prompt in a cost-aware LLM routing system called Fusion.
The system classifies prompts and routes them to appropriate models.

## Prompt: {prompt_name}
```
{prompt_text}
```

## Context
{analysis_context}

## Task
Identify 1-3 concrete improvements for this prompt. For each:
1. Issue: What specific aspect is suboptimal?
2. Change: Exact text to add, modify, or remove.
3. Impact: Why this change would improve quality, cost-efficiency, or accuracy.

Output ONLY valid minified JSON:
{{"suggestions": [{{"issue": "...", "change": "...", "impact": "..."}}]}}"""

    if dry_run:
        console.print(f"  [dim]DRY RUN - would send {len(prompt)} chars to {ANALYSIS_MODEL}[/dim]")
        return []

    console.print(f"  [cyan]Analyzing prompt with {ANALYSIS_MODEL}...[/cyan]")
    result = await call_model(
        model=ANALYSIS_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=2000,
        timeout=120,
    )

    if result.get("error"):
        console.print(f"  [red]Analysis failed: {result.get('error_message')}[/red]")
        return []

    content = result.get("content", "")
    console.print(
        f"  [green]Analysis complete[/green] "
        f"(${result.get('cost_usd', 0):.6f}, {len(content)} chars)"
    )

    try:
        parsed: dict[str, Any] = json.loads(content)
        suggestions: list[dict[str, str]] = parsed.get("suggestions", [])
        return suggestions
    except json.JSONDecodeError:
        match = regex.search(r"\{[\s\S]*\}", content)
        if match:
            try:
                parsed2: dict[str, Any] = json.loads(match.group(0))
                suggestions2: list[dict[str, str]] = parsed2.get("suggestions", [])
                return suggestions2
            except json.JSONDecodeError:
                pass
    return []


def _apply_suggestion_to_prompt(prompt_text: str, suggestion: dict[str, str]) -> str:
    """Apply a suggestion to a prompt text by appending it as a structured addition."""
    change = suggestion.get("change", "").strip()
    if not change:
        return prompt_text

    issue = suggestion.get("issue", "").strip()
    impact = suggestion.get("impact", "").strip()

    improved = prompt_text.rstrip()
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    improved += f"\n\n<!-- Self-Improvement (auto, {ts}) -->"
    if issue:
        improved += f"\n<!-- Issue: {issue} -->"
    if impact:
        improved += f"\n<!-- Expected impact: {impact} -->"
    improved += f"\n{change}"
    return improved


# --- Core Orchestration ---


async def _run_self_improve(
    apply_changes: bool = False,
    yes: bool = False,
    dry_run: bool = False,
    limit: int = 10,
    ab_sample_count: int = MINI_AB_SAMPLE_SIZE,
) -> dict[str, Any]:
    """Core self-improvement logic."""
    results: dict[str, Any] = {
        "phase": "init",
        "feedback_stats": {},
        "analysis": {},
        "ab_tests": [],
        "applied": [],
        "skipped": [],
        "rollback_available": False,
    }

    # Phase 1: Load feedback stats
    console.print()
    console.print(Panel.fit("[bold]Self-Improvement Loop[/bold]", border_style="blue"))
    console.print()

    feedback_stats = compute_feedback_stats()
    results["feedback_stats"] = feedback_stats

    if feedback_stats.get("total_feedback", 0) > 0:
        console.print("[bold]Feedback Stats:[/bold]")
        console.print(f"  Total feedback: {feedback_stats['total_feedback']}")
        console.print(f"  Avg score: {feedback_stats.get('avg_score', 'N/A')}")
        dist = feedback_stats.get("score_distribution", {})
        if dist:
            dist_str = " | ".join(f"{k}: {v}" for k, v in sorted(dist.items()))
            console.print(f"  Distribution: {dist_str}")
    else:
        console.print("[dim]No user feedback data yet - relying solely on eval metrics[/dim]")

    # Phase 2: Load eval failures for context
    from fusion.advanced.scripts.prompt_optimizer import REPORT_PATH, load_eval_failures

    eval_failures = load_eval_failures(REPORT_PATH, worst_n=limit)
    if eval_failures:
        console.print(f"\n[bold]Eval Context:[/bold] {len(eval_failures)} worst performers loaded")
        worst_categories: dict[str, int] = {}
        worst_complexities: dict[str, int] = {}
        for f in eval_failures:
            worst_categories[f.expected_category] = worst_categories.get(f.expected_category, 0) + 1
            worst_complexities[f.fusion_complexity] = (
                worst_complexities.get(f.fusion_complexity, 0) + 1
            )
        console.print(f"  Categories: {worst_categories}")
        console.print(f"  Complexities: {worst_complexities}")

    # Phase 2.5: Weight Optimization Analysis
    console.print("\n[bold]Phase 2.5: Weight Analysis[/bold]")
    try:
        runs_tracker = load_tracker_runs()
        from fusion.core.utils.cost_tracker import load_feedback as load_fb

        fb_list = load_fb()
        weight_adjustments = compute_weight_adjustments(runs_tracker, fb_list, days=30)
        sig_adj = [a for a in weight_adjustments if a.is_significant]
        if sig_adj:
            console.print(
                f"  [green]{len(sig_adj)} significant weight adjustments suggested[/green]"
            )
            for a in sig_adj[:5]:
                short = a.model_id.split("/")[-1]
                sign = "+" if a.delta >= 0 else ""
                console.print(
                    f"    [{a.category}] {short}: {a.current_weight:.2f} -> "
                    f"{a.proposed_weight:.2f} ({sign}{a.delta:.3f}) "
                    f"[dim]({a.reason})[/dim]"
                )
            console.print("  [dim]Run: devbox run weight-optimize --apply[/dim]")
        else:
            console.print("  [dim]No significant weight adjustments needed[/dim]")
        # Add to analysis context
        results["weight_adjustments"] = len(sig_adj)
    except Exception as exc:
        console.print(f"  [yellow]Weight analysis skipped: {exc}[/yellow]")

    # Phase 3: Analyze prompts and generate suggestions
    console.print("\n[bold]Phase 3: Prompt Analysis[/bold]")

    for prompt_name, prompt_path in PROMPT_FILES.items():
        if not prompt_path.exists():
            continue

        prompt_text = prompt_path.read_text(encoding="utf-8")
        console.print(f"\n[bold cyan]{prompt_name}[/bold cyan] ({len(prompt_text)} chars)")

        # Build context
        context_parts = []
        if feedback_stats.get("total_feedback", 0) > 0:
            context_parts.append(
                f"User feedback avg score: {feedback_stats['avg_score']}/5. "
                f"Score distribution: {feedback_stats.get('score_distribution', {})}"
            )

        if prompt_name == "judge":
            relevant = [
                f
                for f in eval_failures
                if "komplex" in (f.expected_complexity, f.fusion_complexity)
            ][:5]
        else:
            relevant = eval_failures[:5]

        if relevant:
            failure_text = "\n".join(
                f"- {f.description}: score={f.fusion_score:.2f}, "
                f"complexity={f.fusion_complexity}, roi={f.roi:+.2f}"
                for f in relevant
            )
            context_parts.append(f"Worst eval failures:\n{failure_text}")

        context = "\n\n".join(context_parts) if context_parts else "No specific issues found."

        suggestions = await _analyze_with_llm(prompt_name, prompt_text, context, dry_run=dry_run)
        results["analysis"][prompt_name] = suggestions

        if not suggestions:
            if dry_run:
                console.print(f"  [dim]Dry run - would analyze {prompt_name}[/dim]")
            else:
                console.print(f"  [green]No issues found for {prompt_name}[/green]")
            continue

        for i, s in enumerate(suggestions[:3], 1):
            console.print(f"\n  [bold]#{i}[/bold] [yellow]{s.get('issue', '?')[:120]}[/yellow]")
            console.print(f"  Change: {s.get('change', '')[:200]}")
            console.print(f"  Impact: {s.get('impact', '')[:150]}")

        # Phase 4: Mini-A/B test
        if apply_changes and suggestions:
            console.print(f"\n  [bold]Mini-A/B Test for {prompt_name}[/bold]")
            modified_text = _apply_suggestion_to_prompt(prompt_text, suggestions[0])

            ab_result = await run_mini_ab_test(
                prompt_name, prompt_text, modified_text, sample_count=ab_sample_count
            )
            results["ab_tests"].append(ab_result)
            console.print(f"  {ab_result.summary}")

            if ab_result.roi_positive:
                console.print("  [bold green]AB Test PASSED - improvement detected[/bold green]")
                should_apply = yes or typer.confirm(
                    f"  Apply changes to {prompt_name}?", default=True
                )

                if should_apply:
                    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
                    backup_path = BACKUP_DIR / f"{prompt_name}_{ts}.txt"
                    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
                    backup_path.write_text(prompt_text, encoding="utf-8")
                    prompt_path.write_text(modified_text, encoding="utf-8")
                    console.print(f"  [green]Applied changes to {prompt_name}[/green]")
                    console.print(f"  [dim]Original backed up to {backup_path.name}[/dim]")
                    results["applied"].append(prompt_name)
                    results["rollback_available"] = True
                else:
                    console.print(f"  [yellow]Skipped {prompt_name} (user declined)[/yellow]")
                    results["skipped"].append(prompt_name)
            else:
                console.print(
                    "  [yellow]AB Test FAILED - no significant improvement, skipping[/yellow]"
                )
                results["skipped"].append(prompt_name)

    # Phase 5: Git versioning
    if results["applied"] and apply_changes:
        console.print("\n[bold]Phase 5: Version Control[/bold]")
        current_branch = _get_current_branch()
        branch_ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        branch_name = f"auto/self-improve-{branch_ts}"

        applied_names = ", ".join(results["applied"])
        commit_msg = f"auto(self-improve): optimize {applied_names} prompts\n\n"
        commit_msg += f"Applied {len(results['applied'])} prompt improvement(s) "
        commit_msg += "validated via mini-A/B testing.\n"

        for ab in results["ab_tests"]:
            if ab.prompt_name in results["applied"]:
                commit_msg += f"\n- {ab.prompt_name}: {ab.summary}"

        if (
            yes
            or typer.confirm(f"Create git branch '{branch_name}' and commit changes?", default=True)
        ) and _create_git_branch(branch_name):
            changed_files = [PROMPT_FILES[n] for n in results["applied"]]
            if _git_commit(commit_msg, changed_files):
                console.print(f"[green]Committed to branch '{branch_name}'[/green]")
                console.print(
                    f"[dim]Return to '{current_branch}' with: git checkout {current_branch}[/dim]"
                )

    # Summary
    console.print()
    weight_info = (
        f"\nWeight adjustments suggested: {results.get('weight_adjustments', 0)}"
        if results.get("weight_adjustments")
        else ""
    )
    summary_panel = Panel.fit(
        f"[bold]Self-Improvement Complete[/bold]\n\n"
        f"Analyzed: {len(results['analysis'])} prompts\n"
        f"A/B tested: {len(results['ab_tests'])}\n"
        f"Applied: {len(results['applied'])} ({', '.join(results['applied']) or 'none'})\n"
        f"Skipped: {len(results['skipped'])} ({', '.join(results['skipped']) or 'none'})\n"
        f"Rollback available: {'yes' if results['rollback_available'] else 'no'}"
        f"{weight_info}\n",
        border_style="green" if results["applied"] else "yellow",
    )
    console.print(summary_panel)

    return results


# --- CLI ---


@app.command()
def improve(
    apply_changes: Annotated[
        bool, typer.Option("--apply", help="Apply validated changes to prompts")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip all confirmation prompts")] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Analyze without LLM calls or file changes")
    ] = False,
    limit: Annotated[
        int, typer.Option("--limit", "-n", help="Number of worst eval failures to analyze")
    ] = 10,
    ab_samples: Annotated[
        int, typer.Option("--ab-samples", help="Number of golden samples for mini-A/B tests")
    ] = MINI_AB_SAMPLE_SIZE,
) -> None:
    """Run the self-improvement loop: analyze -> validate -> apply.

    Coordinates all phases: loads feedback stats, analyzes eval failures,
    runs mini-A/B tests on golden samples, applies changes with confirmation,
    and creates git branches for versioning.

    Examples:
        devbox run self-improve --dry-run           # Analyze without changes
        devbox run self-improve --apply             # Full loop with confirmation
        devbox run self-improve --apply -y          # Full auto, no prompts
    """
    configure_logging()

    if dry_run:
        console.print("[bold yellow]DRY RUN - no API calls, no file changes[/bold yellow]")

    asyncio.run(
        _run_self_improve(
            apply_changes=apply_changes,
            yes=yes,
            dry_run=dry_run,
            limit=limit,
            ab_sample_count=ab_samples,
        )
    )


@app.command()
def rollback(
    prompt: Annotated[
        str,
        typer.Option("--prompt", "-p", help="Prompt to rollback (classifier|judge|self_critique)"),
    ] = "",
    list_only: Annotated[bool, typer.Option("--list", "-l", help="List available backups")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip confirmation prompt")] = False,
) -> None:
    """Rollback prompt changes from backups.

    Examples:
        devbox run self-improve rollback --list          # Show available backups
        devbox run self-improve rollback -p classifier   # Rollback classifier
    """
    configure_logging()

    if list_only:
        backups = list_backups()
        if not backups:
            console.print("[yellow]No backups found[/yellow]")
            return

        table = Table(title="Available Backups")
        table.add_column("Prompt", style="cyan")
        table.add_column("Backup File")
        table.add_column("Date", justify="right")

        for b in backups:
            parts = b.stem.split("_")
            prompt_name = parts[0] if parts else "?"
            mtime = datetime.fromtimestamp(b.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            table.add_row(prompt_name, b.name, mtime)

        console.print(table)
        return

    if prompt and prompt not in PROMPT_FILES:
        console.print(
            f"[red]Unknown prompt: {prompt}. Use classifier, judge, or self_critique.[/red]"
        )
        raise typer.Exit(code=1)

    if not prompt:
        console.print(
            "[yellow]Specify a prompt with --prompt, or use --list to see backups[/yellow]"
        )
        raise typer.Exit(code=1)

    if not BACKUP_DIR.exists():
        console.print("[yellow]No backups directory found[/yellow]")
        raise typer.Exit(code=1)

    backups = sorted(
        BACKUP_DIR.glob(f"{prompt}_*.txt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not backups:
        console.print(f"[yellow]No backups found for {prompt}[/yellow]")
        raise typer.Exit(code=1)

    latest = backups[0]
    mtime = datetime.fromtimestamp(latest.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    console.print(f"Latest backup for {prompt}: {latest.name} ({mtime})")

    if not yes and not typer.confirm("Restore this backup?", default=True):
        console.print("[dim]Rollback cancelled[/dim]")
        return

    if rollback_prompt(prompt):
        console.print(f"[green]Successfully rolled back {prompt}[/green]")
    else:
        console.print(f"[red]Rollback failed for {prompt}[/red]")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
