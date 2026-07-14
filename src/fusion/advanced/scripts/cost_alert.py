"""Slice 15: Cost Alerting — daily cost threshold monitoring with webhook alerts.

Checks fusion_runs.jsonl for the last 24h cost and sends alerts via
Slack webhook (or generic webhook) when thresholds are exceeded.

Usage inside devbox:
    devbox run cost-alert
    devbox run cost-alert --threshold 5.0 --dry-run
    devbox run cost-alert --threshold 25.0 --webhook https://hooks.slack.com/...

Environment variables:
    COST_ALERT_WEBHOOK_URL: Slack/Teams/Discord webhook URL
    COST_ALERT_THRESHOLD: Daily cost threshold in USD (default: 5.0)
    COST_ALERT_CRITICAL_THRESHOLD: Critical threshold (default: 25.0)
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog
import typer
from rich import print as rprint
from rich.table import Table

from fusion.core.utils.cost_tracker import DEFAULT_RUN_LOG, load_runs

logger = structlog.get_logger(__name__)
app = typer.Typer(help="Check Fusion daily costs and optionally send alerts")


def _get_daily_cost(runs_path: Path) -> float:
    """Sum costs from runs in the last 24 hours."""
    runs = load_runs(runs_path)
    cutoff = datetime.now(UTC).timestamp() - 86400
    total = 0.0
    for r in runs:
        try:
            run_ts = datetime.fromisoformat(r.timestamp.replace("Z", "+00:00")).timestamp()
        except (ValueError, TypeError):
            continue
        if run_ts >= cutoff:
            total += r.total_cost_usd
    return round(total, 6)


def _get_daily_stats(runs_path: Path) -> dict[str, Any]:
    """Get detailed daily stats."""
    runs = load_runs(runs_path)
    cutoff = datetime.now(UTC).timestamp() - 86400
    daily_runs = []
    for r in runs:
        try:
            run_ts = datetime.fromisoformat(r.timestamp.replace("Z", "+00:00")).timestamp()
        except (ValueError, TypeError):
            continue
        if run_ts >= cutoff:
            daily_runs.append(r)

    total_cost = sum(r.total_cost_usd for r in daily_runs)
    total_runs = len(daily_runs)
    errors = sum(1 for r in daily_runs if not r.success)
    ensemble_count = sum(1 for r in daily_runs if r.use_ensemble)

    by_complexity: dict[str, int] = {}
    for r in daily_runs:
        by_complexity[r.complexity] = by_complexity.get(r.complexity, 0) + 1

    return {
        "total_cost": round(total_cost, 6),
        "total_runs": total_runs,
        "error_count": errors,
        "error_rate": round(errors / total_runs, 3) if total_runs > 0 else 0.0,
        "ensemble_rate": round(ensemble_count / total_runs, 3) if total_runs > 0 else 0.0,
        "by_complexity": by_complexity,
    }


def _send_webhook(url: str, payload: dict[str, Any]) -> bool:
    """Send POST payload to webhook URL. Returns True on success."""
    try:
        import httpx

        resp = httpx.post(url, json=payload, timeout=10)
        if resp.status_code < 300:
            logger.info("cost_alert.webhook_sent", status=resp.status_code)
            return True
        logger.warning("cost_alert.webhook_failed", status=resp.status_code, body=resp.text[:200])
        return False
    except Exception:
        logger.exception("cost_alert.webhook_error", url=url[:60])
        return False


def _format_slack_payload(stats: dict[str, Any], threshold: float, level: str) -> dict[str, Any]:
    """Build a Slack-compatible message payload for cost alerts."""
    color = "warning" if level == "warning" else "danger"
    emoji = ":warning:" if level == "warning" else ":rotating_light:"

    complexity_line = ", ".join(f"{k}: {v}" for k, v in sorted(stats["by_complexity"].items()))
    text = (
        f"{emoji} *Fusion Daily Cost Alert ({level.upper()})*\n"
        f"• Cost (24h): *${stats['total_cost']:.4f}* (threshold: ${threshold:.2f})\n"
        f"• Runs: {stats['total_runs']} | Errors: {stats['error_count']} "
        f"({stats['error_rate']:.1%}) | Ensemble: {stats['ensemble_rate']:.1%}\n"
        f"• By complexity: {complexity_line}\n"
        f"• Time: {datetime.now(UTC).isoformat()[:19]}Z"
    )

    return {
        "attachments": [
            {
                "color": color,
                "text": text,
                "mrkdwn_in": ["text"],
            }
        ]
    }


def _format_generic_payload(stats: dict[str, Any], threshold: float, level: str) -> dict[str, Any]:
    """Build a generic JSON payload for webhook alerts."""
    return {
        "alert": "fusion_daily_cost",
        "level": level,
        "threshold": threshold,
        "timestamp": datetime.now(UTC).isoformat()[:19] + "Z",
        "stats": stats,
    }


@app.command()
def check(
    threshold: float = typer.Option(
        5.0, "--threshold", "-t", help="Daily cost warning threshold (USD)"
    ),
    critical_threshold: float = typer.Option(
        25.0, "--critical", "-c", help="Daily cost critical threshold (USD)"
    ),
    webhook: str = typer.Option("", "--webhook", "-w", help="Webhook URL (Slack, Discord, Teams)"),
    runs_path: str = typer.Option(str(DEFAULT_RUN_LOG), "--path", help="Path to fusion_runs.jsonl"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show what would happen without sending alerts"
    ),
) -> None:
    """Check daily costs and optionally send webhook alerts.

    Exit codes: 0 = OK, 1 = warning threshold breached, 2 = critical threshold breached.
    """
    path = Path(runs_path)
    if not path.exists():
        rprint(f"[yellow]No runs file at {path}. Nothing to check.[/yellow]")
        raise typer.Exit(0)

    stats = _get_daily_stats(path)

    # Display stats
    table = Table(title="Fusion Daily Cost Report")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Total Cost (24h)", f"${stats['total_cost']:.6f}")
    table.add_row("Total Runs", str(stats["total_runs"]))
    table.add_row("Errors", f"{stats['error_count']} ({stats['error_rate']:.1%})")
    table.add_row("Ensemble Rate", f"{stats['ensemble_rate']:.1%}")
    table.add_row(
        "By Complexity",
        ", ".join(f"{k}: {v}" for k, v in sorted(stats["by_complexity"].items())),
    )
    rprint(table)

    cost = stats["total_cost"]
    webhook_url = webhook or os.environ.get("COST_ALERT_WEBHOOK_URL", "")

    if cost >= critical_threshold:
        rprint(
            f"\n[bold red]CRITICAL: Daily cost ${cost:.4f} "
            f"exceeds ${critical_threshold:.2f}[/bold red]"
        )
        if webhook_url and not dry_run:
            is_slack = "slack.com" in webhook_url or "hooks.slack" in webhook_url
            payload = (
                _format_slack_payload(stats, critical_threshold, "critical")
                if is_slack
                else _format_generic_payload(stats, critical_threshold, "critical")
            )
            _send_webhook(webhook_url, payload)
        elif dry_run:
            rprint("[dim](dry-run: would send CRITICAL alert)[/dim]")
        raise typer.Exit(2)

    if cost >= threshold:
        rprint(
            f"\n[bold yellow]WARNING: Daily cost ${cost:.4f} exceeds ${threshold:.2f}[/bold yellow]"
        )
        if webhook_url and not dry_run:
            is_slack = "slack.com" in webhook_url or "hooks.slack" in webhook_url
            payload = (
                _format_slack_payload(stats, threshold, "warning")
                if is_slack
                else _format_generic_payload(stats, threshold, "warning")
            )
            _send_webhook(webhook_url, payload)
        elif dry_run:
            rprint("[dim](dry-run: would send WARNING alert)[/dim]")
        raise typer.Exit(1)

    rprint("[green]Daily cost within limits.[/green]")
    raise typer.Exit(0)


def main() -> None:
    from fusion.core.utils import configure_logging

    configure_logging()
    app()


if __name__ == "__main__":
    main()
