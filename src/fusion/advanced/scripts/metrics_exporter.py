"""Prometheus metrics exporter for Fusion.

Exposes cost, latency, path-distribution, and error-rate metrics
by scraping fusion_runs.jsonl on a configurable interval.

Usage:
    devbox run metrics-exporter
    EXPORTER_PORT=9091 REFRESH_INTERVAL=15 devbox run metrics-exporter
"""

from __future__ import annotations

import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Lock

import structlog

from fusion.core.utils.cost_tracker import DEFAULT_RUN_LOG, compute_stats, load_runs

logger = structlog.get_logger(__name__)

EXPORTER_PORT = int(os.environ.get("EXPORTER_PORT", "9091"))
REFRESH_INTERVAL = int(os.environ.get("REFRESH_INTERVAL", "15"))
RUNS_PATH = Path(os.environ.get("FUSION_RUNS_PATH", DEFAULT_RUN_LOG))


class MetricsRegistry:
    """Thread-safe metrics store with prometheus text format rendering."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._gauges: dict[str, float] = {}
        self._labels: dict[str, dict[str, str]] = {}

    def set_gauge(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        with self._lock:
            self._gauges[name] = value
            if labels:
                self._labels[name] = labels

    def render(self) -> str:
        """Render all metrics in Prometheus text format."""
        with self._lock:
            lines: list[str] = []
            for name, value in sorted(self._gauges.items()):
                labels = self._labels.get(name, {})
                if labels:
                    label_str = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
                    lines.append(f"{name}{{{label_str}}} {value}")
                else:
                    lines.append(f"{name} {value}")
            return "\n".join(lines) + "\n"


_registry = MetricsRegistry()


def _refresh_metrics() -> None:
    """Load runs from disk and update Prometheus metrics."""
    try:
        runs = load_runs(RUNS_PATH)
    except Exception:
        logger.exception("metrics_exporter.load_failed")
        return

    if not runs:
        _registry.set_gauge("fusion_runs_total", 0)
        return

    stats = compute_stats(runs)
    _registry.set_gauge("fusion_runs_total", float(stats["count"]))
    _registry.set_gauge("fusion_total_cost_usd", stats["total_cost_usd"])
    _registry.set_gauge("fusion_avg_cost_usd", stats["avg_cost_usd"])
    _registry.set_gauge("fusion_avg_latency_s", stats["avg_latency_s"])
    _registry.set_gauge("fusion_rule_based_rate", stats["rule_based_rate"])
    _registry.set_gauge("fusion_ensemble_rate", stats["ensemble_rate"])
    _registry.set_gauge("fusion_success_rate", stats["success_rate"])

    # Per-complexity metrics
    for complexity, bucket in stats.get("by_complexity", {}).items():
        _registry.set_gauge(
            "fusion_runs_by_complexity",
            float(bucket["count"]),
            {"complexity": complexity},
        )
        _registry.set_gauge(
            "fusion_avg_cost_by_complexity",
            bucket["avg_cost_usd"],
            {"complexity": complexity},
        )
        _registry.set_gauge(
            "fusion_avg_latency_by_complexity",
            bucket["avg_latency_s"],
            {"complexity": complexity},
        )

    # Per-category metrics
    for category, bucket in stats.get("by_category", {}).items():
        _registry.set_gauge(
            "fusion_runs_by_category",
            float(bucket["count"]),
            {"category": category},
        )
        _registry.set_gauge(
            "fusion_avg_cost_by_category",
            bucket["avg_cost_usd"],
            {"category": category},
        )

    # Daily cost (last 24h)
    now = time.time()
    daily_cost = sum(r.total_cost_usd for r in runs if _iso_to_unix(r.timestamp) > now - 86400)
    _registry.set_gauge("fusion_daily_cost_usd", daily_cost)

    # Daily run count
    daily_count = sum(1 for r in runs if _iso_to_unix(r.timestamp) > now - 86400)
    _registry.set_gauge("fusion_daily_runs_total", float(daily_count))

    # Error rate (last 24h)
    daily_errors = sum(1 for r in runs if _iso_to_unix(r.timestamp) > now - 86400 and not r.success)
    if daily_count > 0:
        _registry.set_gauge("fusion_daily_error_rate", daily_errors / daily_count)

    logger.info(
        "metrics_exporter.refreshed",
        runs=stats["count"],
        daily_cost=round(daily_cost, 6),
        daily_runs=daily_count,
    )


def _iso_to_unix(iso_str: str) -> float:
    """Convert ISO timestamp to Unix time. Returns 0 on parse failure."""
    try:
        import datetime

        if iso_str.endswith("Z"):
            iso_str = iso_str[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(iso_str)
        return dt.timestamp()
    except (ValueError, TypeError):
        return 0.0


class MetricsHandler(BaseHTTPRequestHandler):
    """HTTP handler serving /metrics and /health endpoints."""

    def do_GET(self) -> None:
        if self.path == "/metrics":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(_registry.render().encode())
        elif self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"OK\n")
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, fmt: str, *args: object) -> None:
        """Suppress default stderr logging — use structlog instead."""
        pass


def _refresh_loop() -> None:
    """Background thread: refresh metrics every REFRESH_INTERVAL seconds."""
    while True:
        _refresh_metrics()
        time.sleep(REFRESH_INTERVAL)


def main() -> None:
    """Start the metrics exporter HTTP server with background refresh."""
    import threading

    # Initial load
    _refresh_metrics()

    # Start background refresh thread
    refresh_thread = threading.Thread(target=_refresh_loop, daemon=True)
    refresh_thread.start()

    server = HTTPServer(("0.0.0.0", EXPORTER_PORT), MetricsHandler)
    logger.info("metrics_exporter.started", port=EXPORTER_PORT, interval=REFRESH_INTERVAL)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("metrics_exporter.shutdown")
        server.shutdown()


if __name__ == "__main__":
    main()
