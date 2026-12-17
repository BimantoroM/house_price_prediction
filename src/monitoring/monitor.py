import json
import os
import re
import time
from pathlib import Path
from typing import Any

from src.utils.config import load_config
from src.utils.logger import get_logger, log_event

LOG_LINE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \| (?P<level>[A-Z]+) \| (?P<logger>[^|]+) \| (?P<message>.*)$"
)


def parse_log_entries(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []

    entries: list[dict[str, Any]] = []
    for raw_line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = LOG_LINE_RE.match(raw_line.strip())
        if not match:
            continue

        msg = match.group("message").strip()
        event_name = msg
        payload: dict[str, Any] = {}

        if " | " in msg:
            left, right = msg.split(" | ", 1)
            event_name = left.strip()
            try:
                parsed = json.loads(right.strip())
                if isinstance(parsed, dict):
                    payload = parsed
            except json.JSONDecodeError:
                payload = {"raw": right.strip()}

        entries.append(
            {
                "ts": match.group("ts"),
                "level": match.group("level"),
                "event": event_name,
                "payload": payload,
            }
        )
    return entries


def summarize_logs(entries: list[dict[str, Any]]) -> dict[str, Any]:
    pred_completed = [e for e in entries if e["event"] == "prediction_completed"]
    pred_failed = [e for e in entries if e["event"] == "prediction_failed"]
    sys_metrics = [e for e in entries if e["event"] == "system_performance_metrics"]

    latencies = [
        float(e["payload"]["latency_ms"])
        for e in pred_completed
        if "latency_ms" in e["payload"] and e["payload"]["latency_ms"] is not None
    ]
    total_rows = sum(
        int(e["payload"].get("count", 0))
        for e in pred_completed
        if str(e["payload"].get("count", "")).isdigit()
    )

    latest_sys = sys_metrics[-1]["payload"] if sys_metrics else {}
    avg_latency_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    max_latency_ms = round(max(latencies), 2) if latencies else 0.0

    return {
        "total_log_entries": len(entries),
        "prediction_requests_completed": len(pred_completed),
        "prediction_requests_failed": len(pred_failed),
        "total_predictions_served": total_rows,
        "avg_latency_ms": avg_latency_ms,
        "max_latency_ms": max_latency_ms,
        "latest_peak_memory_mb": latest_sys.get("peak_memory_mb"),
        "latest_load_avg_1m": latest_sys.get("load_avg_1m"),
    }


def run_monitor_loop(
    config_path: str = "config/config.yaml",
    interval_seconds: int = 10,
    once: bool = False,
) -> None:
    cfg = load_config(config_path)
    log_cfg = cfg.get("logging", {})
    log_file = Path(log_cfg.get("log_file", "logs/app.log"))

    logger = get_logger(
        name="house_price_monitor",
        level=log_cfg.get("level", "INFO"),
        log_file=log_file,
    )

    log_event(
        logger,
        "monitoring_started",
        step="system_monitoring",
        log_file=str(log_file),
        interval_seconds=interval_seconds,
    )

    while True:
        entries = parse_log_entries(log_file)
        summary = summarize_logs(entries)
        log_event(
            logger,
            "monitoring_snapshot",
            step="system_monitoring",
            **summary,
        )
        if once:
            break
        time.sleep(interval_seconds)


if __name__ == "__main__":
    interval = int(os.getenv("MONITOR_INTERVAL_SECONDS", "10"))
    run_once = os.getenv("MONITOR_ONCE", "false").lower() in {"1", "true", "yes"}
    run_monitor_loop(interval_seconds=interval, once=run_once)
