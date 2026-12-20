"""Independent read-only heartbeat check. No API, credentials or trading imports."""
import argparse
import datetime as dt
import json
import shutil
import socket
import sys
import time
from pathlib import Path


def inspect(state, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    alarms = set()
    metrics = {}
    def age(timestamp):
        return (now - dt.datetime.fromisoformat(timestamp)).total_seconds()
    try:
        status = json.loads((state / "status.json").read_text())
        metrics["heartbeat_seconds"] = age(status["generated_at_utc"])
        if not 0 <= metrics["heartbeat_seconds"] <= 60:
            alarms.add("HEARTBEAT_LOST")
        if status["risk"]["killed"]:
            alarms.add("PERSISTENT_KILL")
        if not status["entry_enabled"]:
            alarms.add("ENTRY_DISABLED")
        if status["error"] or not status["account"]:
            alarms.add("ACCOUNT_OR_WORKER_ERROR")
        if status["pending_orders"]:
            alarms.add("ORDER_UNRESOLVED")
        if not status["data_operational"]:
            alarms.add("DATA_OFFLINE")
        for key, value in status["deferrals"].items():
            if value:
                alarms.add("DEFERRED")
                metrics[key] = int(value)
        if status.get("risk", {}).get("warnings"):
            alarms.add("EQUITY_WARNING")
        if status.get("protection_gap"):
            alarms.add("PROTECTION_UNVERIFIED")
        if "EXIT_INCOMPLETE_REVIEW" in status["actions"] or "SNAPSHOT_FAILED" in status["actions"]:
            alarms.add("EXIT_REVIEW")
        distance = status["risk"].get("liquidation_distance_pct")
        if distance is not None and distance < 10:
            alarms.add("LIQUIDATION_DISTANCE_LOW")
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        alarms.add("STATUS_MISSING_OR_INVALID")
    try:
        signal = json.loads((state / "signal.json").read_text())
        metrics["signal_seconds"] = age(signal["generated_at_utc"])
        metrics["data_seconds"] = age(signal["data_close_at"])
        metrics["bar_seconds"] = age(signal["signal_at"])
        if (not signal["quality"]["valid"] or not 0 <= metrics["signal_seconds"] <= 600
                or not 0 <= metrics["data_seconds"] <= 600 or not 0 <= metrics["bar_seconds"] <= 14520):
            alarms.add("STALE_SIGNAL")
        if signal.get("compute_seconds", 0) >= 240:
            alarms.add("SLOW_SIGNAL")
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        alarms.add("SIGNAL_MISSING_OR_INVALID")
    try:
        usage = shutil.disk_usage(state)
        if usage.free < max(1024**3, usage.total * .1):
            alarms.add("LOW_DISK")
    except OSError:
        alarms.add("DISK_UNKNOWN")
    if (state/"authorization.json").exists():
        try:
            health = json.loads((state/"backup_health.json").read_text())
            if not health["ok"] or not 0 <= age(health["at"]) <= 1200:
                alarms.add("BACKUP_UNHEALTHY")
        except (OSError, ValueError, TypeError, KeyError):
            alarms.add("BACKUP_UNHEALTHY")
    return {"at": now.isoformat(), "alarms": sorted(alarms), "metrics": metrics}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--loop", action="store_true")
    p.add_argument("--local-socket", help="optional local Unix datagram receiver")
    args = p.parse_args()
    previous = None
    due = 0
    while True:
        result = inspect(args.state)
        alarms = result["alarms"]
        if alarms != previous or time.monotonic() >= due:
            message = json.dumps(result, allow_nan=False)
            print(message, file=sys.stderr if alarms else sys.stdout, flush=True)
            delivered = True
            if args.local_socket:
                try:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as out:
                        out.settimeout(1)
                        out.sendto(message.encode(), args.local_socket)
                except OSError:
                    delivered = False
                    print("ALERT_DELIVERY_FAILED", file=sys.stderr, flush=True)
            if not args.loop:
                return 2 if not delivered else int(bool(alarms))
            if delivered:
                previous, due = alarms, time.monotonic() + 300
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(main())
