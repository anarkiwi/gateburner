"""Inspect a running or completed Gateburner job."""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from . import checks, precision_audit

_ADVICE = {
    "full": "one oversized request or max_items ends batches early",
    "wait": "upstream is slower than max_wait, or key splits the work too finely",
    "idle": "window or admission stops upstream, so raise window",
    "end": "the input is short for this limit",
    "memory": "device memory is below limit, so lower limit or free memory",
    "retry": "batches fail, so lower limit",
}


def dump(directory, row):
    """Signal only a live worker still holding the registered stack file."""
    if "tid" in row:
        print("\n".join(row.get("stack", [])))
        return
    pid = row["pid"]
    target = directory / f"{pid}.stack"
    handle = os.pidfd_open(pid)
    try:
        if not target.samefile(f"/proc/{pid}/fd/{row['fd']}"):
            raise ValueError("worker stack file changed")
        signal.pidfd_send_signal(handle, signal.SIGUSR2)
    finally:
        os.close(handle)
    print(f"Stack requested in {target}")


def resources(row):
    """Show memory once per process and identify thread samples by TID."""
    if "tid" in row:
        return ("TID", row["tid"], *row.get("stack", [])[:1], row.get("cuda", ""))
    return (
        "RSS MiB",
        row.get("rss", 0) >> 20,
        "peak MiB",
        max(row.get("peak", 0), row.get("high_water", 0)) >> 20,
        "peak task",
        row.get("peak_task", "-"),
        "helpers",
        row.get("children", {}),
    )


def report(state):
    """Summarise last sample and worker activity."""
    now = time.time()
    print(
        "finished" if state["finished"] else "last sample",
        f"{now-state['time']:.1f}s ago",
        f"{state['completed']}/{state['submitted']} tasks",
        f"{state['failed']} failed",
    )
    print(
        "coordinator",
        state["coordinator"]["pid"],
        "RSS MiB",
        state["coordinator"]["rss"] >> 20,
    )
    for card in state["gpu"]:
        print("GPU", card)
    group = state["cgroup"]
    if group:
        print(
            "cgroup bytes",
            group["current"],
            "/",
            group["limit"],
            "OOM kills since start",
            group.get("kills_since_start", "?"),
        )
    if "last_error" in state:
        print("Last failure", state["last_error"])
    for row in state["workers"].values():
        end = row["ended"] if row["phase"] in ("done", "failed") else state["time"]
        print(
            row["pid"],
            row["status"],
            row["phase"],
            row.get("task", "-"),
            row.get("label", ""),
            f"{end-row['started']:.1f}s",
            "CPU%",
            row.get("cpu_pct", "-"),
            "idle",
            f"{row.get('idle_s',0):.3f}s",
            *resources(row),
        )
        if row.get("detail"):
            print("  ", row["detail"], f"{now-row['updated']:.1f}s ago")


def bottlenecks(stages):
    """Identify candidates by comparing measured queue pressure and occupancy."""
    pressure = max(stages, key=lambda row: row.get("queue_mean", 0))
    if pressure.get("queue_mean"):
        print(
            "Largest mean queue",
            pressure["name"],
            f"{pressure['queue_mean']:.2f} items",
        )
    busiest = max(stages, key=lambda row: row.get("busy_pct", 0))
    if busiest.get("busy_pct"):
        print(
            "Highest stage occupancy",
            busiest["name"],
            f"{busiest['busy_pct']:.1f}%",
        )


def batching(row, explain):
    """Show how full a coalescing stage's batches are and what released them."""
    print(
        "  batches",
        row["batches"],
        f"mean fill {100*row['mean_fill']:.1f}%",
        f"requests {row['mean_requests']:.1f}/batch",
        "flushes",
        " ".join(f"{k}={n}" for k, n in sorted(row["flushes"].items())) or "-",
        f"wait mean {1000*row['mean_wait_s']:.2f}ms max {1000*row['max_wait_s']:.2f}ms",
        "splits",
        row["splits"],
    )
    if not explain or not row["batches"] or row["mean_fill"] >= 0.5:
        return
    reason = max(row["flushes"], key=row["flushes"].get)
    print("  Poorly filled, mostly by", f"{reason}:", _ADVICE.get(reason, "-"))


def progress(row, explain):
    """One stage's counters and, when it coalesces, its batches."""
    print(
        row["name"],
        row["pool"],
        "active",
        row["active"],
        "queued",
        row["queued"],
        "complete",
        row["completed"],
        f"{row['rate']:.2f}/s",
        f"mean service {1000*row.get('mean_service_s',0):.2f}ms",
        f"mean wait {1000*row.get('queue_wait_s',0):.2f}ms",
        f"busy {row.get('busy_pct',0):.1f}%",
        "errors",
        row.get("errors", 0),
        "timeouts",
        row.get("timeouts", 0),
    )
    if "coalesce" in row:
        batching(row["coalesce"], explain)


def inspect_job(args, parser):
    """Read the scheduler snapshot and its independent live pool samples."""
    job = json.loads((args.directory / "job.json").read_text(encoding="utf8"))
    if not job:
        parser.error("waiting for admission")
    pools = {}
    for kind in {row["pool"] for row in job["stages"]}:
        for path in args.directory.glob(f"{kind}*/status.json"):
            state = json.loads(path.read_text(encoding="utf8"))
            if state:
                pools[path.parent.name] = state
    if args.command == "stack":
        for kind, state in pools.items():
            if not state["finished"] and args.pid in state["workers"]:
                dump(args.directory / kind, state["workers"][args.pid])
                return
        parser.error("expected an active worker PID or TID")
    if args.json:
        print(json.dumps(dict(job, pools=pools)))
        return
    print(job["status"], "reserved bytes", job["reserved"], "budget", job["budget"])
    print(
        "control",
        job.get("control", {}),
        "inbox",
        job.get("inbox"),
        "source seconds",
        job.get("source_s"),
        "consumer seconds",
        job.get("consumer_s"),
    )
    if "observed_peak" in job:
        print(
            "retained",
            job["retained"],
            "observed peak",
            job["observed_peak"],
            "free",
            job["free"],
            "splits",
            job["splits"],
        )
    print("buffered", job["buffered"], job["blocked"], job["error"] or "")
    if args.command == "explain":
        bottlenecks(job["stages"])
    for row in job["stages"]:
        progress(row, args.command == "explain")
    for kind, state in pools.items():
        print(kind)
        show(state, args.command)


def show(state, command):
    """Select memory, worker or stall evidence from a snapshot."""
    if command == "workers":
        for worker, row in state["workers"].items():
            print(worker, row["phase"], row.get("label", ""), row.get("detail", ""))
    elif command == "memory":
        print(
            "coordinator",
            state["coordinator"],
            "cgroup",
            state["cgroup"],
            "GPU",
            state["gpu"],
        )
        for row in state["workers"].values():
            print(row["pid"], *resources(row))
    else:
        report(state)
        if command == "explain":
            for worker, row in state["workers"].items():
                if row["phase"] == "running":
                    age = state["time"] - row["updated"]
                    print(
                        worker,
                        f"last progress {age:.1f}s ago",
                        *row.get("stack", [])[:3],
                    )


def main():
    """Inspect snapshots without importing the application."""
    if sys.argv[1:2] == ["audit"]:
        return precision_audit.main(sys.argv[2:])
    if sys.argv[1:2] == ["check"]:
        return checks.main(sys.argv[2:])
    parser = argparse.ArgumentParser(
        epilog="Use gateburner audit --help or gateburner check --help for development gates."
    )
    parser.add_argument(
        "command", choices=["status", "stack", "workers", "memory", "explain"]
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("pid", type=str, nargs="?")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if (args.directory / "job.json").exists():
        return inspect_job(args, parser)
    state = json.loads((args.directory / "status.json").read_text())
    if not state:
        parser.error("waiting for first sample")
    if args.command == "stack":
        if state["finished"] or args.pid not in state["workers"]:
            parser.error("expected an active worker PID")
        dump(args.directory, state["workers"][args.pid])
    elif args.json:
        print(json.dumps(state))
    else:
        show(state, args.command)
    return None


if __name__ == "__main__":
    main()
