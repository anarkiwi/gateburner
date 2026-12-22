"""Inspect a running or completed Gateburner job."""

import argparse
import json
import os
import signal
import time
from pathlib import Path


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
        return ("TID", row["tid"], *row.get("stack", [])[:1])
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
        print("GPU bytes", card)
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
            *resources(row),
        )
        if row.get("detail"):
            print("  ", row["detail"], f"{now-row['updated']:.1f}s ago")


def main():
    """Inspect snapshots without importing the application."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["status", "stack"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("pid", type=str, nargs="?")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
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
        report(state)


if __name__ == "__main__":
    main()
