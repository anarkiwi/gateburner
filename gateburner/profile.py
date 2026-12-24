"""Parent-side sampling of process pools on Linux."""

import json
import os
import socket
import sys
import threading
import time
import warnings
from logging import getLogger
from logging.handlers import RotatingFileHandler
from pathlib import Path

import psutil

from .gpu import Devices

_PAGE = os.sysconf("SC_PAGE_SIZE")


def activity(row, now):
    """Summarize a worker from the first task, excluding initializer time."""
    if "first_task" not in row:
        return
    if row.get("status") in {"exited", "NoSuchProcess"}:
        now = max(row.get("sampled", 0), row.get("ended", 0), row["started"])
    busy = row["served_s"]
    if row["phase"] == "running":
        busy += max(0, now - row["started"])
    elapsed = max(0, now - row["first_task"])
    row["busy_s"] = busy
    row["idle_s"] = max(0, elapsed - busy)


def memory(root=Path("/sys/fs/cgroup")):
    """Read visible cgroup v2 counters, which may include unrelated jobs."""
    try:
        events = (root / "memory.events").read_text(encoding="ascii").split()
        stat = (root / "memory.stat").read_text(encoding="ascii").split()
        limit = (root / "memory.max").read_text(encoding="ascii").strip()
        return dict(
            current=int((root / "memory.current").read_text(encoding="ascii")),
            limit=None if limit == "max" else int(limit),
            reclaimable=int(stat[stat.index("inactive_file") + 1]),
            oom_kill=int(events[events.index("oom_kill") + 1]),
        )
    except (OSError, ValueError, IndexError):
        return {}


def resident(pid="self"):
    """RSS in bytes, or zero after exit."""
    try:
        with open(f"/proc/{pid}/statm", encoding="ascii") as stream:
            return int(stream.read().split()[1]) * _PAGE
    except (OSError, IndexError):
        return 0


def high_water():
    """Peak RSS since the last reset. Unlike ru_maxrss it excludes the spawning parent."""
    with open("/proc/self/status", encoding="ascii", errors="replace") as stream:
        for line in stream:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return 0


def update_cpu(row, now, used):
    """Account CPU seconds between successive samples of one worker."""
    if "sampled" in row and now > row["sampled"]:
        row["cpu_pct"] = round(100 * (used - row["cpu"]) / (now - row["sampled"]), 1)
    row.update(sampled=now, cpu=used)


def sample_threads(owner, rows, now):
    """Report CPU per thread and capture Python call sites without retaining frames."""
    usage = {item.id: item.user_time + item.system_time for item in owner.threads()}
    frames = sys._current_frames()  # pylint: disable=protected-access
    for tid, row in rows.items():
        frame = frames.get(row["ident"])
        if tid not in usage or frame is None:
            row["status"] = "exited"
            continue
        update_cpu(row, now, usage[tid])
        row["status"] = "active"
        stack = []
        while frame is not None:
            code = frame.f_code
            stack.append(f"{code.co_filename}:{frame.f_lineno} {code.co_name}")
            frame = frame.f_back
        row["stack"] = stack


def sample(row, now):
    """Retain the last known work and peak even after an abrupt exit."""
    try:
        process = psutil.Process(row["pid"])
        if process.create_time() != row["born"] or not process.is_running():
            raise psutil.NoSuchProcess(process.pid)
        with process.oneshot():
            row["status"] = process.status()
            if row["status"] == psutil.STATUS_ZOMBIE:
                raise psutil.NoSuchProcess(process.pid)
            cpu = process.cpu_times()
            used = cpu.user + cpu.system
            update_cpu(row, now, used)
            row["rss"] = process.memory_info().rss
            row["peak"] = max(row.get("peak", 0), row["rss"])
        row["children"] = {}
    except psutil.Error as exc:
        row["status"] = type(exc).__name__


def descendants(owner, rows):
    """Associate decoder and other helper costs in one process-tree scan."""
    if not rows:
        return
    parents = {}
    for process in owner.children(recursive=True):
        try:
            parents[process.pid] = (process.ppid(), process)
        except psutil.Error:
            continue
    for pid, (parent, process) in parents.items():
        if pid in rows:
            continue
        seen = set()
        while parent in parents and parent not in rows and parent not in seen:
            seen.add(parent)
            parent = parents[parent][0]
        if parent in rows and "children" in rows[parent]:
            try:
                rows[parent]["children"][pid] = [
                    process.name(),
                    process.memory_info().rss,
                ]
            except psutil.Error:
                continue


def unavailable(directory, error):
    """Report lost diagnostics without failing the job. Python shows each message once."""
    warnings.warn(f"cannot write profile {directory}: {error}", RuntimeWarning, 2)


class Profile:
    """Drain task events independently of futures and sample on a fixed cadence."""

    def __init__(self, directory, interval):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "status.json"
        with self.path.open("x", encoding="utf8") as stream:
            stream.write("{}")
        self.interval = interval
        self.initial = memory()
        self.devices = Devices()
        self.rows = {}
        self.owner = psutil.Process()
        self.state = dict(submitted=0, completed=0, failed=0, workers=self.rows)
        self.reader, self.writer = socket.socketpair(type=socket.SOCK_SEQPACKET)
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def event(self, message):
        """Apply one atomic worker message."""
        pid = message.pop("pid")
        row = self.rows.setdefault(message.get("tid", pid), {"pid": pid})
        if message.get("high_water", 0) > row.get("high_water", 0):
            row["peak_task"] = row.get("label")
        if message.get("phase") == "running":
            row.setdefault("first_task", message["started"])
            row.setdefault("served_s", 0.0)
        row.update(message)
        if message.get("phase") in ("done", "failed"):
            row["served_s"] += max(0, row["ended"] - row["started"])
            self.state["completed"] += 1
            if message["phase"] == "failed":
                self.state["failed"] += 1
                self.state["last_error"] = {"pid": pid, **message}

    def publish(self, history, finished):
        """Atomically replace the snapshot and retain a bounded history."""
        now = time.time()
        if self.rows and "tid" in next(iter(self.rows.values())):
            sample_threads(self.owner, self.rows, now)
        else:
            for row in self.rows.values():
                sample(row, now)
            descendants(self.owner, self.rows)
        for row in self.rows.values():
            activity(row, now)
        group = memory()
        if group and self.initial:
            group["kills_since_start"] = group["oom_kill"] - self.initial["oom_kill"]
        self.state.update(
            time=now,
            finished=finished,
            cgroup=group,
            coordinator={"pid": self.owner.pid, "rss": self.owner.memory_info().rss},
            gpu=self.devices.snapshot(),
        )
        data = json.dumps(self.state)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(data, encoding="utf8")
        temp.replace(self.path)
        history.emit(getLogger().makeRecord("profile", 20, "", 0, data, (), None))

    def attempt(self, history, finished):
        """Keep draining worker events when the profile directory is unavailable."""
        try:
            self.publish(history, finished)
        except OSError as error:
            unavailable(self.directory, error)

    def run(self):
        """Keep sampling even with no worker events."""
        history = RotatingFileHandler(
            self.directory / "samples.jsonl",
            maxBytes=4 << 20,
            backupCount=1,
            delay=True,
        )
        deadline = 0
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.attempt(history, False)
                    deadline = time.monotonic() + self.interval
                    continue
                self.reader.settimeout(remaining)
                try:
                    data = self.reader.recv(65536)
                except TimeoutError:
                    continue
                if not data:
                    self.attempt(history, True)
                    return
                self.event(json.loads(data))
        finally:
            self.reader.close()
            history.close()
            self.devices.close()

    def close(self, wait=True):
        """Drain worker messages before publishing final status."""
        self.writer.close()
        if wait:
            self.thread.join()
