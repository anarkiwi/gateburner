"""Compare one combined stage with host, coalesced device and host stages.

Each job makes Python decisions, asks for a varying number of matched filter
transforms and makes further decisions about their results. Run it with
``python -m examples.coalesced --device cuda``.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from importlib import import_module
import json
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from time import monotonic

import numpy as np

import gateburner as gb
from gateburner.gpu import Devices

SIZES = gb.Sizes.octaves(1024, 16384)


@dataclass(frozen=True)
class Load:
    """Work per job."""

    requests: int = 16
    templates: int = 32
    steps: int = 20000


def think(steps, state):
    """Interpreter-bound decisions that hold the GIL."""
    for _ in range(steps):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
    return state


def decide(seed, load):
    """Choose which windows of which signals to transform."""
    state = think(load.steps, seed)
    rng = np.random.default_rng(seed)
    waves = []
    for _ in range(state % (2 * load.requests + 1)):
        length = int(rng.integers(500, SIZES.values[-1]))
        wave = rng.standard_normal((length, 2), dtype=np.float32)
        waves.append(wave.view(np.complex64)[:, 0])
    return {"seed": seed, "waves": waves}


def bank(size, templates, ctx):
    """Unit-magnitude quadratic phase responses, cached per context and size."""
    cache = ctx.__dict__.setdefault("banks", {})
    if size not in cache:
        ramp = np.arange(size, dtype=np.float32) / size
        rates = np.arange(1, templates + 1, dtype=np.float32)[:, None]
        cache[size] = ctx.asarray(np.exp(1j * np.pi * rates * ramp * ramp))
    return cache[size]


def correlate(waves, ctx, templates):
    """Return each wave's peak power per template and its first filtered output."""
    bins = ctx.fft.transform("fft", ctx.collate(waves, SIZES))
    lags = ctx.fft.transform(
        "ifft", bins[:, None] * bank(bins.shape[-1], templates, ctx)
    )
    powers = (lags.real**2 + lags.imag**2).max(-1)
    powers = getattr(powers, "values", powers)
    peaks = ctx.split(powers, len(waves))
    return list(zip(peaks, ctx.split(lags[:, 0], [len(w) for w in waves])))


def conclude(job, load):
    """Reduce the transforms to a compact record."""
    think(load.steps, job["seed"])
    rows = [
        (int(np.argmax(peaks)), float(np.max(peaks)), float(np.vdot(out, out).real))
        for peaks, out in job["results"]
    ]
    return job["seed"], rows


def combined(seed, ctx, load):
    """All three phases in one device stage, batching what a single job offers."""
    job = decide(seed, load)
    groups = defaultdict(list)
    for position, wave in enumerate(job["waves"]):
        groups[SIZES.key(wave)].append(position)
    job["results"] = [None] * len(job["waves"])
    for positions in groups.values():
        answers = correlate([job["waves"][i] for i in positions], ctx, load.templates)
        for position, answer in zip(positions, answers):
            job["results"][position] = answer
    return conclude(job, load)


def scratch(templates, waves):
    """Bins, products, lags and powers for one padded batch, with FFT work area."""
    return 5 * templates * sum(map(SIZES.nbytes, waves))


def together(load, device, threads):
    """The combined pipeline."""
    return [
        gb.Stage(
            partial(combined, load=load),
            device=device,
            backend="torch" if device == "cuda" else "array",
            executor="thread",
            context=True,
            concurrency=threads,
            strict=False,
        )
    ]


def apart(load, device, limit, wait):
    """The host, device, host pipeline."""
    policy = gb.Coalesce(
        limit,
        key=SIZES.key,
        nbytes=SIZES.nbytes,
        max_wait=wait,
        requests=itemgetter("waves"),
        combine=lambda job, results: {"seed": job["seed"], "results": results},
    )
    merged = gb.Stage(
        partial(correlate, templates=load.templates),
        device=device,
        backend="torch" if device == "cuda" else "array",
        executor="thread",
        context=True,
        workspace=partial(scratch, load.templates),
        coalesce=policy,
    )
    return [partial(decide, load=load), merged, partial(conclude, load=load)]


class Gauge:
    """Sample device activity and memory until closed."""

    def __init__(self, interval=0.05):
        self.devices = Devices()
        self.rows = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, args=(interval,))
        self.thread.start()

    def watch(self, interval):
        """Record the first card."""
        while not self.stop.wait(interval):
            card = next(iter(self.devices.snapshot()), {})
            self.rows.append((monotonic(), card.get("gpu_pct"), card.get("used", 0)))

    def close(self):
        """Finish sampling."""
        self.stop.set()
        self.thread.join()
        self.devices.close()

    def report(self, start, end):
        """Mean utilisation in an interval and peak memory of the whole run."""
        busy = [
            pct
            for when, pct, _ in self.rows
            if start <= when <= end and pct is not None
        ]
        return dict(
            gpu_pct=float(np.mean(busy)) if busy else None,
            device_mib=max((used for *_, used in self.rows), default=0) >> 20,
        )


def device_state(device, reset=False):
    """Cached plans and peak allocated memory, or start both afresh."""
    if device != "cuda":
        return {}
    torch = import_module("torch")
    cache = torch.backends.cuda.cufft_plan_cache[0]
    if reset:
        cache.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return dict(plans=cache.size, allocated_mib=torch.cuda.max_memory_allocated() >> 20)


def measure(jobs, stages, workers, directory, device):
    """Run one pipeline and time it between its first and last results."""
    device_state(device, reset=True)
    results = {}
    gauge = Gauge()
    start = first = last = monotonic()
    try:
        for seed, rows in gb.run(
            range(jobs), *stages, workers=workers, profile_dir=directory
        ):
            if not results:
                first = monotonic()
            results[seed] = rows
            last = monotonic()
    finally:
        gauge.close()
    requests = sum(map(len, results.values()))
    report = dict(
        wall_s=monotonic() - start,
        jobs_per_s=(jobs - 1) / (last - first),
        requests_per_s=requests / (last - first),
        **gauge.report(first, last),
        **device_state(device),
    )
    stages = json.loads((directory / "job.json").read_text(encoding="utf8"))["stages"]
    report["coalesce"] = next((r["coalesce"] for r in stages if "coalesce" in r), None)
    return results, report


def agree(left, right, tolerance=1e-4):
    """Whether two runs chose the same templates with equal powers."""
    if left.keys() != right.keys():
        return False
    for seed, rows in left.items():
        ours = np.array(rows, dtype=np.float64).reshape(-1, 3)
        theirs = np.array(right[seed], dtype=np.float64).reshape(-1, 3)
        if ours.shape != theirs.shape:
            return False
        if not np.allclose(ours[:, 1:], theirs[:, 1:], rtol=tolerance, atol=0):
            return False
    return True


def main(argv=None):
    """Print one JSON record per pipeline and fail when their results differ."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--jobs", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=gb.capacity())
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--limit", type=int, default=16 << 20)
    parser.add_argument("--wait", type=float, default=0.02)
    for name, value in vars(Load()).items():
        parser.add_argument(f"--{name}", type=int, default=value)
    args = parser.parse_args(argv)
    load = Load(args.requests, args.templates, args.steps)
    runs = {f"combined x{n}": together(load, args.device, n) for n in args.threads}
    runs["coalesced"] = apart(load, args.device, args.limit, args.wait)
    reference = None
    with TemporaryDirectory() as root:
        for position, (name, stages) in enumerate(runs.items()):
            directory = Path(root, str(position))
            results, report = measure(
                args.jobs, stages, args.workers, directory, args.device
            )
            reference = reference or results
            if not agree(reference, results):
                raise SystemExit(f"{name} differs from the first pipeline")
            print(json.dumps(dict(name=name, **report)))


if __name__ == "__main__":
    main()
