"""Choose a complete compute path from measured workload costs."""

from bisect import bisect_left
from collections import defaultdict
from math import isfinite
from statistics import median


class Placement:
    """Interpolate median CPU and CUDA end-to-end times on a measured size grid."""

    def __init__(self, weight, samples):
        groups = defaultdict(list)
        for size, cpu, cuda in samples:
            if any(not isfinite(x) or x < 0 for x in (size, cpu, cuda)):
                raise ValueError("invalid workload sample")
            groups[size].append((cpu, cuda))
        if not groups:
            raise ValueError("missing workload samples")
        self.weight = weight
        self.sizes = sorted(groups)
        self.delta = []
        for size in self.sizes:
            cpu, cuda = zip(*groups[size])
            self.delta.append(median(cpu) - median(cuda))

    def __call__(self, item):
        size = self.weight(item)
        if not isfinite(size) or size < 0:
            raise ValueError("invalid workload weight")
        i = bisect_left(self.sizes, size)
        if i == 0 or i == len(self.sizes):
            diff = self.delta[0 if not i else -1]
        else:
            fraction = (size - self.sizes[i - 1]) / (self.sizes[i] - self.sizes[i - 1])
            diff = self.delta[i - 1] * (1 - fraction) + self.delta[i] * fraction
        return "cuda" if diff > 0 else "cpu"


class Routes:
    """Physical queue indices for each logical stage along either route."""

    def __init__(self, placement):
        self.placement = placement
        self.cpu = []
        self.cuda = []

    def add(self, i, alternate):
        """An optional CPU alternative follows the device queue."""
        self.cuda.append(i)
        self.cpu.append(i + int(alternate))

    @property
    def mixed(self):
        """A GPU-capable run with CPU alternatives."""
        return self.cpu != self.cuda

    def choose(self, item):
        """Return the queue path in execution order."""
        if self.mixed:
            device = self.placement(item)
            if device not in ("cpu", "cuda"):
                raise ValueError("placement must return cpu or cuda")
            if device == "cpu":
                return self.cpu
        return self.cuda
