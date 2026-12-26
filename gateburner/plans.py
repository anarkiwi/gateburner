"""FFT plan caches and the device tables Torch's allocator does not see."""

from threading import Lock

LIMIT = 64
_STOCK = 4096


class Plans:
    """Bound Torch's plan cache for a device and measure plans as they are made."""

    lock = Lock()
    seen: set = set()
    epoch = 0

    def __init__(self, torch, limit=None):
        self.cuda = torch.cuda
        self.cache = torch.backends.cuda.cufft_plan_cache[torch.cuda.current_device()]
        if limit is None and self.cache.max_size == _STOCK:
            limit = LIMIT
        if limit is not None and limit != self.cache.max_size:
            self.cache.max_size = limit
        self.born = self.epoch
        self.held = 0

    @property
    def nbytes(self):
        """Device bytes outside the allocator taken by plans this context made."""
        return self.held if self.born == self.epoch else 0

    def _outside(self):
        while True:
            reserved = self.cuda.memory_reserved()
            free, total = self.cuda.mem_get_info()
            if reserved == self.cuda.memory_reserved():
                return total - free - reserved

    def track(self, key, call):
        """Run a transform, metering the device only when its shape is new."""
        if key in self.seen:
            return call()
        with self.lock:
            before = self._outside()
            result = call()
            self.held = max(0, self.nbytes + self._outside() - before)
            self.born = self.epoch
            self.seen.add(key)
        return result

    def clear(self):
        """Drop every cached plan on the device."""
        with self.lock:
            self.cache.clear()
            self.seen.clear()
            Plans.epoch += 1
