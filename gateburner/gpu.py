"""Optional driver telemetry without creating a CUDA context."""

from importlib import import_module


class Devices:
    """Hold one NVML reference per profiler, if available."""

    def __init__(self):
        self.api = None
        try:
            api = import_module("pynvml")
        except ImportError:
            return
        try:
            api.nvmlInit()
            self.api = api
        except api.NVMLError:
            pass

    def snapshot(self):
        """Report global VRAM and driver-visible compute allocations by PID."""
        api = self.api
        if api is None:
            return []
        cards = []
        try:
            for index in range(api.nvmlDeviceGetCount()):
                device = api.nvmlDeviceGetHandleByIndex(index)
                info = api.nvmlDeviceGetMemoryInfo(device)
                allocations = api.nvmlDeviceGetComputeRunningProcesses(device)
                cards.append(
                    dict(
                        index=index,
                        used=info.used,
                        total=info.total,
                        compute_bytes={p.pid: p.usedGpuMemory for p in allocations},
                    )
                )
        except api.NVMLError as exc:
            cards.append(dict(error=str(exc)))
        return cards

    def close(self):
        """Release this profiler's driver reference."""
        if self.api:
            self.api.nvmlShutdown()
