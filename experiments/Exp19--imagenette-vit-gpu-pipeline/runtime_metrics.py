"""Dependency-free NVIDIA utilization sampler used by the paid-run gate."""
from __future__ import annotations

import math
import subprocess
import threading


class GpuMonitor:
    def __init__(self, interval_seconds: float = 0.5):
        self.interval_seconds = interval_seconds
        self.samples: list[tuple[float, float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        while not self._stop.is_set():
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
                     "--format=csv,noheader,nounits"], check=True, capture_output=True,
                    text=True, timeout=5,
                )
                self.samples.append(tuple(float(v.strip()) for v in result.stdout.splitlines()[0].split(",")))
            except (FileNotFoundError, IndexError, subprocess.SubprocessError, ValueError):
                pass
            self._stop.wait(self.interval_seconds)

    def stop(self) -> dict[str, float | int | bool]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=6)
        if not self.samples:
            return {"gpu_util_mean": math.nan, "gpu_util_peak": math.nan,
                    "gpu_memory_peak_mb": math.nan, "gpu_power_mean_w": math.nan,
                    "gpu_samples": 0, "utilization_pass": False}
        util, memory, power = zip(*self.samples, strict=True)
        mean = sum(util) / len(util)
        return {"gpu_util_mean": mean, "gpu_util_peak": max(util),
                "gpu_memory_peak_mb": max(memory), "gpu_power_mean_w": sum(power) / len(power),
                "gpu_samples": len(self.samples), "utilization_pass": mean >= 40.0}
