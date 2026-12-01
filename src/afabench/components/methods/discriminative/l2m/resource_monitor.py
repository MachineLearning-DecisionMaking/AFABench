"""
Approximate GPU and CPU usage of a long fit, for its log lines.

`ResourceMonitor` samples, in a daemon thread every `period` seconds:

- GPU utilization of the fit's CUDA device, through `torch.cuda.utilization`
  (NVML via `pynvml`) where that works, else one `nvidia-smi` query per
  sample;
- CPU time of this process and of its children (the task worker
  processes), as a percentage of the CPUs the process may run on.

`interval_summary` returns the means since the previous call, and the peak
memory torch allocated on the device, whose counter it then resets. A
source that is not available, such as the GPU on a CPU-only machine or
`psutil`, leaves its field out instead of failing. Sampling costs one
`nvidia-smi` call and one process-table walk every `period` seconds.
"""

import contextlib
import logging
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from types import ModuleType, TracebackType
from typing import Self

import torch

log = logging.getLogger(__name__)

DEFAULT_PERIOD_SECONDS = 5.0
_NVIDIA_SMI_TIMEOUT_SECONDS = 10.0
_BYTES_PER_GB = 1e9

type Reading = Callable[[], float | None]


def allocated_cpus() -> int:
    """CPUs this process may run on: its affinity, else Slurm's, else all."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm is not None and slurm.isdigit():
        return int(slurm)
    return os.cpu_count() or 1


def _torch_gpu_utilization(device: torch.device) -> Reading | None:
    try:
        torch.cuda.utilization(device)
    except Exception:  # noqa: BLE001 (pynvml missing or NVML failing)
        return None
    return lambda: float(torch.cuda.utilization(device))


def _nvidia_smi_gpu_utilization(device: torch.device) -> Reading | None:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        uuid = str(torch.cuda.get_device_properties(device).uuid)
    except Exception:  # noqa: BLE001 (no uuid on this torch or device)
        return None
    gpu = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    command = [
        executable,
        f"--id={gpu}",
        "--query-gpu=utilization.gpu",
        "--format=csv,noheader,nounits",
    ]

    def read() -> float | None:
        try:
            output = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=_NVIDIA_SMI_TIMEOUT_SECONDS,
                check=True,
            ).stdout
            return float(output.strip().splitlines()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None

    return read if read() is not None else None


def gpu_utilization_reader(device: torch.device) -> Reading | None:
    """Return a reader of the device's utilization in percent, or None."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return _torch_gpu_utilization(device) or _nvidia_smi_gpu_utilization(
        device
    )


class _ProcessTreeCpu:
    """CPU seconds of this process and its children between two samples."""

    def __init__(self) -> None:
        import psutil  # noqa: PLC0415 (optional; a dependency of wandb)

        self._psutil: ModuleType = psutil
        self._process: psutil.Process = psutil.Process()
        self._last: dict[int, float] = self._cpu_seconds()

    def _cpu_seconds(self) -> dict[int, float]:
        seconds: dict[int, float] = {}
        processes = [self._process]
        with contextlib.suppress(self._psutil.Error):
            processes += self._process.children(recursive=True)
        for process in processes:
            try:
                times = process.cpu_times()
            except self._psutil.Error:
                continue
            seconds[process.pid] = times.user + times.system
        return seconds

    def delta(self) -> float:
        """CPU seconds used since the previous call."""
        current = self._cpu_seconds()
        # A process new since the last sample counts from its start; one
        # that ended in between loses its last few seconds.
        used = sum(
            max(0.0, seconds - self._last.get(pid, 0.0))
            for pid, seconds in current.items()
        )
        self._last = current
        return used


def _process_tree_cpu() -> _ProcessTreeCpu | None:
    try:
        return _ProcessTreeCpu()
    except ImportError:
        log.info("psutil is not installed: the fit logs no cpu_util")
        return None


class ResourceMonitor:
    """Background sampler of GPU and CPU usage; see the module docstring."""

    def __init__(
        self, device: torch.device, *, period: float = DEFAULT_PERIOD_SECONDS
    ) -> None:
        self.device: torch.device = device
        self.period: float = period
        self.n_cpus: int = allocated_cpus()
        self.cuda: bool = device.type == "cuda" and torch.cuda.is_available()
        self._gpu: Reading | None = gpu_utilization_reader(device)
        self._cpu: _ProcessTreeCpu | None = _process_tree_cpu()
        self._lock: threading.Lock = threading.Lock()
        self._gpu_samples: list[float] = []
        self._cpu_samples: list[float] = []
        self._stop: threading.Event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_time: float = time.monotonic()

    def describe(self) -> str:
        """Describe the allocation, for a log line at the start of the fit."""
        if not self.cuda:
            gpu = "no GPU"
        else:
            properties = torch.cuda.get_device_properties(self.device)
            gpu = (
                f"GPU {properties.name} "
                f"({properties.total_memory / _BYTES_PER_GB:.1f} GB)"
            )
        sampled = [
            name
            for name, reading in (
                ("gpu_util", self._gpu),
                ("cpu_util", self._cpu),
            )
            if reading is not None
        ]
        return (
            f"{self.n_cpus} CPUs allocated, {gpu}, sampling "
            f"{', '.join(sampled) or 'nothing'} every {self.period:g} s"
        )

    def start(self) -> None:
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        if self._gpu is None and self._cpu is None:
            return
        self._last_time = time.monotonic()
        if self._cpu is not None:
            self._cpu.delta()  # the baseline of the first interval
        self._thread = threading.Thread(
            target=self._run, name="l2m-resource-monitor", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2 * _NVIDIA_SMI_TIMEOUT_SECONDS)
            self._thread = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()

    def sample(self) -> None:
        """Take one sample; the thread calls it every `period` seconds."""
        gpu = self._gpu() if self._gpu is not None else None
        cpu = None
        if self._cpu is not None:
            now = time.monotonic()
            elapsed = now - self._last_time
            self._last_time = now
            used = self._cpu.delta()
            if elapsed > 0:
                cpu = 100.0 * used / (elapsed * self.n_cpus)
        with self._lock:
            if gpu is not None:
                self._gpu_samples.append(gpu)
            if cpu is not None:
                self._cpu_samples.append(cpu)

    def _run(self) -> None:
        while not self._stop.wait(self.period):
            self.sample()

    def interval_summary(self) -> dict[str, float]:
        """Means since the previous call and peak GPU memory; then reset."""
        with self._lock:
            gpu, self._gpu_samples = self._gpu_samples, []
            cpu, self._cpu_samples = self._cpu_samples, []
        summary: dict[str, float] = {}
        if gpu:
            summary["gpu_util"] = sum(gpu) / len(gpu)
        if self.cuda:
            summary["gpu_mem_gb"] = (
                torch.cuda.max_memory_allocated(self.device) / _BYTES_PER_GB
            )
            torch.cuda.reset_peak_memory_stats(self.device)
        if cpu:
            summary["cpu_util"] = sum(cpu) / len(cpu)
        return summary
