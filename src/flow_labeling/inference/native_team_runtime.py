"""Cooperative UUID leases and synchronized measurement in one isolated worker."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import os
import stat
import threading
import time

from .adapters.base import Blocked
from .inference_cost import _gpu_uuid


@contextmanager
def native_leases(runtime_root, uuids):
    import fcntl

    root = Path(runtime_root) / 'gpu-leases'
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for uuid in sorted(uuids):
            fd = os.open(root / (uuid + '.lock'), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
            lock = stack.enter_context(os.fdopen(fd, 'r+b'))
            if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
                raise ValueError(f'GPU {uuid} lock must be a regular file')
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise Blocked('device_busy', f'GPU {uuid} is leased by another worker in this runtime') from error
        yield tuple(enumerate(uuids, start=1))


class TeamMeter:
    """Measure actual per-device and simultaneous team peaks above the preload baseline."""

    def __init__(self, leases, *, policy, min_free_mib=None):
        import pynvml as nvml
        from .full_context_heads import cuda_devices_for_leases

        self.nvml = nvml
        self.leases = leases
        nvml.nvmlInit()
        self.handles = [nvml.nvmlDeviceGetHandleByUUID(uuid) for _, uuid in leases]
        memories = []
        for handle, (_, uuid) in zip(self.handles, leases):
            if _gpu_uuid(nvml.nvmlDeviceGetUUID(handle)) != uuid:
                raise ValueError('NVML device UUID does not match the native lease')
            info = nvml.nvmlDeviceGetMemoryInfo(handle)
            if min_free_mib is not None and int(info.free) < min_free_mib * 2**20:
                raise Blocked('gpu_headroom_changed', f'GPU {uuid} has {int(info.free)//2**20} MiB free; requires {min_free_mib} MiB')
            memories.append(info)
        self.devices = cuda_devices_for_leases(leases, policy=policy)
        self.initial = tuple(int(info.used) for info in memories)
        self.totals = tuple(int(info.total) for info in memories)
        self.cold_free = tuple(int(info.free) for info in memories)

    def measure(self, predict):
        import torch

        interval = .01
        stop = threading.Event()
        errors = []
        peak = list(self.initial)
        team_peak = 0

        def sample():
            nonlocal team_peak
            used = tuple(int(self.nvml.nvmlDeviceGetMemoryInfo(h).used) for h in self.handles)
            for i, (u, total) in enumerate(zip(used, self.totals)):
                if not 0 <= u <= total:
                    raise ValueError('invalid sampled device memory')
                peak[i] = max(peak[i], u)
            team_peak = max(team_peak, sum(max(0, u-b) for u,b in zip(used, self.initial)))

        def watch():
            while not stop.wait(interval):
                try:
                    sample()
                except Exception as error:
                    errors.append(error)
                    return

        for device in self.devices:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        before = [int(torch.cuda.memory_allocated(device)) for device in self.devices]
        sample()
        sampler = threading.Thread(target=watch, daemon=True)
        sampler.start()
        start = time.perf_counter()
        try:
            prediction = predict()
            for device in self.devices:
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
        finally:
            stop.set()
            sampler.join()
        if errors:
            raise RuntimeError('could not sample the full native CUDA team') from errors[0]
        sample()

        pid = os.getpid()
        peaks = {}
        for i, ((slot, uuid), handle, device) in enumerate(zip(self.leases, self.handles, self.devices)):
            allocated = int(torch.cuda.max_memory_allocated(device))
            if allocated <= before[i] or not any(p.pid == pid for p in self.nvml.nvmlDeviceGetComputeRunningProcesses(handle)):
                raise RuntimeError(f'GPU {uuid} did not record native prediction work by this worker')
            peaks[uuid] = dict(team_slot=slot, preload_background_bytes=self.initial[i],
                               preload_free_bytes=self.cold_free[i], peak_device_used_bytes=peak[i],
                               peak_vram_bytes=peak[i]-self.initial[i], total_bytes=self.totals[i],
                               peak_margin_bytes=self.totals[i]-peak[i], torch_peak_allocated_bytes=allocated)
        highest = max(peaks, key=lambda u: peaks[u]['peak_vram_bytes'])
        largest = peaks[highest]
        return prediction, dict(seconds_per_video=elapsed, peak_vram_bytes=largest['peak_vram_bytes'],
            peak_device_used_bytes=largest['peak_device_used_bytes'], preload_background_bytes=largest['preload_background_bytes'],
            peak_allocated_bytes=max(v['torch_peak_allocated_bytes'] for v in peaks.values()),
            peak_margin_bytes=min(v['peak_margin_bytes'] for v in peaks.values()),
            gpu_uuid=self.leases[0][1], peak_device_uuid=highest, peak_by_uuid=peaks, team_peak_vram_bytes=team_peak,
            memory_sample_interval_seconds=interval, worker_compute_pid=pid,
            memory_scope='maximum single-UUID sampled device-used increment above preload; team peak is concurrent',
            timing_scope='complete adapter.predict synchronized across the team; excludes load, input decode and serialization')
