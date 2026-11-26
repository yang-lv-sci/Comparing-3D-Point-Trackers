"""Single-device full-pipeline cost: includes geometry child processes, no global settings."""
import os
import re
import threading
import time


def measure_inference(predict,*,synchronize,device_memory,baseline,allocator_peak,clock=time.perf_counter,interval=.01):
    used=[int(device_memory())];stop=threading.Event();errors=[]
    def sample():
        while not stop.wait(interval):
            try:used.append(int(device_memory()))
            except Exception as error:errors.append(error);return
    synchronize();thread=threading.Thread(target=sample,daemon=True);thread.start()
    start=clock()
    try:
        result=predict();synchronize();seconds=clock()-start
        used.append(int(device_memory()))
    finally:stop.set();thread.join()
    if errors:raise RuntimeError('GPU device memory sampling failed') from errors[0]
    peak=max(used)
    return result,{'seconds_per_video':float(seconds),'peak_vram_bytes':max(0,peak-int(baseline)),
        'peak_device_used_bytes':peak,'preload_background_bytes':int(baseline),'peak_allocated_bytes':int(allocator_peak()),
        'memory_scope':'sampled device-used peak minus pre-model-load baseline; includes geometry child processes and any concurrent device activity',
        'memory_sample_interval_seconds':interval,'timing_scope':'full adapter.predict; excludes input decode, first parent model load and output serialization'}


def _gpu_uuid(value):
    if isinstance(value, bytes):
        value = value.decode('ascii')
    match = re.fullmatch(r'(?:GPU-)?([a-f\d]{8}(?:-[a-f\d]{4}){3}-[a-f\d]{12})', str(value), re.IGNORECASE)
    return 'GPU-' + match.group(1).lower() if match else None


def _cuda_gpu_identity(device):
    match = re.fullmatch(r'cuda(?::(\d+))?', str(device))
    if not match:
        raise ValueError('device cost measurement requires a CUDA device')
    ordinal = int(match[1]) if match[1] is not None else None
    mask = os.environ.get('CUDA_VISIBLE_DEVICES','')
    # Preserve the pre-model-load baseline without initializing CUDA when the
    # process is isolated by one physical UUID. An integer mask is not an NVML index.
    isolated = _gpu_uuid(mask) if mask.startswith('GPU-') else None
    if isolated is not None and ordinal in (0,None):
        ordinal, uid = 0, isolated
    else:
        import torch

        ordinal = torch.cuda.current_device() if ordinal is None else ordinal
        uid = _gpu_uuid(getattr(torch.cuda.get_device_properties(ordinal),'uuid',None))
        if uid is None:
            raise RuntimeError('Cannot verify CUDA device UUID; use one GPU UUID in CUDA_VISIBLE_DEVICES')
    expected = os.environ.get('FLOW_LABELING_GPU_UUID')
    if expected is not None and _gpu_uuid(expected) != uid:
        raise RuntimeError('CUDA device UUID differs from the assigned GPU')
    return f'cuda:{ordinal}', uid


class DeviceMeter:
    def __init__(self, device='cuda'):
        import pynvml

        self.device, self.uuid = _cuda_gpu_identity(device)
        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByUUID(self.uuid)
        if _gpu_uuid(pynvml.nvmlDeviceGetUUID(self.handle)) != self.uuid:
            raise RuntimeError('NVML handle did not resolve to the assigned CUDA device UUID')
        self.baseline = self.read()

    def read(self):return int(self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)

    def measure(self,predict):
        import torch

        torch.cuda.reset_peak_memory_stats(self.device)
        prediction, cost = measure_inference(predict,synchronize=lambda:torch.cuda.synchronize(self.device),
            device_memory=self.read, baseline=self.baseline,
            allocator_peak=lambda:torch.cuda.max_memory_allocated(self.device))
        cost['gpu_uuid']=self.uuid
        return prediction,cost
