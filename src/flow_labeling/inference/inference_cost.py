"""Single-device full-pipeline cost: includes geometry child processes, no global settings."""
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


class DeviceMeter:
    def __init__(self):
        import pynvml
        self.nvml=pynvml;pynvml.nvmlInit();self.handle=pynvml.nvmlDeviceGetHandleByIndex(0)
        self.baseline=int(pynvml.nvmlDeviceGetMemoryInfo(self.handle).used)

    def read(self):return int(self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)

    def measure(self,predict):
        import torch
        torch.cuda.reset_peak_memory_stats()
        return measure_inference(predict,synchronize=torch.cuda.synchronize,device_memory=self.read,
            baseline=self.baseline,allocator_peak=torch.cuda.max_memory_allocated)
