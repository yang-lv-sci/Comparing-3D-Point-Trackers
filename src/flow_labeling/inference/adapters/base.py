"""Model worker utilities, with no heavy libraries imported at module import time."""
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import socket
import sys
import numpy as np
from ...contracts import Prediction


class Blocked(RuntimeError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


@contextmanager
def offline_guard():
    old_env = {key: os.environ.get(key) for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
    old_connect, old_connect_ex = socket.socket.connect, socket.socket.connect_ex
    def guarded(original):
        def denied(instance,*args,**kwargs):
            if instance.family==getattr(socket,'AF_UNIX',None):return original(instance,*args,**kwargs)
            raise RuntimeError('network connection forbidden during model inference; provide all local dependencies')
        return denied
    try:
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        socket.socket.connect = guarded(old_connect)
        socket.socket.connect_ex = guarded(old_connect_ex)
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex = old_connect, old_connect_ex
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@dataclass
class Context:
    source: Path
    resource_root: Path
    options: dict
    device: str = 'cuda'

    def prepare_imports(self):
        if not self.source.is_dir():
            raise Blocked('environment_missing', 'Official source checkout missing: '+str(self.source))
        sys.path[:0] = [str(self.source/'src'), str(self.source)]

    def weight(self, relative):
        path = self.resource_root/'weights'/relative
        if not path.exists():
            raise Blocked('missing_weights', 'Missing local weight/config: '+str(path))
        return path


@contextmanager
def child_python_offline():
    """Temporary PATH-local Python launcher; no durable startup hooks/settings."""
    import tempfile
    guard=Path(__file__).resolve().parents[1]/'offline_startup.py'
    old_path=os.environ.get('PATH','');old_flag=os.environ.get('FLOW_LABELING_OFFLINE')
    with tempfile.TemporaryDirectory(prefix='flow_labeling-offline-') as directory:
        launcher=Path(directory)/'python'
        launcher.write_text('#!'+sys.executable+'\nimport os,sys,runpy\n'
            +'os.environ["FLOW_LABELING_OFFLINE"]="1"\nrunpy.run_path('+repr(str(guard))+')\n'
            +'args=sys.argv[1:]\n'
            +'if args[0]=="-c":\n sys.argv=["-c",*args[2:]]\n exec(compile(args[1],"<string>","exec"),{"__name__":"__main__"})\n'
            +'elif args[0]=="-m":\n sys.argv=args[1:]\n runpy.run_module(args[1],run_name="__main__",alter_sys=True)\n'
            +'else:\n from pathlib import Path\n sys.argv=args\n sys.path[0]=str(Path(args[0]).resolve().parent)\n runpy.run_path(args[0],run_name="__main__")\n')
        launcher.chmod(0o700)
        (Path(directory)/'python3').symlink_to(launcher)
        os.environ['PATH']=directory+os.pathsep+old_path;os.environ['FLOW_LABELING_OFFLINE']='1'
        try:yield launcher
        finally:
            os.environ['PATH']=old_path
            if old_flag is None:os.environ.pop('FLOW_LABELING_OFFLINE',None)
            else:os.environ['FLOW_LABELING_OFFLINE']=old_flag


def apply_staged_checkpoint(model,state):
    """Keep the official remapping, but materialize meta parameters explicitly."""
    original=model.load_state_dict
    had_override='load_state_dict' in model.__dict__
    def assign_state(weights,*args,**kwargs):
        kwargs['assign']=True
        return original(weights,*args,**kwargs)
    model.load_state_dict=assign_state
    try:return model.load_pretrained_with_remap(state)
    finally:
        if had_override:model.load_state_dict=original
        else:del model.__dict__['load_state_dict']


def construct_empty(factory):
    """Only parameters are meta: CPU scalar/list setup and buffers stay valid."""
    from accelerate import init_empty_weights
    with init_empty_weights(include_buffers=False):
        return factory()


def load_local_safetensors(filename, device='cpu', backend=None):
    """Read sequentially instead of page-faulting a multi-GB mmap through WSL9P.

    Uses temporary host RAM, never changes tensors or copies weights to disk.
    """
    from safetensors.torch import load
    with Path(filename).open('rb') as handle:
        payload=handle.read()
    result=load(payload)
    if str(device)!='cpu':result={key:value.to(device) for key,value in result.items()}
    return result


@contextmanager
def sequential_safetensors():
    import safetensors.torch as safe
    original=safe.load_file
    safe.load_file=load_local_safetensors
    try:yield
    finally:safe.load_file=original


def cpu_numpy(value):
    return value.detach().float().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def parameters(*models):
    seen, total = set(), 0
    for model in models:
        for parameter in model.parameters():
            if id(parameter) not in seen:
                seen.add(id(parameter)); total += parameter.numel()
    return total


class Adapter:
    def __init__(self, context):
        self.context = context
        self.context.prepare_imports()
        self.parameter_count = None

    def checked(self, sample, prediction):
        if prediction.tracks.shape[:2] != (len(sample.video), len(sample.queries)):
            raise ValueError('Adapter changed query count, identity or time coverage')
        prediction.metadata['parameter_count'] = self.parameter_count
        return prediction
