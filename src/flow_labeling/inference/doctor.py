"""Read-only preflight: never installs, loads huge weights, extracts or downloads."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

from ..config import model_resources


# FlexGEMM queries CUDA at import; check package metadata without importing it.
_PI4_ENVIRONMENT_PROBE = """
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

required = (
    ('torch', 'torch', '2.12.1'),
    ('triton', 'triton', '3.7.1'),
    ('safetensors', 'safetensors', None),
    ('flex-gemm', 'flex_gemm', None),
    ('huggingface-hub', 'huggingface_hub', None),
    ('nvidia-ml-py', 'pynvml', None),
)
issues = []
for name, module, expected in required:
    try:
        installed = version(name)
    except PackageNotFoundError:
        issues.append(f'missing {name}')
        continue
    release = installed.partition('+')[0] if name == 'torch' else installed
    if expected is not None and release != expected:
        issues.append(f'{name} {installed}; expected {expected}')
    elif find_spec(module) is None:
        issues.append(f'{name} has metadata but no {module} package')
if issues:
    raise SystemExit('Pi4 offline dependencies: ' + ' | '.join(issues))
import torch, numpy, PIL, yaml
if torch.version.cuda is None:
    raise SystemExit('Pi4 requires a CUDA-enabled PyTorch wheel')
print(f'Pi4: PyTorch {torch.__version__} (CUDA {torch.version.cuda}), Triton {version("triton")}; native forward not attempted')
"""


def has_source_changes(status):
    for line in status.splitlines():
        if not line:continue
        if line.startswith('?? ') and '__pycache__' in Path(line[3:].strip('"')).parts:continue
        return True
    return False


def source_identity(model):
    lock=model.source/'.source.json'
    if lock.is_file():
        data=json.loads(lock.read_text())
        if data.get('commit')!=model.commit:
            return {'verified':False,'reason':'source commit lock mismatch'}
        for relative, expected in data.get('files',{}).items():
            path=model.source/relative
            if not path.is_file(): return {'verified':False,'reason':'source missing: '+relative}
            content=path.read_bytes()
            if hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()!=expected:
                return {'verified':False,'reason':'source blob changed: '+relative}
        return {'verified':True,'commit':model.commit,'mode':'verified_git_blobs', 'submodules':data.get('submodules',[])}
    if (model.source/'.git').exists():
        run=subprocess.run(['git','-C',str(model.source),'rev-parse','HEAD'],capture_output=True,text=True,timeout=20)
        dirty=subprocess.run(['git','-C',str(model.source),'status','--porcelain'],capture_output=True,text=True,timeout=20)
        return {'verified':run.returncode==0 and run.stdout.strip()==model.commit and not has_source_changes(dirty.stdout),
                'commit':run.stdout.strip(),'mode':'git','dirty':has_source_changes(dirty.stdout)}
    return {'verified':False,'reason':'no verified Git/blob manifest; unverified snapshot is smoke-only'}


def check_model(settings, model, *, probe_environment=True):
    missing=[]
    assets=model_resources(settings)
    for row in model.weights:
        path=assets/row['relative_path']
        if not path.is_file() or path.stat().st_size!=int(row['bytes']):
            missing.append(row['relative_path'])
    source=source_identity(model) if model.source.is_dir() else {'verified':False,'reason':'source absent'}
    env_ok=model.python_executable.is_file()
    env_error=''
    if env_ok and probe_environment:
        try:
            if model.name == 'pi4':
                env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}
                command = [str(model.python_executable), '-B', '-c', _PI4_ENVIRONMENT_PROBE]
                probe = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
            else:
                probe=subprocess.run([str(model.python_executable),'-c','import torch,numpy,PIL,yaml; print(torch.__version__,torch.cuda.is_available())'],capture_output=True,text=True,timeout=30)
            env_ok=probe.returncode==0; env_error=(probe.stdout+probe.stderr)[-1200:]
        except (OSError,subprocess.TimeoutExpired) as error:
            env_ok=False; env_error=str(error)
    dependencies=[]
    if model.name=='track4world':
        da3=model.options.get('da3_path')
        if not da3 or not (Path(da3)/'model.safetensors').is_file() or not (Path(da3)/'config.json').is_file():
            dependencies.append('complete local DA3NESTED-GIANT-LARGE-1.1 folder required; no implicit download')
    status='ready'
    if not env_ok:status='environment_missing'
    elif not source.get('verified'):status='source_unverified'
    elif missing or dependencies:status='missing_weights'
    return {'status':status,'source':str(model.source),'source_identity':source,'python':str(model.python_executable),
            'environment':env_error,'missing_weights':missing,'missing_dependencies':dependencies,
            'weight_validation':'size compared with pinned original manifest, not a fresh full SHA256 verification',
            'verification_level':'preflight_only; no model loaded'}


def doctor(settings, names):
    return {'models':{name:check_model(settings,settings.models[name]) for name in names},
            'resource_root':str(settings.resource_root),'model_resource_root':str(model_resources(settings)),
            'cuda_execution':'not attempted by doctor'}
