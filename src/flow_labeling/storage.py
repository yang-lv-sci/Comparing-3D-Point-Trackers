"""Atomic prediction commits and separate, content-addressed run identities."""
import hashlib
import json
import os
from pathlib import Path
import re
import uuid
import numpy as np
from .contracts import Prediction, SequenceInput


def validate_run_id(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', value) or '..' in value:
        raise ValueError('invalid run ID')
    return value


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def inference_signature(sample, model_identity):
    digest = hashlib.sha256(json.dumps({'model': model_identity, 'metadata': sample.metadata}, sort_keys=True, default=str).encode())
    for array in (sample.video, sample.queries, sample.frame_ids, sample.point_ids):
        array = np.ascontiguousarray(array)
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()


def shared_input(cache_root,sample):
    cache_root=Path(cache_root);cache_root.mkdir(parents=True,exist_ok=True)
    identity=inference_signature(sample,{'bundle_format':1})
    target=cache_root/(identity+'.npz')
    if target.exists():
        try:
            previous=SequenceInput.load(target)
            if inference_signature(previous,{'bundle_format':1})==identity:return target
        except (OSError,ValueError,KeyError):pass
    temporary=cache_root/(uuid.uuid4().hex+'.npz')
    sample.save(temporary);SequenceInput.load(temporary)
    os.replace(temporary,target)
    return target


def save_prediction(directory, prediction, signature):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    temporary = directory/(uuid.uuid4().hex+'.npz')
    prediction.save(temporary)
    # Reopen and validate the serialization before publishing a completion marker.
    Prediction.load(temporary)
    os.replace(temporary, directory/'prediction.npz')
    atomic_json(directory/'prediction.done.json', {'signature': signature, 'sha256': digest_file(directory/'prediction.npz')})


def valid_prediction(directory, signature):
    try:
        directory = Path(directory)
        marker = json.loads((directory/'prediction.done.json').read_text())
        if marker['signature'] != signature or marker['sha256'] != digest_file(directory/'prediction.npz'):
            return False
        prediction = Prediction.load(directory/'prediction.npz')
        camera = prediction.metadata.get('native_camera_file')
        return camera is None or camera['sha256'] == digest_file(directory/'camera-parameters.npz')
    except (OSError, ValueError, KeyError):
        return False
