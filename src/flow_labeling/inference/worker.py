"""Isolated real-model process. Requests contain only an inference bundle, never GT."""
import json
import sys
import traceback
from pathlib import Path
from ..contracts import SequenceInput
from ..storage import atomic_json
from .adapters.base import Context, Blocked, offline_guard


def execute(request):
    from .adapters import adapter_class
    context=Context(Path(request['source']),Path(request['resource_root']),request.get('options',{}),request.get('device','cuda'))
    if request.get('mode')=='benchmark':
        from ..evaluation.benchmark import validate_manifest,measure
        import torch
        samples=[SequenceInput.load(Path(path)) for path in request['inputs']]
        validate_manifest(samples)
        gpu=torch.cuda.get_device_name(context.device)
        expected='4090' if request['device_profile']=='rtx4090' else 'B300'
        if expected not in gpu:
            raise Blocked('protocol_unsupported','requested hardware '+expected+' but found '+gpu)
        with offline_guard():
            from .inference_cost import DeviceMeter
            adapter=adapter_class(request['model'])(context);meter=DeviceMeter(context.device)
            adapter.load()
            result=measure(adapter,samples,sync=lambda:torch.cuda.synchronize(meter.device),meter=meter)
        result.update(status='success',gpu=gpu,gpu_uuid=meter.uuid,torch=torch.__version__)
        return result
    sample=SequenceInput.load(Path(request['input']))
    with offline_guard():
        adapter=adapter_class(request['model'])(context)
        from .inference_cost import DeviceMeter
        meter=DeviceMeter(context.device)
        print('phase=load_start model='+request['model'],flush=True)
        adapter.load()
        print('phase=load_done',flush=True)
        prediction,cost=meter.measure(lambda:adapter.predict(sample))
        prediction.metadata['cost']=cost
        print('phase=predict_done',flush=True)
        adapter.checked(sample,prediction)
        import importlib.metadata,platform
        prediction.metadata['runtime']={'python':platform.python_version(),
            'packages':{name:importlib.metadata.version(name) for name in ('torch','numpy','Pillow','safetensors')}}
        import torch
        if torch.cuda.is_available():
            prediction.metadata['runtime'].update(gpu=torch.cuda.get_device_name(meter.device),gpu_uuid=meter.uuid,cuda=torch.version.cuda)
        prediction.save(Path(request['output']))
    return {'status':'success','metadata':prediction.metadata,'coordinate_frame':prediction.coordinate_frame}


def main():
    request=json.loads(Path(sys.argv[1]).read_text())
    try:
        result=execute(request)
    except Exception as error:
        status='failed'
        if isinstance(error,Blocked):status=error.status
        elif isinstance(error,(ImportError,ModuleNotFoundError)):status='environment_missing'
        elif 'out of memory' in str(error).lower() or type(error).__name__=='OutOfMemoryError':status='OOM'
        result={'status':status,'reason':str(error),'traceback':traceback.format_exc()}
    atomic_json(request['response'],result)
    return 0 if result['status']=='success' else 2


if __name__=='__main__':
    raise SystemExit(main())
