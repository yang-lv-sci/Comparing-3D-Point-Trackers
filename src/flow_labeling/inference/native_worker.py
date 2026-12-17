"""Isolated worker for explicit full-sequence native routes on audited inputs."""
from importlib import metadata
from pathlib import Path
import json
import os
import platform
import sys
import traceback

from ..contracts import SequenceInput
from ..storage import atomic_json, digest_file
from .adapters.base import Blocked, Context, offline_guard
from .memory_profile import expect_configured_allocator
from .native_execution import effective_model_options, resolve_native_execution, verify_native_input
from .native_team_runtime import TeamMeter, native_leases


def execute(request):
    model = request['model']
    options = request['options']
    plan = resolve_native_execution(model, options)
    if (plan is None or plan != request['native_execution'] or request.get('mode') is not None
            or options != effective_model_options(options, plan)):
        raise ValueError('expected the resolved native plan for formal prediction')
    uuids = plan['gpu_uuids']
    if os.environ.get('CUDA_VISIBLE_DEVICES') != ','.join(uuids) or os.environ.get('FLOW_LABELING_GPU_UUID') != uuids[0]:
        raise ValueError('worker is not isolated to the ordered native GPU UUID team')
    expect_configured_allocator(model, options)
    sample = SequenceInput.load(Path(request['input']))
    spec = verify_native_input(sample, request['input_spec'])
    with offline_guard(), native_leases(request['runtime_root'], uuids) as team:
        from .adapters import adapter_class
        from .week2_formal_routes import attach_formal_model, check_formal_prediction
        policy = dict(team)
        meter = TeamMeter(team, policy=policy, min_free_mib=plan.get('min_free_mib'))
        context = Context(Path(request['source']), Path(request['resource_root']), options, str(meter.devices[0]))
        adapter = adapter_class(model)(context)
        print('phase=load_start model='+model, flush=True)
        adapter.load()
        routes = attach_formal_model(model, adapter, team=team, policy=policy, device=meter.devices[0])
        print('phase=load_done', flush=True)
        if plan.get('export_camera'):
            adapter.capture_camera = True
            adapter.week4_cameras = []
        if 'adt_speed_revision' in plan:
            from .week2_adt_fast_route import predict
            prediction, cost = meter.measure(lambda: predict(model, adapter, sample, enabled=True))
        else:
            prediction, cost = meter.measure(lambda: adapter.predict(sample))
        check_formal_prediction(model, prediction, spec, routes, cost)
        adapter.checked(sample, prediction)
        import torch
        prediction.metadata.update(
            native_execution={'plan': plan, 'input': spec, 'routes': routes}, cost=cost,
            runtime={'python': platform.python_version(), 'cuda': torch.version.cuda,
                     'gpu': torch.cuda.get_device_name(meter.devices[0]), 'gpu_uuid': uuids[0],
                     'packages': {p: metadata.version(p) for p in ('torch', 'numpy', 'Pillow', 'safetensors')}},
        )
        output = Path(request['output'])
        if plan.get('export_camera'):
            from .week4_camera_export import save
            save(adapter, sample, prediction, request)
        prediction.save(output)
        output_sha = digest_file(output)
        print('phase=predict_done', flush=True)
    return dict(status='success', metadata=prediction.metadata, coordinate_frame=prediction.coordinate_frame,
                output_sha256=output_sha)


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    try:
        response = execute(request)
    except Exception as error:
        status = 'failed'
        if isinstance(error, Blocked):
            status = error.status
        elif isinstance(error, ImportError):
            status = 'environment_missing'
        elif 'out of memory' in str(error).lower() or type(error).__name__ == 'OutOfMemoryError':
            status = 'OOM'
        response = dict(status=status, reason=str(error), traceback=traceback.format_exc())
    atomic_json(request['response'], {**response, 'attempt_id': request['attempt_id']})
    return 0 if response['status'] == 'success' else 2


if __name__ == '__main__':
    raise SystemExit(main())
