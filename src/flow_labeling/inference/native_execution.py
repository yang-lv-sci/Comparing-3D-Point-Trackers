"""Explicit profile and worker-boundary data for the reviewed full-sequence routes."""
from .inference_cost import _gpu_uuid
from .memory_profile import NATIVE_ROUTE, memory_options, memory_worker_environment, native_memory_profile

_TEAM_WIDTHS = {'track4world': 1, '4rc': 3, 'mose3': 2}
_TEAM_OPTIONS = {'native_route', 'native_gpu_uuids', 'native_min_free_mib'}
_COMMON_SOURCES = ('native_execution.py', 'native_worker.py', 'native_team_runtime.py',
                   'week2_formal_routes.py', 'full_context_heads.py', 'inference_cost.py')
_ROUTE_SOURCES = {
    'track4world': ('track4world_formal.py', 'track4world_host_windows.py',
                    'track4world_host_corr.py', 'track4world_context_tiles.py'),
    '4rc': ('week2_long_context.py', 'native_context_block.py', 'arc4_host_route.py',
            'arc4_backbone_export.py', 'arc4_feature_journal.py'),
    'mose3': ('week2_long_context.py', 'native_context_block.py', 'mose3_host_input.py',
              'mose3_host_decode.py', 'mose3_host_heads.py', 'mose3_joint_context.py'),
}


def _full_uuid(value):
    return _gpu_uuid(value) if isinstance(value, str) and value.startswith('GPU-') else None


def resolve_native_execution(model, options):
    if not _TEAM_OPTIONS.intersection(options):
        return None
    if options.get('native_route') != NATIVE_ROUTE or model not in _TEAM_WIDTHS:
        raise ValueError(f'{model}: native team options require the reviewed {NATIVE_ROUTE} route')
    raw = options.get('native_gpu_uuids')
    width = _TEAM_WIDTHS[model]
    if type(raw) is not list or len(raw) != width:
        raise ValueError(f'{model}: native_gpu_uuids must list exactly {width} ordered GPU UUID(s)')
    uuids = [_full_uuid(value) for value in raw]
    if None in uuids or len(set(uuids)) != width:
        raise ValueError(f'{model}: native_gpu_uuids must contain distinct full GPU UUIDs')
    plan = dict(route=NATIVE_ROUTE, model=model, gpu_uuids=uuids, memory_profile=native_memory_profile(model))
    if 'memory_profile' in options:
        memory_options(model, options)  # Reject any override of the reviewed numerical profile.
    if 'native_min_free_mib' in options:
        minimum = options['native_min_free_mib']
        if type(minimum) is not int or minimum <= 0:
            raise ValueError(f'{model}: native_min_free_mib must be a positive integer')
        plan['min_free_mib'] = minimum
    return plan


def native_suite_execution(settings, model_ids):
    configured = getattr(settings, 'models', {})
    plans = {}
    for model in model_ids:
        options = getattr(configured.get(model), 'options', {})
        plan = resolve_native_execution(model, options)
        if plan is not None:
            plans[model] = plan
    return plans


def native_source_files(model):
    return (*_COMMON_SOURCES, *_ROUTE_SOURCES[model])


def effective_model_options(options, plan):
    if plan is None:
        return options
    return {**options, 'native_gpu_uuids': list(plan['gpu_uuids']),
            'memory_profile': dict(plan['memory_profile'])}


def native_worker_environment(plan, environment):
    uuids = plan['gpu_uuids']
    if 'CUDA_VISIBLE_DEVICES' in environment:
        visible = [_full_uuid(x) for x in environment['CUDA_VISIBLE_DEVICES'].split(',')]
        if None in visible or len(visible) != len(set(visible)) or not set(uuids).issubset(visible):
            raise ValueError('native UUID team is outside the inherited CUDA visibility restriction')
    if 'FLOW_LABELING_GPU_UUID' in environment and _full_uuid(environment['FLOW_LABELING_GPU_UUID']) != uuids[0]:
        raise ValueError('native owner differs from the inherited GPU assignment')
    env = memory_worker_environment(plan['model'], {'native_route': plan['route'],
                                                    'memory_profile': plan['memory_profile']}, environment)
    env.update(CUDA_VISIBLE_DEVICES=','.join(uuids), FLOW_LABELING_GPU_UUID=uuids[0])
    return env


def native_input_spec(sample, proof):
    return dict(domain=proof['domain'], sequence=proof['sequence'], input_sha256=proof['input_sha256'],
                shape=list(sample.video.shape), queries=len(sample.queries),
                query_times=sorted({int(t) for t in sample.queries[:, 0]}),
                target=sample.metadata['target_coordinate_frame'])


def verify_native_input(sample, expected):
    from ..datasets.provenance import input_digest

    meta = sample.metadata
    actual = native_input_spec(sample, meta['provenance'])
    if (meta.get('kind') != 'formal' or (meta.get('dataset'), meta.get('sequence')) !=
            (expected['domain'], expected['sequence']) or actual != expected
            or input_digest(sample) != expected['input_sha256']
            or (expected['target'] == 'camera0' and expected['query_times'] != [0])):
        raise ValueError('native worker requires the unchanged audited RGB, queries and frame/point identity')
    return actual
