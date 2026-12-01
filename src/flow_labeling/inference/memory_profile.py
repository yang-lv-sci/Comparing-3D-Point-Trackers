"""Opt-in, source-guarded memory policies. No Torch import before worker launch."""
import os


_SCOPES = {
    '4rc': {'allocator': 'expandable_segments', 'ffn_rows': 8192},
    'mose3': {'allocator': 'expandable_segments', 'adaln_rows': 8192, 'rigidity_frames': 4},
    'arrow': {'allocator': 'expandable_segments'},
}
_FRAME_SCOPES = {
    'track4world': {'allocator': 'expandable_segments', 'token_views': 4, 'local_views': 4},
    '4rc': {**_SCOPES['4rc'], 'token_views': 4, 'local_views': 4},
    'mose3': {**_SCOPES['mose3'], 'encoder_frames': 4, 'rigidity_output_device': 'cpu'},
}
NATIVE_ROUTE = 'week2_native_v2'
_NATIVE_SCOPES = {
    'track4world': {**_FRAME_SCOPES['track4world'], 'reuse_local_output': True, 'bounded_global': True,
                    'stage_da3_exports': True, 'stage_metric_exports': True},
    '4rc': {**_FRAME_SCOPES['4rc'], 'local_views': 1, 'reuse_local_output': True, 'stage_rgb_views': 4,
            'reserve_arc_time_slot': True, 'bounded_global': True, 'tune_arc_fp32': True},
    'mose3': {**_FRAME_SCOPES['mose3'], 'encoder_host_bytes': 12 * 2**30, 'bounded_global': True},
}
_FILES = {
    '4rc': ('arc4_ffn_memory.py',),
    'mose3': ('mose3_adaln_memory.py','mose3_rigidity_memory.py'),
    'arrow': (),
}
_ALLOCATOR = 'expandable_segments:True'


def native_memory_profile(model):
    if model not in _NATIVE_SCOPES:
        raise ValueError(f'no reviewed native route for {model}')
    return dict(_NATIVE_SCOPES[model])


def memory_options(model, options):
    """Validate exact profile parameters, without changing input or camera protocol."""
    if 'native_route' in options:
        if options['native_route'] != NATIVE_ROUTE:
            raise ValueError(f'unsupported native route for {model}')
        expected_profiles = (native_memory_profile(model),)
    else:
        if 'memory_profile' not in options:
            return {}
        expected_profiles = (_SCOPES.get(model), _FRAME_SCOPES.get(model))
    value = options.get('memory_profile')
    for expected in expected_profiles:
        if (expected is not None and type(value) is dict and value == expected
                and all(type(value[key]) is type(item) for key,item in expected.items())):
            return dict(value)
    raise ValueError(f'unsupported memory profile for {model}')


def memory_profile_sources(model, options):
    profile=memory_options(model, options)
    if not profile:
        return ()
    extra=('dinov2_memory.py',) if 'encoder_frames' in profile or 'token_views' in profile else ()
    staged=('stage_residency.py',) if 'reuse_local_output' in profile or 'encoder_host_bytes' in profile else ()
    slots=('arc4_token_slots.py',) if profile.get('reserve_arc_time_slot') else ()
    full=('context_blocks_v4.py',) if profile.get('bounded_global') else ()
    exports=('da3_host_exports_v5.py',) if profile.get('stage_da3_exports') else ()
    metric=('da3_metric_v6.py',) if profile.get('stage_metric_exports') else ()
    native_dino=('native_dino_memory.py',) if full and 'token_views' in profile else ()
    return ('memory_profile.py', *_FILES.get(model,()), *extra, *staged, *slots, *full, *exports, *metric, *native_dino)


def memory_worker_environment(model, options, environment):
    child = dict(environment)
    if memory_options(model, options):
        # The modern alias can override PYTORCH_CUDA_ALLOC_CONF if inherited.
        child.pop('PYTORCH_ALLOC_CONF', None)
        child['PYTORCH_CUDA_ALLOC_CONF'] = _ALLOCATOR
    return child


def expect_configured_allocator(model, options, env=None):
    env = os.environ if env is None else env
    if memory_options(model, options) and ('PYTORCH_ALLOC_CONF' in env or env.get('PYTORCH_CUDA_ALLOC_CONF') != _ALLOCATOR):
        raise ValueError(f'{model} memory profile requires a fresh worker with its checked CUDA allocator environment')


def install_native_memory(model, instance, source, options):
    profile = memory_options(model, options)
    if not profile:
        return {}
    installed={}; export_route=None; metric_route=None
    if profile.get('stage_da3_exports'):
        from .da3_host_exports_v5 import install_da3_consumers
        export_route=install_da3_consumers(instance,source)
        installed['host_da3_consumer_scopes']=1
    if profile.get('stage_metric_exports'):
        from .da3_metric_v6 import install_metric_depth
        metric_route=install_metric_depth(instance,source,export_route[1])
        installed['host_metric_consumer_scopes']=1
    if 'token_views' in profile:
        tiles=(profile['token_views'],profile['local_views'])
        if profile.get('bounded_global'):
            from .native_dino_memory import install_native_multiview_dino
            installed['tiled_multiview_backbones']=install_native_multiview_dino(
                instance,source,model,*tiles,reuse_local_output=profile['reuse_local_output'],
                reserve_arc_time_slot=profile.get('reserve_arc_time_slot',False),bounded_global=True,
                tune_arc_fp32=profile.get('tune_arc_fp32',False),da3_exports=export_route,metric_exports=metric_route)
        else:
            from .dinov2_memory import install_multiview_dino
            installed['tiled_multiview_backbones']=install_multiview_dino(instance,source,model,*tiles)
    if model == '4rc':
        from .arc4_ffn_memory import install_for_zero_probe
        installed['ffn_modules']=install_for_zero_probe(instance,source,profile['ffn_rows'])
        if 'stage_rgb_views' in profile:
            from .stage_residency import install_arc_host_views
            installed['staged_rgb_input']=install_arc_host_views(instance,source,profile['stage_rgb_views'])
    if model == 'mose3':
        from .mose3_adaln_memory import install_for_zero_probe
        from .mose3_rigidity_memory import install_rigidity_for_zero_probe
        if 'encoder_frames' in profile:
            from .dinov2_memory import install_mose3_frame_encoder
            host_bytes=profile.get('encoder_host_bytes')
            if host_bytes is not None:
                from .stage_residency import install_mose3_host_decoder
                installed['staged_geometry_decoder']=install_mose3_host_decoder(instance,source,profile['encoder_frames'],
                    bounded_global=profile.get('bounded_global',False))
            installed['tiled_frame_encoders']=install_mose3_frame_encoder(
                instance,source,profile['encoder_frames'],host_bytes=host_bytes)
        installed['adaln_modules']=install_for_zero_probe(instance,source,profile['adaln_rows'])
        installed['rigidity_heads']=install_rigidity_for_zero_probe(instance,source,profile['rigidity_frames'],
                                                                  output_device=profile.get('rigidity_output_device'))
    return installed
