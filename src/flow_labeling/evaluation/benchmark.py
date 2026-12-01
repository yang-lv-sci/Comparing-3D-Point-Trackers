"""Fixed-spec resident-worker end-to-end timing; no cached geometry or fabricated timings."""
import time
import numpy as np


def validate_manifest(samples):
    if len(samples)!=20:
        raise ValueError('Table E requires 20 distinct frozen real videos')
    identities=[]
    for sample in samples:
        if sample.video.shape != (64,448,448,3) or sample.queries.shape != (512,3):
            raise ValueError('Table E requires 64 frames, 448x448, 512 shared queries')
        if sample.metadata.get('kind')!='formal':
            raise ValueError('synthetic/smoke samples are not formal timing inputs')
        if not sample.metadata.get('source_provenance',{}).get('manifest_sha256'):
            raise ValueError('verified frozen public-data provenance is required for efficiency')
        identities.append((sample.metadata.get('dataset'),sample.metadata.get('sequence')))
    if len(set(identities))!=20:
        raise ValueError('Table E requires 20 distinct video IDs')


def measure(adapter, samples, *, sync, clock=time.perf_counter, memory_read=None, meter=None):
    for index in range(5):
        adapter.predict(samples[index % len(samples)])
        sync()
    durations=[]; memory=[];costs=[]
    for sample in samples:
        if meter is not None:
            _,cost=meter.measure(lambda:adapter.predict(sample))
            durations.append(cost['seconds_per_video']);costs.append(cost)
            memory.append(cost['peak_allocated_bytes'])
        else:
            sync(); start=clock()
            adapter.predict(sample)
            sync(); durations.append(clock()-start)
            if memory_read is not None:memory.append(int(memory_read()))
    seconds=float(np.mean(durations))
    result={'seconds_per_video': seconds, 'videos_per_hour': 3600/seconds,
            'durations': durations, 'warmups': 5, 'n_sequences':len(samples),
            'parameter_count': adapter.parameter_count,
            'timing_scope':'preprocess+geometry+tracking+postprocess; excludes model load, disk decode, serialization',
            'geometry_cache_reused':False,'peak_allocated_bytes':max(memory) if memory else None,
            'memory_scope':'resident worker PyTorch allocator only; geometry subprocess memory not included',
            'full_system_peak_bytes':None}
    if costs:
        result.update(peak_vram_bytes=max(c['peak_vram_bytes'] for c in costs),
            full_system_peak_bytes=max(c['peak_device_used_bytes'] for c in costs),
            peak_device_used_bytes=max(c['peak_device_used_bytes'] for c in costs),
            preload_background_bytes=costs[0]['preload_background_bytes'],memory_scope=costs[0]['memory_scope'],
            memory_sample_interval_seconds=costs[0]['memory_sample_interval_seconds'],per_video_costs=costs)
    return result


def benchmark_worker(settings,model_name,manifest_path,profile):
    import json,os,subprocess
    from pathlib import Path
    from ..config import PROJECT_ROOT, model_resources
    from ..storage import atomic_json,validate_run_id
    model=settings.models[model_name]
    from ..inference.native_execution import resolve_native_execution
    if resolve_native_execution(model_name,model.options) is not None:
        return {'status':'protocol_unsupported','reason':'native team routing is not a Table E benchmark path'}
    from ..datasets.provenance import verify_benchmark_manifest
    from ..inference.doctor import check_model
    from .runner import model_identity
    diagnostic=check_model(settings,model)
    if diagnostic['status']!='ready':return {'status':diagnostic['status'],'reason':json.dumps(diagnostic)}
    manifest,manifest_sha=verify_benchmark_manifest(settings,manifest_path)
    from ..datasets.evaluation_sources import audit_evaluation_sources
    audit_evaluation_sources(settings,sorted({entry['source_provenance']['domain'] for entry in manifest['entries']}))
    identity=model_identity(settings,model)
    paths=[str(Path(entry) if Path(entry).is_absolute() else settings.resource_root/entry) for entry in manifest['inputs']]
    run_id=validate_run_id(manifest['run_id'])
    output=settings.runs_root/run_id/'efficiency'/profile/model_name
    output.mkdir(parents=True,exist_ok=True)
    request={'mode':'benchmark','model':model_name,'source':str(model.source),'resource_root':str(model_resources(settings)),
        'inputs':paths,'device_profile':profile,'options':{**model.options,'use_geometry_cache':False},
        'response':str(output/'response.json')}
    atomic_json(output/'request.json',request)
    from ..inference.runtime import offline_environment
    env=offline_environment(dict(os.environ,PYTHONPATH=str(PROJECT_ROOT/'src')))
    if not model.python_executable.is_file():return {'status':'environment_missing','reason':str(model.python_executable)}
    with (output/'worker.log').open('w') as log:
        process=subprocess.run([str(model.python_executable),'-m','flow_labeling.inference.worker',str(output/'request.json')],
            cwd=PROJECT_ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=24*3600)
    if not (output/'response.json').exists():return {'status':'failed','reason':'no worker response'}
    result=json.loads((output/'response.json').read_text())
    result.update(model=model_name,device_profile=profile,kind='formal',model_identity=identity,
        provenance={'efficiency_manifest':str(manifest_path),'manifest_sha256':manifest_sha},
        benchmark_source_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest())
    result['timing_signature']=__import__('hashlib').sha256(json.dumps({'model':identity,'manifest':manifest_sha,
        'profile':profile,'benchmark_source':result['benchmark_source_sha256']},sort_keys=True).encode()).hexdigest()
    atomic_json(output/'timing.json',result)
    run_file=settings.runs_root/run_id/'run.json'
    run=json.loads(run_file.read_text()) if run_file.exists() else {'run_id':run_id,'records':[]}
    run.setdefault('timings',[]).append(result); atomic_json(run_file,run)
    return result
