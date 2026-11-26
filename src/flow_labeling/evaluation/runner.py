"""Sequential isolated workers and resumable per-sequence prediction/scoring tasks."""
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from ..inference.adapters.base import Blocked
from ..config import PROJECT_ROOT, MODEL_IDS, DOMAINS, input_cache_path, model_resources
from ..contracts import Prediction
from ..datasets import domain_files, load_sample
from ..inference.doctor import check_model
from ..implementation_identity import implementation_digest
from .protocols import score_prediction
from ..storage import atomic_json, digest_file, inference_signature, save_prediction, valid_prediction, validate_run_id, shared_input


def model_identity(settings, model, *, verify_content=True):
    # Full publisher weight digests or explicit historical local digest identity; size never substitutes a missing hash.
    from ..integrity import verified_weight_digest,local_resource_hashes
    from ..inference.doctor import source_identity
    source_state=source_identity(model) if model.source.is_dir() else {'verified':False,'reason':'source missing'}
    if verify_content and model.source.is_dir() and not source_state['verified']:
        raise Blocked('source_unverified',source_state.get('reason','source checkout changed'))
    assets=model_resources(settings)
    approved=local_resource_hashes(assets)
    weights=[]
    for row in model.weights:
        path=assets/row['relative_path']
        expected=row['sha256'] or row.get('approved_local_sha256') or approved.get(row['relative_path'])
        actual=verified_weight_digest(path,expected,settings.runtime_root/'hash_audit') if verify_content and path.is_file() else None
        weights.append({'path':row['relative_path'],'publisher_sha256':row['sha256'] or None,'actual_sha256':actual,
                        'size':path.stat().st_size if path.exists() else None,
                        'mtime_ns':path.stat().st_mtime_ns if path.exists() else None,
                        'ctime_ns':path.stat().st_ctime_ns if path.exists() else None,'revision':row['revision']})
    lock=model.source/'.source.json'
    package_metadata=sorted((model.python_executable.parent.parent/'lib').glob('python*/site-packages/*.dist-info/METADATA'))
    environment_digest=hashlib.sha256()
    for record in package_metadata:
        environment_digest.update(record.parent.name.encode());environment_digest.update(record.read_bytes())
    package_root=Path(__file__).resolve().parents[1]
    inference_root=package_root/'inference'
    shared_files={name:package_root/name for name in ('geometry.py','contracts.py')}
    shared_files.update({name:inference_root/name for name in
                         ('adapters/base.py','worker.py','rgb_geometry.py','offline_startup.py','runtime.py')})
    if model.name=='tapip3d':
        helper_names=['megasam_camera.py','tapip_tracking_memory.py']
        if model.options.get('bounded_megasam'):
            helper_names.extend(('trajectory_corr.py','megasam_net_storage.py','megasam_paged_frontend.py','cvd_bounded.py'))
        if model.options.get('unidepth_native_attention'):
            helper_names.append('unidepth_native_attention.py')
        shared_files.update({name:inference_root/name for name in helper_names})
    return {'environment_metadata_sha256':environment_digest.hexdigest(),'name':model.name,'commit':model.commit,'source_identity':source_state,'source_lock_sha256':digest_file(lock) if lock.exists() else None,
            'weights':weights,'options':model.options,'python':str(model.python_executable),
            'adapter_sha256':implementation_digest(inference_root/'adapters'/({'4rc':'arc4'}.get(model.name,model.name)+'.py')),
            'shared_code':{relative:implementation_digest(path) for relative,path in shared_files.items()}}


def run_worker_process(command, *, env, log, timeout):
    """On WSL/Linux, a worker and its geometry children own one process group."""
    with subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=log,
                          stderr=subprocess.STDOUT, start_new_session=True) as worker:
        try:
            return worker.wait(timeout=timeout)
        except BaseException:
            # subprocess.run's timeout kills only the leader. Signal its own
            # group before reaping it, rather than searching by process name.
            try:
                os.killpg(worker.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # The group already exited.
            worker.wait()
            raise


def checked_worker_response(returncode,response):
    if returncode and response.get('status')=='success':
        raise Blocked('failed','Worker crashed despite a stale success response (exit '+str(returncode)+')')
    if returncode or response.get('status')!='success':
        raise Blocked(response.get('status','failed'),response.get('reason','worker failed'))
    return response


def guard_rescore(sample,identity,directory,status):
    signature=inference_signature(sample,identity)
    if status.get('inference_signature')!=signature or not valid_prediction(directory,signature):
        raise Blocked('stale_prediction','stale prediction: input/query/model identity or prediction artifact changed; rerun inference')
    return Prediction.load(Path(directory)/'prediction.npz')


def run_one(settings, model_name, domain, path, directory, *, smoke=False, resume=True, expected_sequences=None,metrics=None):
    model=settings.models[model_name]; directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    status={'model':model_name,'domain':domain,'sequence':Path(path).stem,'kind':'smoke' if smoke else 'formal',
            'expected_sequences':expected_sequences,'status':'failed','source':str(path),'prediction_reused':False}
    try:
        if not smoke:
            from ..datasets.provenance import index_path
            if not index_path(settings.runtime_root,domain).is_file():
                raise Blocked('dataset_unverified','Freeze the published dataset first: datasets freeze --dataset '+domain)
        options=settings.dataset_options.get(domain,{})
        sample,gt=load_sample(domain,path,frame_indices=options.get('frame_indices'))
        if smoke:
            # Smoke is explicit and cannot enter formal tables. Keep original query times in retained frames.
            frames=min(8,len(sample.video)); keep=sample.queries[:,0]<frames
            if not keep.any():raise Blocked('protocol_unsupported','No query in smoke time interval')
            from ..contracts import SequenceInput
            video=sample.video[:frames]; queries=sample.queries[keep][:8].copy()
            from PIL import Image
            h,w=video.shape[1:3]; scale=min(1.,224/max(h,w)); new_h,new_w=max(1,round(h*scale)),max(1,round(w*scale))
            if scale<1:
                import numpy as np
                video=np.stack([np.asarray(Image.fromarray(frame).resize((new_w,new_h),Image.Resampling.BICUBIC)) for frame in video])
                queries[:,1]=(queries[:,1]+.5)*new_w/w-.5; queries[:,2]=(queries[:,2]+.5)*new_h/h-.5
            sample=SequenceInput(video,queries,sample.frame_ids[:frames],sample.point_ids[keep][:8],
                                  {**sample.metadata,'kind':'smoke','smoke_resize_hw':[new_h,new_w]})
        if not smoke:
            from ..datasets.provenance import verify_sample
            proof=verify_sample(settings,domain,path,sample,gt)
            sample.metadata.update(kind='formal',provenance=proof)
            status.update(provenance=proof,expected_sequences=len(proof['expected_sequence_ids']))
        identity=model_identity(settings,model,verify_content=not smoke)
        status['model_identity']=identity
        signature=inference_signature(sample,identity)
        status['prediction_reused']=bool(resume and valid_prediction(directory,signature))
        if not status['prediction_reused']:
            diagnostic=check_model(settings,model)
            if diagnostic['status']!='ready' and not (smoke and diagnostic['status']=='source_unverified'):
                raise Blocked(diagnostic['status'],json.dumps(diagnostic,ensure_ascii=False))
            bundle=shared_input(input_cache_path(settings),sample)
            request={'model':model_name,'source':str(model.source),'resource_root':str(model_resources(settings)),
                     'input':str(bundle),'output':str(directory/'worker_output.npz'),
                     'response':str(directory/'response.json'),'options':model.options}
            atomic_json(directory/'request.json',request)
            from ..inference.runtime import offline_environment
            env=offline_environment(dict(os.environ,PYTHONPATH=str(PROJECT_ROOT/'src')))
            timeout = model.options.get('timeout', 7200)
            with (directory/'worker.log').open('w') as log:
                try:
                    returncode = run_worker_process([str(model.python_executable), '-m', 'flow_labeling.inference.worker',
                        str(directory/'request.json')], env=env, log=log, timeout=timeout)
                except subprocess.TimeoutExpired as error:
                    raise Blocked('timeout', f'Worker timed out after {timeout} seconds; its process group was stopped. See worker.log.') from error
            if not (directory/'response.json').exists():raise Blocked('failed','Worker exited without response; see worker.log')
            response=json.loads((directory/'response.json').read_text())
            checked_worker_response(returncode,response)
            prediction=Prediction.load(directory/'worker_output.npz')
            prediction.metadata.update(frame_ids=sample.frame_ids.tolist(),point_ids=sample.point_ids.tolist(),
                query_sha256=hashlib.sha256(sample.queries.tobytes()).hexdigest())
            if prediction.tracks.shape[:2]!=(len(sample.video),len(sample.queries)):raise ValueError('prediction coverage mismatch')
            save_prediction(directory,prediction,signature)
        prediction=Prediction.load(directory/'prediction.npz')
        status.update(status='success',inference_signature=signature,prediction=str(directory/'prediction.npz'))
        if not smoke:
            status['metrics']=score_prediction(domain,sample,prediction,gt,settings.runtime_root,metrics=metrics)
            from .identity import scoring_signature
            status['scoring_signature']=scoring_signature(digest_file(directory/'prediction.npz'),proof['gt_sha256'],status['metrics']['recipe_sha256'])
    except Blocked as error:status.update(status=error.status,reason=str(error))
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as error:status.update(status='failed',reason=str(error))
    atomic_json(directory/'status.json',status)
    return status


CALIBRATION_CASES = (
    ('spatrackerv2', 'adt', 'Apartment_release_clean_seq140_3'),
    *((model, 'embodied', seq) for seq in ('0604', '6004', '1800')
      for model in ('tapip3d', 'spatrackerv2')),
)


def is_full_two_tracker_suite(suite):
    return bool(suite and suite.get('limit') is None
                and set(suite['models']) == {'tapip3d', 'spatrackerv2'}
                and set(suite['domains']) == {'adt', 'interaction', 'objects', 'embodied', 'po'})


def require_calibration_scope(suite):
    if not is_full_two_tracker_suite(suite):
        raise ValueError('calibration requires the full two-tracker suite without --limit')


@dataclass(frozen=True)
class EvaluationCase:
    model: str
    domain: str
    path: Path | None
    expected: int | None
    entry: dict | None = None

    @property
    def key(self):
        return self.model, self.domain, self.path.stem if self.path is not None else ''


def evaluation_cases(settings, models, domains, limit, entries):
    cases = []
    for domain in domains:
        if entries is not None:
            files = []
            for sequence, entry in sorted(entries[domain].items()):
                path = settings.resource_root / entry['path']
                # Dataset readers and verification identify the sample by its path stem.
                if path.stem != sequence:
                    raise ValueError(f'frozen sequence ID differs from input basename: {domain}/{sequence} vs {path.stem}')
                files.append((path, entry))
            expected = len(files)
        else:
            from ..datasets.provenance import expected_sequence_ids
            files = [(path, None) for path in domain_files(settings, domain)]
            frozen_ids = expected_sequence_ids(settings.runtime_root, domain)
            expected = len(frozen_ids) or (50 if domain in {'adt', 'po', 'dr'} else None)
        cases.append((domain, expected, files[:limit] if limit else files))
    return [EvaluationCase(model, domain, path, expected, entry)
            for model in models for domain, expected, files in cases
            for path, entry in (files or [(None, None)])]


def suite_progress(settings, root, cases, *, resume, calibrate_only, eta_reference, scope):
    from .progress import RunProgress, load_reference, timing_group
    groups = {'/'.join(case.key): timing_group(case.model, case.domain, case.entry, settings.resource_root)
              for case in cases}
    rates = load_reference(eta_reference, groups) if eta_reference is not None else {}
    path = root/'progress.json'
    progress_identity = hashlib.sha256(json.dumps({'run_directory': str(root.resolve()),
        'scope': scope, 'groups': groups}, sort_keys=True).encode('utf-8')).hexdigest()
    previous = json.loads(path.read_text(encoding='utf-8')) if resume and path.is_file() else None
    if previous is not None:
        if not isinstance(previous, dict) or previous.get('version') != 1:
            raise ValueError('unsupported saved evaluation progress format')
        if previous.get('identity') != progress_identity:
            raise ValueError('saved progress belongs to another run or frozen suite')
    return RunProgress(path, groups, rates, previous=previous, identity=progress_identity,
                       phase='calibrating' if calibrate_only else 'running')


def dispatch_suite_case(settings, root, case, *, resume, metrics):
    model, domain, sequence = case.key
    if case.path is not None:
        return run_one(settings, model, domain, case.path, root/model/domain/sequence,
                       resume=resume, expected_sequences=case.expected, metrics=metrics)
    row = {'model':model,'domain':domain,'kind':'formal','status':'dataset_not_ready',
           'reason':'No prepared dataset files','expected_sequences':case.expected}
    atomic_json(root/model/domain/'status.json', row)
    return row


def run_suite(settings, *, run_id=None, models=MODEL_IDS, domains=DOMAINS, resume=False, limit=None,
              suite_snapshot=None, source_audit=None, calibrate_only=False, eta_reference=None):
    if calibrate_only:
        require_calibration_scope(suite_snapshot)
        if not run_id:
            raise ValueError('calibration requires an explicit --run-id for full-run resume')
    run_id=validate_run_id(run_id or datetime.now(timezone.utc).strftime('baselines-%Y%m%dT%H%M%SZ'))
    root=settings.runs_root/run_id;records=[];entries=None
    if suite_snapshot is not None:
        models=suite_snapshot['models'];domains=suite_snapshot['domains'];limit=suite_snapshot.get('limit')
        identity={k:suite_snapshot.get(k) for k in ('models','domains','metrics','protocols','limit')}
        config_path=root/'suite.json'
        for old_path in (config_path,root/'run.json'):
            if not old_path.is_file():continue
            old=json.loads(old_path.read_text());old_suite=old.get('suite')
            if old_suite is None or {k:old_suite.get(k) for k in identity}!=identity:
                raise ValueError('run ID already belongs to another suite selection; use a new run ID')
            if old.get('source_audit')!=source_audit:raise ValueError('run ID dataset split identities changed; use a new run ID')
        from ..datasets.evaluation_sources import audited_sequences
        entries={domain:audited_sequences(settings,domain,source_audit[domain]['frozen_manifest_sha256'])['sequences'] for domain in domains}
    cases=evaluation_cases(settings,models,domains,limit,entries)
    selected=cases
    if calibrate_only:
        if (root/'run.json').exists():
            raise ValueError('this run already has a finalized manifest; resume the full run instead')
        by_key={case.key:case for case in cases}
        if not all(key in by_key for key in CALIBRATION_CASES):
            raise ValueError('calibration cases are missing from the frozen suite')
        selected=[by_key[key] for key in CALIBRATION_CASES]
    progress = None
    metrics = None
    if suite_snapshot is not None:
        metrics = suite_snapshot['metrics']
        progress = suite_progress(settings, root, cases, resume=resume,
                                  calibrate_only=calibrate_only, eta_reference=eta_reference,
                                  scope={'suite': identity, 'source_audit': source_audit})
        if is_full_two_tracker_suite(suite_snapshot) and not calibrate_only:
            missing = [group for group, rate in progress.snapshot()['timing_groups'].items()
                       if rate['seconds_per_task'] is None]
            if missing:
                raise ValueError('full run ETA is missing timing groups: ' + ', '.join(missing)
                                 + '; use --eta-reference and calibrate under the same run ID with --resume')
        atomic_json(config_path,{'suite':suite_snapshot,'source_audit':source_audit})
        progress.publish()
    try:
        with progress.heartbeat() if progress is not None else nullcontext():
            for case in selected:
                if progress is not None:
                    progress.begin('/'.join(case.key))
                    progress.publish()
                row = dispatch_suite_case(settings, root, case, resume=resume, metrics=metrics)
                records.append(row)
                if progress is not None:
                    progress.finish(row)
                    progress.publish()
        manifest={'run_id':run_id,'records':records,'models':list(models),'domains':list(domains)}
        if suite_snapshot is not None:manifest.update(suite=suite_snapshot,source_audit=source_audit)
        failed = any(row['status'] != 'success' for row in records)
        if calibrate_only:
            phase = 'calibration_failed' if failed else 'calibrated'
            manifest['phase'] = phase
        else:
            phase = 'incomplete' if failed else 'completed'
            atomic_json(root/'run.json',manifest)
    except BaseException:
        if progress is not None:
            progress.publish('interrupted')
        raise
    if progress is not None:
        progress.publish(phase)
    return manifest
