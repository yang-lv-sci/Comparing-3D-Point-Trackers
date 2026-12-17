"""Command-line entry points; inspection never starts installs or downloads."""
import argparse
import json
from pathlib import Path
import sys
from .config import Settings, INFERENCE_MODEL_IDS, MODEL_IDS, DOMAINS
from .storage import atomic_json, validate_run_id
from .inference.adapters.base import Blocked


def selection(value, allowed):
    result=list(allowed) if value=='all' else value.split(',')
    if not result or any(item not in allowed for item in result):
        raise ValueError('choose all or comma-separated '+','.join(allowed))
    return result


def _require_inference_opt_in(settings, name):
    if name not in MODEL_IDS and name not in settings.models:
        raise ValueError(f'{name}: enable models.{name} in --config and supply pinned model metadata')


def audit_run_sources(settings,run):
    from .datasets.evaluation_sources import audit_evaluation_sources
    domains=set((run.get('suite') or run).get('domains',()))
    for row in run['records']:
        if row.get('kind')!='formal':continue
        suite=run.get('suite')
        if suite and (row['domain'] not in suite['domains'] or row['model'] not in suite['models']):
            raise ValueError('archived record falls outside the resolved suite')
        domains.add(row['domain'])
    if domains:
        audit=audit_evaluation_sources(settings,sorted(domains))
        for domain,identity in run.get('source_audit',{}).items():
            if domain not in audit or audit[domain]['frozen_manifest_sha256']!=identity['frozen_manifest_sha256']:
                raise ValueError('frozen dataset identity changed since original run: '+domain)
        return audit
    return {}


def parser():
    root=argparse.ArgumentParser(prog='flow-labeling')
    root.add_argument('--config',default='configs/paths.wsl.yaml')
    commands=root.add_subparsers(dest='command',required=True)
    doctor=commands.add_parser('doctor'); doctor.add_argument('--models',default='all')
    data=commands.add_parser('datasets'); subs=data.add_subparsers(dest='action',required=True)
    check=subs.add_parser('check'); check.add_argument('--all',action='store_true'); check.add_argument('--dataset',choices=DOMAINS)
    freeze=subs.add_parser('freeze');freeze.add_argument('--dataset',choices=DOMAINS,required=True);freeze.add_argument('--refresh',action='store_true')
    efficiency=subs.add_parser('efficiency');efficiency.add_argument('--run-id',required=True);efficiency.add_argument('--datasets',default='po')
    prepare=subs.add_parser('prepare');prepare.add_argument('--scope',choices=('all','train','test'),default='all');prepare.add_argument('--execute',action='store_true')
    run=commands.add_parser('run'); run.add_argument('--suite',default='public_baselines'); run.add_argument('--models'); run.add_argument('--datasets'); run.add_argument('--run-id'); run.add_argument('--resume',action='store_true'); run.add_argument('--limit',type=int);run.add_argument('--dry-run',action='store_true')
    run.add_argument('--gpu-uuids', help='comma-separated full GPU UUIDs for the 5090 pool (physical 1–7 only)')
    run.add_argument('--calibrate-only',action='store_true',help='run seven timing cases within the full two-tracker suite, then stop')
    run.add_argument('--eta-reference',type=Path,help='timing-panel JSON with successful task wall times from the same hardware')
    infer=commands.add_parser('infer'); infer.add_argument('--model',choices=INFERENCE_MODEL_IDS,required=True); infer.add_argument('--dataset',choices=DOMAINS,required=True); infer.add_argument('--sequence',required=True); infer.add_argument('--smoke',action='store_true'); infer.add_argument('--run-id',default='single-sequence')
    score=commands.add_parser('score'); score.add_argument('--run',required=True);score.add_argument('--suite')
    report=commands.add_parser('report'); report.add_argument('--run',required=True); report.add_argument('--formats',default='csv,md,tex')
    bench=commands.add_parser('benchmark'); bench.add_argument('--suite',default='table_e'); bench.add_argument('--device-profile',choices=('rtx4090','b300'),required=True); bench.add_argument('--manifest',required=True); bench.add_argument('--model',choices=MODEL_IDS,required=True)
    return root


def main(argv=None):
    args=parser().parse_args(argv)
    try:
        settings=Settings.from_file(args.config)
        if args.command=='doctor':
            from .inference.doctor import doctor
            names=selection(args.models,MODEL_IDS if args.models=='all' else INFERENCE_MODEL_IDS)
            for name in names:_require_inference_opt_in(settings,name)
            result=doctor(settings,names); code=0 if all(r['status']=='ready' for r in result['models'].values()) else 2
        elif args.command=='datasets':
            if args.action=='prepare':
                from .datasets.prepare import prepare_data
                result=prepare_data(settings,args.scope,args.execute);code=0
            elif args.action=='freeze':
                from .datasets.provenance import freeze_dataset
                result=freeze_dataset(settings,args.dataset,refresh=args.refresh);code=0
            elif args.action=='efficiency':
                from .datasets.provenance import prepare_efficiency
                from .datasets.evaluation_sources import audit_evaluation_sources
                domains=selection(args.datasets,DOMAINS)
                audit_evaluation_sources(settings,domains)
                result=prepare_efficiency(settings,args.run_id,domains);code=0
            else:
                from .datasets import dataset_status
                result={'datasets':[dataset_status(settings,domain) for domain in (DOMAINS if args.all else [args.dataset or 'adt'])]}
                code=0 if all(r['status']=='ready' for r in result['datasets']) else 2
        elif args.command=='run':
            from .suite import load_suite
            from .datasets.evaluation_sources import audit_evaluation_sources
            resolved=load_suite(args.suite).resolve(models=args.models,domains=args.datasets,limit=args.limit)
            for name in resolved['models']:
                _require_inference_opt_in(settings, name)
            if args.gpu_uuids is not None and (args.calibrate_only or args.eta_reference):
                raise ValueError('serial calibration and ETA references cannot be used with the GPU pool')
            if args.calibrate_only:
                from .evaluation.runner import require_calibration_scope
                require_calibration_scope(resolved)
                if not args.dry_run and not args.run_id:
                    raise ValueError('calibration requires an explicit --run-id for full-run resume')
            audit=audit_evaluation_sources(settings,resolved['domains'])
            if args.dry_run:
                result={'status':'ready','will_run_inference':False,'suite':resolved,'source_audit':audit,
                    'expected_video_tasks':len(resolved['models'])*sum(min(row['expected_sequences'],args.limit) if args.limit else row['expected_sequences'] for row in audit.values())}
                from .inference.native_execution import native_suite_execution
                native=native_suite_execution(settings,resolved['models'])
                if 'pi4' in resolved['models']:
                    result['pi4_mode'] = settings.models['pi4'].options.get('finite_extension', 'native')
                if native:result['native_execution']=native
                if args.gpu_uuids is not None:
                    from .evaluation.gpu_queue import pool_uuids
                    result['gpu_uuids'] = pool_uuids(args.gpu_uuids, native)
                if args.calibrate_only:
                    from .evaluation.runner import CALIBRATION_CASES
                    result['calibration_tasks']=len(CALIBRATION_CASES)
                code=0
            else:
                from .evaluation.runner import run_suite
                result=run_suite(settings,run_id=args.run_id,resume=args.resume,suite_snapshot=resolved,source_audit=audit,
                                 calibrate_only=args.calibrate_only,eta_reference=args.eta_reference,
                                 **({'gpu_uuids':args.gpu_uuids} if args.gpu_uuids is not None else {}))
                code=0 if all(r['status']=='success' for r in result['records']) else 2
        elif args.command=='infer':
            from .inference.native_execution import native_suite_execution
            _require_inference_opt_in(settings,args.model)
            run=validate_run_id(args.run_id);root=settings.runs_root/run
            if (root/'suite.json').exists() or (root/'run.json').exists():
                raise ValueError('standalone infer cannot write into a reserved batch run ID')
            native=native_suite_execution(settings,[args.model]).get(args.model)
            if args.smoke and native is not None:
                raise Blocked('protocol_unsupported','native full-sequence routing is not a smoke path')
            if args.smoke:
                from .datasets import domain_files
                files=[p for p in domain_files(settings,args.dataset) if p.stem==args.sequence]
                if len(files)!=1:raise ValueError('sequence not found uniquely in prepared data')
                path=files[0]
            else:
                from .datasets.evaluation_sources import audit_evaluation_sources,audited_sequences
                audit=audit_evaluation_sources(settings,[args.dataset])
                entries=audited_sequences(settings,args.dataset,audit[args.dataset]['frozen_manifest_sha256'])['sequences']
                if args.sequence not in entries:raise ValueError('sequence not in audited public set')
                path=settings.resource_root/entries[args.sequence]['path']
            from .evaluation.runner import run_one
            directory=root/args.model/args.dataset/args.sequence
            status_path=directory/'status.json'
            if status_path.is_file():
                previous=json.loads(status_path.read_bytes()).get('model_identity',{})
                if args.model == 'pi4' and previous:
                    old_mode = previous.get('options', {}).get('finite_extension')
                    if old_mode != settings.models['pi4'].options.get('finite_extension'):
                        raise ValueError('Pi4 prediction mode changed; use a new run ID')
                if previous and previous.get('native_execution')!=native:
                    raise ValueError('case native profile or ordered GPU team changed; use a new run ID')
            result=run_one(settings,args.model,args.dataset,path,directory,smoke=args.smoke)
            code=0 if result['status']=='success' else 2
        elif args.command=='score':
            from .contracts import Prediction
            from .datasets import load_sample
            from .evaluation.protocols import score_prediction
            from .storage import digest_file
            run=validate_run_id(args.run); path=settings.runs_root/run/'run.json'; result=json.loads(path.read_text())
            resolved=result.get('suite')
            if args.suite:
                from .suite import load_suite
                replacement=load_suite(args.suite).resolve(limit=resolved.get('limit') if resolved else None)
                for key in ('models','domains'):
                    if replacement[key]!=(resolved or result).get(key):raise ValueError('score replacement suite cannot change original '+key)
                result.setdefault('score_history',[]).append({'suite':resolved})
                resolved=replacement;result['suite']=resolved
            result['source_audit']=audit_run_sources(settings,result)
            for row in result['records']:
                if row.get('kind')!='formal' or not row.get('prediction'):continue
                try:
                    sample,gt=load_sample(row['domain'],row['source'],frame_indices=settings.dataset_options.get(row['domain'],{}).get('frame_indices'))
                    from .datasets.provenance import verify_sample
                    from .evaluation.rescore import archived_prediction
                    proof=verify_sample(settings,row['domain'],row['source'],sample,gt)
                    sample.metadata.update(kind='formal',provenance=proof)
                    prediction=archived_prediction(sample,row)
                    if row['model']=='pi4':
                        row['pi4_mode']=prediction.metadata.get('finite_extension','native')
                    row['metrics']=score_prediction(row['domain'],sample,prediction,gt,settings.runtime_root,metrics=resolved['metrics'] if resolved else None)
                    from .evaluation.identity import scoring_signature
                    row['scoring_signature']=scoring_signature(digest_file(row['prediction']),proof['gt_sha256'],row['metrics']['recipe_sha256'])
                    row['provenance']=proof
                    row['status']='success';row.pop('reason',None)
                except Exception as error:
                    row.update(status=getattr(error,'status','failed'),reason=str(error));row.pop('metrics',None);row.pop('scoring_signature',None)
                atomic_json(Path(row['prediction']).parent/'status.json',row)
            if 'gpu_uuids' in result:
                from .evaluation.gpu_queue import pool_phase
                result['phase'] = pool_phase(result['records'])
            atomic_json(path,result); code=0 if all(r['status']=='success' for r in result['records']) else 2
        elif args.command=='report':
            from .evaluation.reporting import write_reports
            run=validate_run_id(args.run); result=json.loads((settings.runs_root/run/'run.json').read_text())
            audit_run_sources(settings,result)
            result=write_reports(settings.reports_root/run,result['records'],result.get('timings',[]),args.formats.split(','),settings.runtime_root,selection=result.get('suite')); code=0
        else:
            from .evaluation.benchmark import benchmark_worker
            result=benchmark_worker(settings,args.model,args.manifest,args.device_profile); code=0 if result['status']=='success' else 2
        print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)); return code
    except (ValueError,OSError,KeyError,Blocked) as error:
        print(json.dumps({'status':getattr(error,'status','failed'),'reason':str(error)},ensure_ascii=False)); return 2
