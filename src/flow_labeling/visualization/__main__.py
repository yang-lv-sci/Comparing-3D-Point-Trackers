"""Inspect formal archived outputs. No inference, rescoring or dataset changes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from ..inference.adapters.base import Blocked
from ..config import DOMAINS, INFERENCE_MODEL_IDS, Settings
from ..contracts import Prediction
from ..datasets import load_sample
from ..datasets.evaluation_sources import audit_evaluation_sources, audited_sequences
from ..datasets.provenance import verify_sample
from ..storage import atomic_json, validate_run_id
from .media import encode_comparison
from .review import CONTEXT_FIELDS, rank_worst, review_overlays, verify_saved_score

CASE_FIELDS = ('model','domain','sequence')
RANK_COLUMNS = (*CASE_FIELDS,'rank','rank_metric','score','scored_for_metric','expected_sequences',
                'coverage','distance_unit',*CONTEXT_FIELDS,'video','poster')


def _identity(row):return tuple(row[key] for key in CASE_FIELDS)


def _review_sources(settings, rows):
    domains = sorted({r['domain'] for r in rows if r.get('kind')=='formal'})
    audit = audit_evaluation_sources(settings,domains)
    frozen = {domain: audited_sequences(settings,domain,audit[domain]['frozen_manifest_sha256'])['sequences']
              for domain in domains}
    for row in rows:
        if row.get('kind')!='formal' or row.get('status')!='success' or not row.get('prediction'):continue
        model,domain,sequence = _identity(row)
        if model not in INFERENCE_MODEL_IDS or domain not in DOMAINS:raise ValueError('invalid model or dataset ID')
        validate_run_id(sequence)
        entry = frozen[domain].get(sequence)
        proof = row.get('provenance',{})
        if (not entry or proof.get('manifest_sha256') != audit[domain]['frozen_manifest_sha256'] or
            any(proof.get(k) != entry[k] for k in ('input_sha256','gt_sha256')) or
            Path(row['source']).resolve() != (settings.resource_root/entry['path']).resolve()):
            raise ValueError(f'saved result does not match frozen source: {model}/{domain}/{sequence}')
        if not Path(row['prediction']).resolve().is_relative_to(settings.runs_root.resolve()):
            raise ValueError('prediction is outside the configured runs directory')
        verify_saved_score(row)
    return {domain:set(entries) for domain,entries in frozen.items()}


def load_case(settings,row):
    path = verify_saved_score(row)
    domain,source = row['domain'],Path(row['source'])
    options = settings.dataset_options.get(domain,{})
    sample,gt = load_sample(domain,source,frame_indices=options.get('frame_indices'))
    proof = verify_sample(settings,domain,source,sample,gt)
    if any(proof[k] != row['provenance'][k] for k in ('manifest_sha256','input_sha256','gt_sha256')):
        raise ValueError('current input or GT differs from the original scored case')
    prediction = Prediction.load(path)
    meta = prediction.metadata
    if (not np.array_equal(meta.get('frame_ids'),sample.frame_ids) or
        not np.array_equal(meta.get('point_ids'),sample.point_ids) or
        meta.get('query_sha256') != hashlib.sha256(sample.queries.tobytes()).hexdigest()):
        raise ValueError('saved prediction frame/point/query IDs do not match the frozen case')
    camera = None
    if domain in {'po','dr'}:
        # Frozen WorldTrack XYZ was put in camera0 by the evaluator.
        # Reproject using the inverse of that reference change, for review only.
        with np.load(source,allow_pickle=False) as archive:
            w2c = np.asarray(archive['extrinsics_w2c'],float)[sample.frame_ids]
        camera = w2c @ np.linalg.inv(w2c[0])
    return sample,gt,prediction,camera


def _render(ffmpeg,settings,row,output,*,points,fps,trail,native_camera=False):
    model,domain,sequence = _identity(row)
    relative = Path(model)/domain/sequence
    directory = output/relative
    directory.mkdir(parents=True,exist_ok=False)
    sample,gt,pred,camera = load_case(settings,row)
    scale = row['metrics']['scale']
    k = None
    if native_camera:
        from .native_camera import load_intrinsics
        k = load_intrinsics(row, sample, pred)
    overlay = review_overlays(sample,gt,pred,scale,camera,points=points,native_k=k)
    mode = pred.metadata.get('finite_extension', 'native') if model == 'pi4' else None
    if mode and row.get('pi4_mode',mode) != mode:
        raise ValueError('Pi4 mode differs from archived prediction')
    title = model + (' ('+mode+')' if mode else '')
    video,poster = relative/'comparison.mp4',relative/'poster.png'
    width,height = encode_comparison(ffmpeg,sample,overlay,output/video,output/poster,fps=fps,trail=trail,
                                     title=f'{title} / {domain} / {sequence}',scale=scale)
    return {**dict(zip(CASE_FIELDS,(model,domain,sequence))), 'video':video.as_posix(),'poster':poster.as_posix(),
            'frames':len(sample.video),'eval_queries':len(sample.queries),'display_point_ids':overlay.point_ids.tolist(),
            'fps_preview':fps, 'encoded_width':width,'encoded_height':height,'saved_alignment_scale':scale,
            'mode':'native prediction K / GT camera' if native_camera else 'evaluation review with frozen GT camera; never used as a model input',
            'pi4_mode':mode, 'scoring_signature':row['scoring_signature'],
            'prediction_visibility_available':overlay.has_pred_visibility,
            'distance_unit':row['metrics'].get('distance_unit',row['metrics'].get('units')),
            'metrics':{k:row['metrics'].get(k) for k in (*CONTEXT_FIELDS,'mse_pos_xyz','mse_flow_xyz')}}


def _write_csv(path, cols, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=cols); writer.writeheader(); writer.writerows(rows)


def _positive(value):
    number = int(value)
    if number < 1:raise argparse.ArgumentTypeError('value must be a positive integer')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/paths.wsl.yaml')
    modes = parser.add_subparsers(dest='mode',required=True)
    for name in ('case','worst','gallery'):
        cmd = modes.add_parser(name)
        cmd.add_argument('--run',required=True)
        cmd.add_argument('--output',type=Path,help='new review directory')
        cmd.add_argument('--points',type=_positive,default=12)
        cmd.add_argument('--fps',type=_positive,default=15)
        cmd.add_argument('--trail',type=_positive,default=12)
        cmd.add_argument('--ffmpeg',help='path to a local executable; default: bundled imageio-ffmpeg')
        if name=='case':
            cmd.add_argument('--model',choices=INFERENCE_MODEL_IDS,required=True)
            cmd.add_argument('--dataset',choices=DOMAINS,required=True)
            cmd.add_argument('--sequence',required=True)
            cmd.add_argument('--native-camera', action='store_true', help='project using archived native intrinsics (camera-space cases)')
        elif name=='gallery':
            cmd.add_argument('--models', help='comma-separated participants; default: all models in this run')
        else:
            cmd.add_argument('--top-k',type=_positive,default=5)
    args=parser.parse_args(argv)
    try:
        settings = Settings.from_file(args.config)
        run = validate_run_id(args.run)
        manifest = json.loads((settings.runs_root/run/'run.json').read_bytes())
        rows = manifest['records']
        coverage = None
        if args.mode=='case':
            sequence = validate_run_id(args.sequence)
            rows = [r for r in rows if r.get('kind')=='formal' and
                    (r.get('model'),r.get('domain'),r.get('sequence'))==(args.model,args.dataset,sequence)]
            if len(rows)!=1 or rows[0].get('status')!='success' or not rows[0].get('prediction'):
                raise ValueError('selected case does not have one successful archived prediction')
            selected = rows
            tables = failures = None
            label = f'case-{args.model}-{args.dataset}-{sequence}'
            _review_sources(settings,rows)
        elif args.mode=='gallery':
            from .gallery import paired_extremes, write_index
            from ..suite import choose
            models = choose(args.models if args.models is not None else manifest['models'], manifest['models'], 'models')
            rows = [r for r in rows if r.get('model') in models]
            expected = _review_sources(settings, rows)
            if not expected:
                raise ValueError('no formal cases in gallery selection')
            extremes, coverage, failures = paired_extremes(rows, expected, models)
            by_case = {_identity(row):row for row in rows if row.get('kind')=='formal' and row.get('sequence')}
            selected = [by_case[key] for key in extremes]
            tables = None
            label = 'gallery'
        else:
            expected = _review_sources(settings,rows)
            tables, failures = rank_worst(rows,expected,top_k=args.top_k)
            keys = {_identity(rank) for table in tables.values() for rank in table}
            selected = [row for row in rows if row.get('kind')=='formal' and all(k in row for k in CASE_FIELDS) and _identity(row) in keys]
            label = f'worst-{args.top_k}'
        ffmpeg=args.ffmpeg
        if not ffmpeg and selected:
            from imageio_ffmpeg import get_ffmpeg_exe
            ffmpeg = get_ffmpeg_exe()
        output=args.output or settings.reports_root/run/'review'/label
        if output.resolve().is_relative_to(settings.runs_root.resolve()):
            raise ValueError('review output must not be written under the evaluation runs directory')
        output.mkdir(parents=True,exist_ok=False)
        videos = []
        for row in selected:
            options = {'native_camera':True} if getattr(args,'native_camera',False) else {}
            video = _render(ffmpeg,settings,row,output,points=args.points,fps=args.fps,trail=args.trail,**options)
            if coverage is not None:
                video.update(extremes[_identity(row)])
            videos.append(video)
            print('rendered '+video['video'],flush=True)
        if tables is not None:
            by_case = {_identity(v):v for v in videos}
            for metric,table in tables.items():
                for rank in table:
                    clip = by_case[_identity(rank)]
                    rank.update(video=clip['video'],poster=clip['poster'])
                _write_csv(output/f'worst_{metric}.csv',RANK_COLUMNS,table)
            _write_csv(output/'unscored.csv',(*CASE_FIELDS,'status','reason'),failures)
        atomic_json(output/'review.json',{'run_id':run,'mode':args.mode,'videos':videos,'rankings':tables,'unscored':failures,
            **({'paired_coverage':coverage,'models':models} if coverage is not None else {}),
            'note':'Partial rankings compare only verified completed cases of the same model and dataset. No score was recomputed.'})
        if coverage is not None:
            write_index(output,run,videos,coverage)
        print(json.dumps({'output':str(output),'videos':len(videos),'unscored_rows':len(failures or [])},ensure_ascii=False),flush=True)
    except (Blocked,ImportError,RuntimeError,OSError,ValueError,KeyError) as error:
        print(str(error),file=sys.stderr)
        return 2
    return 0


if __name__=='__main__':
    raise SystemExit(main())
