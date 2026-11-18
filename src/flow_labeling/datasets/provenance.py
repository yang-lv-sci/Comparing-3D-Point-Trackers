"""Freeze actual published data identities; a user-editable kind label is not proof.

WorldTrack files are matched to the prior approved download hash ledger. ADT
locally generated RGB must match the original annotation and per-frame means.
SynthVerse extracted annotation/RGB bytes are checked against the pinned archive.
"""
import csv
import hashlib
import json
from pathlib import Path,PurePosixPath
import tarfile
import numpy as np
from ..inference.adapters.base import Blocked
from ..storage import atomic_json,digest_file
from ..integrity import verified_weight_digest,local_resource_hashes


def input_digest(sample):
    h=hashlib.sha256()
    for array in (sample.video,sample.queries,sample.frame_ids,sample.point_ids):
        a=np.ascontiguousarray(array);h.update(str((a.shape,a.dtype.str)).encode());h.update(memoryview(a).cast('B'))
    h.update(sample.metadata.get('target_coordinate_frame','').encode())
    return h.hexdigest()


def truth_digest(gt):
    h=hashlib.sha256()
    for array in (gt.tracks,gt.visibility,gt.valid,gt.intrinsics):
        a=np.ascontiguousarray(array);h.update(str((a.shape,a.dtype.str)).encode());h.update(memoryview(a).cast('B'))
    for name in ('camera0_from_camera','timestamps_ns'):
        if gt.metadata.get(name) is not None:
            a=np.ascontiguousarray(gt.metadata[name]);h.update(name.encode());h.update(str((a.shape,a.dtype.str)).encode());h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def index_path(runtime_root,domain):return Path(runtime_root)/'datasets'/(domain+'.json')


def expected_sequence_ids(runtime_root,domain):
    path=index_path(runtime_root,domain)
    return set(json.loads(path.read_text())['sequences']) if path.is_file() else set()


def verify_sample(settings,domain,path,sample,gt):
    manifest_path=index_path(settings.runtime_root,domain)
    if not manifest_path.is_file():raise Blocked('dataset_unverified','Freeze the published dataset first: datasets freeze --dataset '+domain)
    manifest=json.loads(manifest_path.read_text())
    key=sample.metadata['sequence'];entry=manifest['sequences'].get(key)
    if not entry:raise Blocked('dataset_unverified','Sequence absent from frozen published data IDs: '+key)
    if (settings.resource_root/entry['path']).resolve()!=Path(path).resolve():
        raise Blocked('dataset_unverified','Sequence source path differs from frozen data')
    if entry.get('input_sha256')!=input_digest(sample) or entry.get('gt_sha256')!=truth_digest(gt):
        raise Blocked('dataset_unverified','Derived RGB/query/GT digest changed; regenerate an audited dataset index')
    return {'domain':domain,'sequence':key,'manifest_sha256':digest_file(manifest_path),
            'input_sha256':entry['input_sha256'],'gt_sha256':entry['gt_sha256'],
            'expected_sequence_ids':sorted(manifest['sequences'])}


def _rows(settings):
    with (settings.metadata_root/'datasets_test.tsv').open(encoding='utf-8-sig') as h:
        return list(csv.DictReader(h,delimiter='\t'))


def _stream_digest(handle):
    h=hashlib.sha256()
    for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def _synthverse_sources(settings,domain,rows):
    """Read archive members, never execute/extract scripts. Expensive once per freeze."""
    result={}
    for row in rows:
        if row['group']!='test_sv' or '/'+domain+'/' not in row['relative_path']:continue
        archive=settings.resource_root/row['relative_path']
        verified_weight_digest(archive,row['sha256'],settings.runtime_root/'hash_audit')
        name=archive.name.removesuffix('.tar.gz').removesuffix('.tar')
        destination=settings.resource_root/'raw/test/synthverse'/domain/name
        marker=destination/'.complete.json'
        if not marker.is_file():raise Blocked('dataset_not_ready','Complete validated extraction first: '+str(destination))
        complete=json.loads(marker.read_text())
        if complete.get('revision')!=row['revision'] or complete.get('sha256')!=row['sha256']:
            raise Blocked('dataset_unverified','Extraction version does not match pinned archive')
        with tarfile.open(archive,'r|*',bufsize=4*1024*1024) as tar:
            for member in tar:
                p=PurePosixPath(member.name)
                if p.is_absolute() or '..' in p.parts:raise ValueError('unsafe archive member')
                if not member.isfile():continue
                annotation=p.suffix=='.npy' and p.stem==p.parent.name
                rgb=p.suffix.lower()=='.png' and p.stem.isdigit() and p.parent.name=='frames'
                if not annotation and not rgb:continue
                sequence=p.parent.name if annotation else p.parent.parent.name
                digest=_stream_digest(tar.extractfile(member))
                target=destination.joinpath(*p.parts)
                verified_weight_digest(target,digest,settings.runtime_root/'hash_audit')
                entry=result.setdefault(sequence,{'source_files':[]})
                entry['source_files'].append({'path':target.relative_to(settings.resource_root).as_posix(),'sha256':digest})
                if annotation:entry['path']=target.relative_to(settings.resource_root).as_posix()
    if not result:raise Blocked('dataset_not_ready','No matching complete published SynthVerse archive')
    if any('path' not in e for e in result.values()):raise Blocked('dataset_unverified','RGB/annotation scene sets differ')
    return result


def freeze_dataset(settings,domain,refresh=False):
    from . import load_sample
    output=index_path(settings.runtime_root,domain)
    if output.exists() and not refresh:
        existing=json.loads(output.read_text())
        return {'status':'already_frozen','path':str(output),'sequences':len(existing['sequences'])}
    if output.exists():
        atomic_json(output.parent/'history'/(domain+'-'+digest_file(output)+'.json'),json.loads(output.read_text()))
    rows=_rows(settings);local=local_resource_hashes(settings.resource_root);entries={}
    if domain in {'interaction','objects','embodied'}:
        entries=_synthverse_sources(settings,domain,rows)
    else:
        prefix={'po':'raw/test/worldtrack/po_mini/','dr':'raw/test/worldtrack/ds_mini/',
                'adt':'raw/test/tapvid3d/adt/minival/tmp/'}[domain]
        selected=[row for row in rows if row['relative_path'].startswith(prefix)]
        if len(selected)!=50:raise Blocked('dataset_unverified','Expected 50 official sequence IDs, not a discovered file count')
        for row in selected:
            raw=settings.resource_root/row['relative_path'];expected=row['sha256'] or local.get(row['relative_path'])
            digest=verified_weight_digest(raw,expected,settings.runtime_root/'hash_audit')
            path=raw if domain!='adt' else raw.parent.parent/raw.name
            if not path.is_file():raise Blocked('dataset_not_ready','Generated RGB NPZ missing: '+str(path))
            if domain=='adt':
                sample,gt=load_sample(domain,path)
                with np.load(raw,allow_pickle=False) as reference,np.load(path,allow_pickle=False) as generated:
                    for field in ('queries_xyt','tracks_XYZ','visibility'):
                        if not np.array_equal(reference[field],generated[field],equal_nan=True):
                            raise Blocked('dataset_unverified','Generated ADT annotation mismatch: '+field)
                    if 'video_means' in reference:
                        # Official process_vid checks raw rotated RGB at atol=1e-3 before JPEG.
                        # This is a second check of lossy decoded JPEG, not the raw-RGB gate.
                        means=sample.video.astype(np.float64).mean((1,2))
                        if not np.allclose(means,reference['video_means'],atol=1.,rtol=0):
                            raise Blocked('dataset_unverified','Generated ADT RGB means differ from official source')
            entries[path.stem]={'path':path.relative_to(settings.resource_root).as_posix(),
                'source_files':[{'path':row['relative_path'],'sha256':digest}],
                'rgb_provenance':'generated annotation+means checked' if domain=='adt' else 'approved exact published NPZ hash'}
    frozen={}
    options=settings.dataset_options.get(domain,{})
    for name,entry in sorted(entries.items()):
        sample,gt=load_sample(domain,settings.resource_root/entry['path'],frame_indices=options.get('frame_indices'))
        if sample.metadata['sequence']!=name:raise ValueError('published ID and loader sequence ID differ')
        frozen[name]={**entry,'input_sha256':input_digest(sample),'gt_sha256':truth_digest(gt)}
    manifest={'format':1,'domain':domain,'sequences':frozen,'source_manifest_sha256':digest_file(settings.metadata_root/'datasets_test.tsv'),
              'loader_sha256':digest_file(Path(__file__).with_name('__init__.py')),
              'authority':'published archive/annotation or prior approved downloaded-file hashes; not self-declared formal metadata'}
    atomic_json(output,manifest)
    return {'status':'frozen','path':str(output),'sequences':len(frozen),'sha256':digest_file(output)}


def prepare_efficiency(settings,run_id,domains):
    from PIL import Image
    from ..contracts import SequenceInput
    from . import load_sample
    from ..storage import shared_input,validate_run_id
    run_id=validate_run_id(run_id)
    output=settings.runtime_root/'benchmarks'/(run_id+'.json')
    if output.exists():raise Blocked('dataset_unverified','Efficiency manifest already exists; use a new run ID to preserve frozen identities')
    candidates=[]
    for domain in domains:
        lock=index_path(settings.runtime_root,domain)
        if not lock.is_file():raise Blocked('dataset_unverified','Freeze '+domain+' before deriving efficiency inputs')
        data=json.loads(lock.read_text())
        candidates.extend((domain,key,entry) for key,entry in sorted(data['sequences'].items()))
    if len(candidates)<20:raise Blocked('dataset_not_ready','20 distinct published sequences required')
    selected=np.random.default_rng(0).choice(len(candidates),20,replace=False)
    inputs=[];entries=[]
    for index in selected:
        domain,key,entry=candidates[index]
        sample,gt=load_sample(domain,settings.resource_root/entry['path'],frame_indices=settings.dataset_options.get(domain,{}).get('frame_indices'))
        proof=verify_sample(settings,domain,settings.resource_root/entry['path'],sample,gt)
        if len(sample.video)<64:raise Blocked('dataset_not_ready','Selected public sequence has fewer than64 frames')
        video=np.stack([np.asarray(Image.fromarray(frame).resize((448,448),Image.Resampling.BICUBIC)) for frame in sample.video[:64]])
        x,y=np.meshgrid(np.linspace(0,447,32),np.linspace(0,447,16))
        queries=np.column_stack([np.zeros(512),x.ravel(),y.ravel()])
        benchmark=SequenceInput(video,queries,sample.frame_ids[:64],np.arange(512),
            {'dataset':domain,'sequence':key,'kind':'formal','target_coordinate_frame':sample.metadata['target_coordinate_frame'],
             'source_provenance':proof,'efficiency_recipe':'public64_bicubic448_grid32x16_seed0'})
        path=shared_input(settings.resource_root/'cache/flow_labeling/efficiency_inputs',benchmark)
        relative=path.relative_to(settings.resource_root).as_posix()
        inputs.append(relative);entries.append({'path':relative,'sha256':digest_file(path),'source_provenance':proof})
    manifest={'format':1,'run_id':run_id,'inputs':inputs,'entries':entries,'warmups':5,'frames':64,'hw':[448,448],'queries':512,
              'authority':'derived from frozen public datasets; no self-declared formal bundles'}
    atomic_json(output,manifest)
    return {'status':'frozen','manifest':str(output),'sha256':digest_file(output),'sequences':20}


def verify_benchmark_manifest(settings,path):
    from ..storage import validate_run_id
    path=Path(path);data=json.loads(path.read_text());run_id=validate_run_id(data['run_id'])
    registered=settings.runtime_root/'benchmarks'/(run_id+'.json')
    if not registered.is_file() or digest_file(registered)!=digest_file(path):
        raise Blocked('dataset_unverified','Benchmark manifest is not registered from frozen published data')
    if len(data.get('entries',[]))!=20:raise Blocked('dataset_unverified','20 registered input artifacts required')
    for entry in data['entries']:
        input_path=Path(entry['path']) if Path(entry['path']).is_absolute() else settings.resource_root/entry['path']
        if digest_file(input_path)!=entry['sha256']:raise Blocked('dataset_unverified','Benchmark RGB/query bundle changed')
        proof=entry['source_provenance'];lock=index_path(settings.runtime_root,proof['domain'])
        if not lock.is_file() or digest_file(lock)!=proof['manifest_sha256']:
            raise Blocked('dataset_unverified','Source published-data manifest changed')
    return data,digest_file(registered)
