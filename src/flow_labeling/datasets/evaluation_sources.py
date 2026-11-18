"""Audited publisher releases and frozen evaluation sets, never inferred from a folder label."""
import json
import hashlib
from pathlib import Path,PurePosixPath
from ..config import PROJECT_ROOT,resolve_path
from ..storage import digest_file
from ..suite import UniqueLoader
import yaml


def _public_path(value,prefixes):
    path=PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or '\\' in value or not value.startswith('raw/test/'):
        raise ValueError('non-public or unsafe evaluation path: '+value)
    if not any(value.startswith(prefix) for prefix in prefixes):raise ValueError('path not in approved public source: '+value)
    return path


def audited_sequences(settings,domain,manifest_sha256):
    path=settings.runtime_root/'datasets'/(domain+'.json')
    if not path.is_file():raise ValueError('missing frozen public evaluation index: '+domain)
    payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=manifest_sha256:
        raise ValueError('frozen public evaluation identity differs from audited set: '+domain)
    return json.loads(payload)


def audit_evaluation_sources(settings,domains,*,lock_path=None):
    lock_path=Path(lock_path or PROJECT_ROOT/'configs/datasets.lock.yaml')
    lock=yaml.load(lock_path.read_text(encoding='utf8'),Loader=UniqueLoader)
    manifest_sha=digest_file(settings.metadata_root/'datasets_test.tsv')
    if manifest_sha!=lock['test_manifest_sha256']:raise ValueError('public source manifest identity changed; re-audit required')
    result={}
    for domain in domains:
        if domain not in lock['domains']:raise ValueError('domain has no audited public evaluation identity: '+domain)
        approved=lock['domains'][domain]
        if approved['role']!='evaluation':raise ValueError('training/validation-for-model-selection role cannot be public evaluation: '+domain)
        if approved.get('enabled',True) is not True:raise ValueError('public dataset source is unresolved: '+domain+'; '+approved.get('reason','requires source audit'))
        frozen=audited_sequences(settings,domain,approved['frozen_manifest_sha256'])
        if frozen.get('domain')!=domain or frozen.get('source_manifest_sha256')!=manifest_sha:
            raise ValueError('frozen source manifest identity mismatch: '+domain)
        if len(frozen['sequences'])!=approved['expected_sequences']:raise ValueError('public sequence count differs from approved release: '+domain)
        root=settings.resource_root/approved['input_root']
        _public_path(approved['input_root']+'/',[approved['input_root']+'/'])
        expected_root=settings.resource_root.resolve()/approved['input_root']
        if root.resolve()!=expected_root:raise ValueError('public dataset root must not redirect: '+domain)
        options=settings.dataset_options.get(domain,{})
        override=options.get('path')
        if override is not None and resolve_path(override).resolve()!=expected_root:
            raise ValueError('public dataset path override differs from audited root: '+domain)
        frames=options.get('frame_indices')
        if frames is not None and not (domain in {'po','dr'} and frames==list(range(64))):
            raise ValueError('frame_indices override differs from fixed public protocol: '+domain)
        for key,entry in frozen['sequences'].items():
            relative=_public_path(entry['path'],[approved['input_root']+'/'])
            sample=settings.resource_root/relative
            if not sample.resolve().is_relative_to(expected_root):
                raise ValueError('public input symlink redirects outside approved evaluation root: '+key)
            if not sample.is_file():raise ValueError('missing audited public input: '+key)
            if not entry.get('source_files'):raise ValueError('public input lacks publisher source identity: '+key)
            for source in entry['source_files']:_public_path(source['path'],approved['source_prefixes'])
        result[domain]={key:approved[key] for key in ('role','publisher_split','repo_id','revision','expected_sequences','paper_match','evidence')}
        result[domain].update(frozen_manifest_sha256=approved['frozen_manifest_sha256'],
                              test_manifest_sha256=manifest_sha,source_lock_sha256=digest_file(lock_path))
    overlap=audit_training_overlap(settings,domains)
    for row in result.values():row['local_training_overlap_audit']=overlap
    return result


def audit_training_overlap(settings,domains):
    """Exact identity check, not a claim about unseen rendering or authors' training history."""
    annotations=set();videos=set()
    for domain in domains:
        manifest=json.loads((settings.runtime_root/'datasets'/(domain+'.json')).read_text())
        for entry in manifest['sequences'].values():
            frames=[]
            for item in entry['source_files']:
                p=PurePosixPath(item['path'])
                if p.suffix in ('.npy','.npz'):annotations.add(item['sha256'])
                if p.suffix.lower()=='.png' and p.stem.isdigit() and p.parent.name=='frames':
                    frames.append((int(p.stem),item['sha256']))
            if frames:videos.add(hashlib.sha256(''.join(sha for _,sha in sorted(frames)).encode()).hexdigest())
    result={'train_scenes':0,'val_scenes':0,'exact_public_overlaps':0,'scope':'exact published annotation or ordered RGB fingerprints; authors training history unknown'}
    for split in ('train','val'):
        path=settings.resource_root/'indices'/(split+'.jsonl')
        if not path.is_file():
            result[split+'_index_status']='not_present';continue
        result[split+'_index_sha256']=digest_file(path)
        with path.open(encoding='utf8') as handle:
            for line in handle:
                scene=json.loads(line);result[split+'_scenes']+=1
                if scene.get('annotation_sha256') in annotations or scene.get('video_fingerprint') in videos:
                    raise ValueError('local '+split+' overlaps public evaluation identity: '+scene['id'])
    return result
