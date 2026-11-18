"""Validate the actual scorer against the pinned Git/blob identity before import."""
import hashlib
import json
from pathlib import Path
import subprocess
from ..inference.adapters.base import Blocked
from ..implementation_identity import implementation_digest
from ..storage import digest_file

COMMITS={'adt':'c2cbab81cc06092b5f05bfe2da7bfec54e2079c9',
         'interaction':'4cb7e69a1687f67d56ec3e506768f51f2c581b46','objects':'4cb7e69a1687f67d56ec3e506768f51f2c581b46',
         'embodied':'4cb7e69a1687f67d56ec3e506768f51f2c581b46','po':'e0e1a76a1681bbdc88a9fa7f0231ffb68c261cc7','dr':'e0e1a76a1681bbdc88a9fa7f0231ffb68c261cc7'}


def verify_scorer(source,domain):
    source=Path(source);content=source.read_bytes()
    actual=hashlib.sha1(b'blob '+str(len(content)).encode()+bytes([0])+content).hexdigest()
    for root in source.parents:
        relative=source.relative_to(root).as_posix()
        if (root/'.git').exists():
            command=['git','-C',str(root),'rev-parse',COMMITS[domain]+':'+relative]
            result=subprocess.run(command,capture_output=True,text=True,timeout=20)
            if result.returncode or result.stdout.strip()!=actual:
                raise Blocked('scorer_unverified','Scorer differs from pinned Git blob')
            return digest_file(source)
        if (root/'.source.json').is_file():
            lock=json.loads((root/'.source.json').read_text())
            if lock.get('commit')!=COMMITS[domain] or lock.get('files',{}).get(relative)!=actual:
                raise Blocked('scorer_unverified','Scorer differs from pinned source manifest')
            return digest_file(source)
    raise Blocked('scorer_unverified','No fixed source identity for scorer')


def scorer_path(domain,runtime_root=None):
    root=Path(runtime_root or Path.home()/'.cache/flow_labeling')
    if domain in {'po','dr'}:
        candidates=[root/'git_source/arrow/src/arrow/eval/metrics/tracking.py',root/'snapshots/arrow'/('arrow-'+COMMITS[domain])/'src/arrow/eval/metrics/tracking.py']
        return next((p for p in candidates if p.is_file()),candidates[0])
    from .official import _source
    return _source(domain,root)


def scoring_signature(prediction_sha256,gt_sha256,recipe_sha256):
    payload={'prediction_sha256':prediction_sha256,'gt_sha256':gt_sha256,'recipe_sha256':recipe_sha256}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def recipe_digest(domain,runtime_root=None,metrics=None):
    from .selection import COST,metric_selection
    base=Path(__file__).parent
    if metrics is not None and set(metric_selection(metrics))<=set(COST):
        payload={'protocol':'recorded_inference_cost','metrics':sorted(metrics),
                 'reader_sha256':implementation_digest(base/'protocols.py')}
        return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    source=scorer_path(domain,runtime_root)
    source_sha=verify_scorer(source,domain)
    shared=['protocols.py','official.py','worldtrack.py','worldtrack_worker.py','diagnostics.py','selection.py']
    payload={'domain':domain,'source_sha256':source_sha,'source_commit':COMMITS[domain],
             'bridge':{name:implementation_digest(base/name) for name in shared},
             'alignment':'median','tapvid_intrinsic_short_side':256,'query_mask':'all' if domain=='adt' else 'dataset_native'}
    if metrics is not None:
        from .selection import metric_selection
        payload['selected_metrics']=sorted(metric_selection(metrics))
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
