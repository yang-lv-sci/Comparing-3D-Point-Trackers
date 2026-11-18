"""Actual file digests. Disk records are audit output, not a trusted restart cache."""
import hashlib
from pathlib import Path
from .inference.adapters.base import Blocked
from .storage import atomic_json,digest_file

_VERIFIED={}


def verified_weight_digest(path,expected,cache_root=None):
    path=Path(path)
    if not path.is_file() or not expected:
        raise Blocked('missing_integrity_record','File or approved hash missing: '+str(path))
    stat=path.stat()
    identity=(str(path.resolve()),stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
    # Rehash on the first use of each process; ctime catches same-size replacement
    # whose mtime was preserved. Never trust a disk cache based only on mtime.
    digest=_VERIFIED.get(identity)
    if digest is None:
        digest=digest_file(path);_VERIFIED[identity]=digest
    if digest!=expected:
        raise Blocked('integrity_mismatch','File hash mismatch: '+str(path))
    if cache_root is not None:
        key=hashlib.sha256(str(path.resolve()).encode()).hexdigest()
        atomic_json(Path(cache_root)/(key+'.json'),{'path':str(path),'sha256':digest,'stat':list(identity[1:]),'trust':'audit only; fresh process rehashes'})
    return digest


def local_resource_hashes(resource_root):
    path=Path(resource_root)/'_download_status/LOCAL_SHA256SUMS.txt'
    if not path.is_file():return {}
    result={}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        digest,relative=line.split(None,1)
        result[relative.strip().lstrip('*').replace('\\','/')]=digest
    return result
