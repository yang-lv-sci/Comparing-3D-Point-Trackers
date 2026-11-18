"""Local-only source extraction. Standard TAR readers handle PAX/GNU and plain hand TARs."""
import argparse
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import tarfile
import time
from ..storage import atomic_json


def _target(directory,name):
    relative=PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('archive member escapes extraction root: '+name)
    target=directory.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(directory.resolve()):raise ValueError('archive target escapes extraction root')
    return target


def extract_resource(row,resource_root,reserve_bytes=0):
    root=Path(resource_root);source=root/row['relative_path']
    from ..integrity import verified_weight_digest,local_resource_hashes
    expected=row.get('sha256') or local_resource_hashes(root).get(row['relative_path'])
    source_sha256=verified_weight_digest(source,expected)
    category=PurePosixPath(row['filename']).parts[0]
    stem=Path(row['filename']).name.removesuffix('.tar.gz').removesuffix('.tar')
    base='raw/train/synthverse' if row['group']=='train' else 'raw/test/synthverse'
    directory=root/base/category/stem;marker=directory/'.complete.json'
    identity={'revision':row['revision'],'sha256':row['sha256'],'archive':row['filename']}
    if marker.is_file():
        old=json.loads(marker.read_text())
        if old.get('sha256')!=row['sha256'] or old.get('revision')!=row['revision']:raise ValueError('existing extraction belongs to another source version')
        return {**old,'directory':str(directory),'status':'complete'}
    owner=directory/'.extracting.json'
    if directory.exists() and any(directory.iterdir()) and not owner.is_file():raise FileExistsError('nonempty target is not owned by this extraction: '+str(directory))
    if owner.is_file() and json.loads(owner.read_text())!=identity:raise ValueError('partial extraction version mismatch')
    directory.mkdir(parents=True,exist_ok=True);atomic_json(owner,identity)
    files=0;total=0;start=time.perf_counter()
    manifest=directory/'.members.jsonl'
    with manifest.open('w',encoding='utf8') as index,tarfile.open(source,'r|*',bufsize=4*1024*1024) as tar:
        for member in tar:
            target=_target(directory,member.name)
            if member.isdir():target.mkdir(parents=True,exist_ok=True);continue
            if not member.isfile() or member.issym() or member.islnk():raise ValueError('only regular archive members are accepted: '+member.name)
            if shutil.disk_usage(root).free < member.size+reserve_bytes:raise OSError('insufficient free space for '+member.name+' while preserving reserve')
            target.parent.mkdir(parents=True,exist_ok=True)
            digest=hashlib.sha256()
            with tar.extractfile(member) as reader,target.open('wb') as writer:
                for block in iter(lambda:reader.read(4*1024*1024),b''):
                    writer.write(block);digest.update(block)
            files+=1;total+=member.size
            index.write(json.dumps({'member':member.name,'path':target.relative_to(root).as_posix(),'bytes':member.size,'sha256':digest.hexdigest()},ensure_ascii=False)+'\n')
    record={**identity,'source_actual_sha256':source_sha256,'files':files,'uncompressed_bytes':total,'seconds':time.perf_counter()-start,'directory':str(directory),'status':'complete'}
    atomic_json(marker,record)
    return record


def resources(settings,groups):
    manifest=json.loads((settings.metadata_root/'resource_manifest.json').read_text())
    return [row for row in manifest['resources'] if row['group'] in groups]


def prepare_archives(settings,groups,reserve_bytes=100*1024**3):
    rows=resources(settings,groups);results=[]
    output=settings.resource_root/'indices'/('preparation_archives-'+'-'.join(groups)+'.json')
    for number,row in enumerate(rows,1):
        record=extract_resource(row,settings.resource_root,reserve_bytes)
        results.append(record);atomic_json(output,{'completed':len(results),'total':len(rows),'archives':results})
        print(json.dumps({'stage':'extract','completed':number,'total':len(rows),'archive':row['relative_path'],
                         'files':record['files'],'bytes':record['uncompressed_bytes']},ensure_ascii=False),flush=True)
    return results


def prepare_data(settings,scope='all',execute=False):
    rows=resources(settings,['train','test_sv'])
    plan={'scope':scope,'training_archives':sum(r['group']=='train' for r in rows) if scope in ('all','train') else 0,
          'synthverse_test_archives':sum(r['group']=='test_sv' for r in rows) if scope in ('all','test') else 0,
          'adt_source_sequences':45 if scope in ('all','test') else 0,'adt_output_clips':50 if scope in ('all','test') else 0,
          'resource_root':str(settings.resource_root),'preserve_archives':True,'executed':False}
    if not execute:return plan
    output=dict(plan,executed=True)
    if scope in ('all','test'):
        output['public_archives']=prepare_archives(settings,['test_sv'])
        from .adt_prepare import prepare_adt
        output['adt']=prepare_adt(settings,execute=True)
        from .provenance import freeze_dataset
        output['test_indices']={domain:freeze_dataset(settings,domain) for domain in ('adt','interaction','objects','embodied','po','dr')}
    if scope in ('all','train'):
        output['train_archives']=prepare_archives(settings,['train'])
        from .training_data import build_training_indices
        output['training']=build_training_indices(settings)
    atomic_json(settings.resource_root/'indices'/('data_preparation-'+scope+'.json'),output)
    return output


if __name__=='__main__':
    from ..config import Settings
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--groups',nargs='+',default=['test_sv','train'])
    a=p.parse_args();prepare_archives(Settings.from_file(a.config),a.groups)
