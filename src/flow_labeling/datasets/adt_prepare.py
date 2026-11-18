"""Offline ADT generation from the already downloaded 45 source sequences."""
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import subprocess
import tempfile
import zipfile
from ..storage import atomic_json


def stage_sequence(resource_root,components,workspace):
    root=Path(resource_root);target=Path(workspace)/components[0]['sequence']
    target.mkdir(parents=True,exist_ok=False)
    for item in components:
        source=root/item['path']
        if item['group']=='main_vrs':
            os.link(source,target/'video.vrs');continue
        with zipfile.ZipFile(source) as archive:
            for member in archive.infolist():
                relative=PurePosixPath(member.filename)
                if relative.is_absolute() or '..' in relative.parts:raise ValueError('ADT archive member escapes sequence directory')
                if (member.external_attr>>16)&0o170000==0o120000:raise ValueError('ADT ZIP symlink is not a regular data component')
                output=target.joinpath(*relative.parts)
                if member.is_dir():output.mkdir(parents=True,exist_ok=True);continue
                output.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(member) as reader,output.open('wb') as writer:shutil.copyfileobj(reader,writer,4*1024*1024)
    return target


def prepare_adt(settings,execute=False,limit_sequences=None):
    status=json.loads((settings.resource_root/'_adt_download_status/status.json').read_text())
    if not status['finished'] or status['completed_sequences']!=45:raise ValueError('All45 ADT source sequences must be downloaded and verified')
    destination=settings.resource_root/'raw/test/tapvid3d/adt/minival'
    reference=destination/'_reference';reference.mkdir(parents=True,exist_ok=True) if execute else None
    sequences=sorted({item['sequence'] for item in status['resources']})
    if limit_sequences:sequences=sequences[:limit_sequences]
    if not execute:return {'sequences':len(sequences),'destination':str(destination),'mode':'local generation; no download'}
    python=settings.runtime_root/'envs/data_adt/bin/python'
    tapnet=settings.runtime_root/'git_source/tapnet'
    workspace_root=settings.resource_root/'cache/flow_labeling/adt_work';workspace_root.mkdir(parents=True,exist_ok=True)
    existing_file=settings.resource_root/'indices/adt_preparation.json'
    existing=json.loads(existing_file.read_text()).get('clips',[]) if existing_file.is_file() else []
    results=[]
    for sequence in sequences:
        completed=[row for row in existing if row['sequence']==sequence]
        if completed and all(Path(row['rgb_npz']).is_file() and Path(row['reference']).is_file() for row in completed):
            results.extend(completed);continue
        components=[item for item in status['resources'] if item['sequence']==sequence]
        with tempfile.TemporaryDirectory(prefix=sequence+'-',dir=workspace_root) as temporary:
            staged=stage_sequence(settings.resource_root,components,temporary)
            request={'adt_base':str(staged.parent),'sequence':sequence,'annotation_root':str(destination/'tmp'),
                'output_root':str(destination),'reference_root':str(reference),'tapnet_source':str(tapnet)}
            request_path=Path(temporary)/'request.json';atomic_json(request_path,request)
            worker=Path(__file__).with_name('adt_prepare_worker.py')
            log_dir=settings.resource_root/'indices/adt_generation_logs';log_dir.mkdir(parents=True,exist_ok=True)
            with (log_dir/(sequence+'.log')).open('w') as log:
                completed=subprocess.run([str(python),'-I',str(worker),str(request_path)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','HF_HUB_OFFLINE':'1'},timeout=6*3600)
            if completed.returncode:raise RuntimeError('ADT generation failed for '+sequence+'; see '+str(log_dir/(sequence+'.log')))
            output=json.loads((Path(temporary)/'result.json').read_text());results.extend(output['clips'])
            atomic_json(settings.resource_root/'indices/adt_preparation.json',{'completed_sequences':len({r['sequence'] for r in results}),'clips':results})
            print(json.dumps({'stage':'adt','source':sequence,'generated_clips':len(output['clips']),'total_clips':len(results)}),flush=True)
    return {'sequences':len(sequences),'clips':len(results),'destination':str(destination)}


if __name__=='__main__':
    import argparse
    from ..config import Settings
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--limit-sequences',type=int)
    a=p.parse_args();prepare_adt(Settings.from_file(a.config),execute=True,limit_sequences=a.limit_sequences)
