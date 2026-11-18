"""Logical multimodal scenes assembled across independent published training shards."""
import csv
import hashlib
import json
from pathlib import Path,PurePosixPath
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image
import yaml
from .splits import split_scene_groups,sampling_recipe
from ..storage import atomic_json


def assemble_scenes(shards):
    scenes={}
    for shard in shards:
        category=shard['category']
        with Path(shard['member_index']).open(encoding='utf8') as handle:
            for line in handle:
                item=json.loads(line);p=PurePosixPath(item['member'])
                if p.suffix=='.npy' and p.stem==p.parent.name:
                    original=p.parent.as_posix();kind='annotation';frame=None
                elif p.parent.name=='frames' and p.suffix.lower()=='.png':
                    original=p.parent.parent.as_posix()
                    if p.stem.isdigit():kind='rgb';frame=str(int(p.stem))
                    elif p.stem.endswith('_depth') and p.stem[:-6].isdigit():kind='depth';frame=str(int(p.stem[:-6]))
                    elif p.stem.endswith('_sem') and p.stem[:-4].isdigit():kind='segmentation';frame=str(int(p.stem[:-4]))
                    else:continue
                else:continue
                key=category+':'+original
                scene=scenes.setdefault(key,{'id':key,'category':category,'source':'InternRobotics/SynthVerse@97273f51ae8ece58774706e1b327286122524946',
                    'original_scene':original,'group_id':key,'grouping':'published logical scene; session IDs not released',
                    'rgb':{},'depth':{},'segmentation':{},'rgb_sha256':{},'depth_sha256':{},'segmentation_sha256':{},'shards':[]})
                if kind=='annotation':
                    if 'annotation_sha256' in scene and scene['annotation_sha256']!=item['sha256']:raise ValueError('conflicting original scene annotations across shards: '+key)
                    scene['annotation']=item['path'];scene['annotation_sha256']=item['sha256']
                else:
                    hashes=scene[kind+'_sha256']
                    if frame in hashes and hashes[frame]!=item['sha256']:raise ValueError('conflicting '+kind+' frame across shards: '+key)
                    scene[kind].setdefault(frame,item['path']);hashes[frame]=item['sha256']
                if shard['directory'] not in scene['shards']:scene['shards'].append(shard['directory'])
    for scene in scenes.values():
        ordered=sorted(scene['rgb_sha256'],key=int)
        scene['video_fingerprint']=hashlib.sha256(''.join(scene['rgb_sha256'][frame] for frame in ordered).encode()).hexdigest()
        scene['frames']=len(ordered)
        scene['source_namespace']=scene['category']+':'+scene['original_scene'].split('/')[0]
    # Exact same video/annotation across namespaces is one split group, not two scenes merged by short ID.
    parents={key:key for key in scenes};seen={}
    def group(key):
        while parents[key]!=key:
            parents[key]=parents[parents[key]];key=parents[key]
        return key
    for scene in scenes.values():
        fingerprints=[]
        if scene.get('annotation_sha256'):fingerprints.append(('annotation',scene['annotation_sha256']))
        if scene['rgb']:fingerprints.append(('video',scene['video_fingerprint']))
        for fingerprint in fingerprints:
            if fingerprint in seen:
                a,b=group(scene['id']),group(seen[fingerprint]);parents[max(a,b)]=min(a,b)
            else:seen[fingerprint]=scene['id']
    for scene in scenes.values():scene['group_id']=group(scene['id'])
    return [scenes[key] for key in sorted(scenes)]


def _annotations(path,max_bytes=8*1024**3):
    if Path(path).suffix=='.npz':
        with np.load(path,allow_pickle=False) as data:return {key:data[key] for key in data.files}
    with tempfile.TemporaryDirectory(prefix='flow_labeling-training-numeric-') as temporary:
        target=Path(temporary)/'annotation.npz'
        subprocess.run([sys.executable,'-I',str(Path(__file__).with_name('safe_npy.py')),str(path),str(target),str(max_bytes)],
                       check=True,capture_output=True,text=True,timeout=600,stdin=subprocess.DEVNULL)
        with np.load(target,allow_pickle=False) as data:return {key:data[key] for key in data.files}


def read_training_clip(resource_root,scene,start=0,length=24,point_indices=None):
    root=Path(resource_root);data=_annotations(root/scene['annotation'])
    required={'intrinsics','matrix_world','traj_3d','coords','occluded','depth_range'}
    if not required.issubset(data):raise ValueError('training annotation fields differ from verified SynthVerse schema')
    total=len(data['traj_3d'])
    if start<0 or length<=0:raise ValueError('training clip start/length must be nonnegative/positive')
    frames=list(range(start,min(start+length,total)))
    if not frames:raise ValueError('empty training clip')
    visible=~data['occluded'][frames].astype(bool)
    if point_indices is None:
        eligible=np.flatnonzero(visible.any(0))
        ids=np.sort(np.random.default_rng(0).choice(eligible,min(512,len(eligible)),replace=False))
    else:ids=np.asarray(point_indices,int)
    if not len(ids) or np.any(ids<0) or np.any(ids>=data['traj_3d'].shape[1]):raise ValueError('no valid training point selection')
    for frame in frames:
        if str(frame) not in scene['rgb'] or str(frame) not in scene['depth']:raise ValueError('training scene is missing a required real frame')
    rgb=np.stack([np.asarray(Image.open(root/scene['rgb'][str(i)]).convert('RGB')) for i in frames])
    depth16=np.stack([np.asarray(Image.open(root/scene['depth'][str(i)])) for i in frames])
    from ..geometry import transform_points
    world=data['traj_3d'][frames][:,ids];xy=data['coords'][frames][:,ids]
    c2w=data['matrix_world'][frames];intrinsics=data['intrinsics'][frames]
    camera=transform_points(world,np.linalg.inv(c2w))
    projected=np.einsum('tij,tnj->tni',intrinsics,camera)
    pixels=projected[...,:2]/np.maximum(projected[...,2:],1e-8)
    mask=visible[:,ids]&np.isfinite(camera).all(-1)&(camera[...,2]>0)
    reprojection=float(np.median(np.linalg.norm(pixels-xy,axis=-1)[mask])) if mask.any() else float('inf')
    if not np.isfinite(reprojection) or reprojection>1.:raise ValueError('training OpenCV C2W convention failed GT reprojection validation')
    low,high=np.asarray(data['depth_range'],float)
    if not np.isfinite([low,high]).all() or low>=high:raise ValueError('invalid training depth range')
    result={'rgb':rgb,'depth_encoded':depth16,'depth_range':data['depth_range'],
            'depth':low+depth16.astype(np.float32)*(high-low)/65535.,'depth_definition':'published uint16 linear-range values; no ray-distance-to-z conversion',
            'tracks_world':world,'tracks_camera':camera,'coords':xy,'visibility':visible[:,ids],'intrinsics':intrinsics,
            'camera_to_world':c2w,'camera_convention':'OpenCV C2W verified by GT reprojection',
            'median_reprojection_pixels':reprojection,'frame_ids':np.asarray(frames),'point_ids':ids}
    if all(str(i) in scene['segmentation'] for i in frames):
        result['segmentation']=np.stack([np.asarray(Image.open(root/scene['segmentation'][str(i)])) for i in frames])
    return result


def build_training_indices(settings):
    with (settings.metadata_root/'resource_manifest.json').open() as handle:manifest=json.load(handle)
    shards=[]
    for row in manifest['resources']:
        if row['group']!='train':continue
        p=PurePosixPath(row['filename']);category=p.parts[0]
        stem=p.name.removesuffix('.tar.gz').removesuffix('.tar')
        directory=settings.resource_root/'raw/train/synthverse'/category/stem
        marker=directory/'.complete.json'
        if not marker.is_file():raise ValueError('training archive not prepared: '+str(directory))
        record=json.loads(marker.read_text())
        if record['revision']!=row['revision'] or record['sha256']!=row['sha256']:raise ValueError('training extraction version mismatch')
        shards.append({'directory':str(directory),'category':category,'member_index':str(directory/'.members.jsonl')})
    if len(shards)!=139:raise ValueError('selected training source must include all139 shards')
    scenes=assemble_scenes(shards)
    # Exclude only confirmed duplicates, never cross-domain short numeric IDs.
    from .prepare import resources
    test_shards=[]
    for row in resources(settings,['test_sv']):
        p=PurePosixPath(row['filename']);stem=p.name.removesuffix('.tar.gz').removesuffix('.tar')
        d=settings.resource_root/'raw/test/synthverse'/p.parts[0]/stem
        marker=d/'.complete.json'
        if not marker.is_file() or not (d/'.members.jsonl').is_file():raise ValueError('prepare all public-test archives before training duplicate exclusion: '+str(d))
        record=json.loads(marker.read_text())
        if record.get('revision')!=row['revision'] or record.get('sha256')!=row['sha256']:raise ValueError('public-test extraction version mismatch')
        test_shards.append({'directory':str(d),'category':p.parts[0],'member_index':str(d/'.members.jsonl')})
    test_scenes=assemble_scenes(test_shards)
    fingerprints={x['video_fingerprint'] for x in test_scenes if x['rgb']}
    test_annotations={x['annotation_sha256'] for x in test_scenes if x.get('annotation_sha256')}
    excluded=[];eligible=[]
    for scene in scenes:
        if not scene.get('annotation') or not scene['rgb']:
            excluded.append({**scene,'reason':'selected shards do not contain a complete annotation/RGB scene'});continue
        if scene['video_fingerprint'] in fingerprints or scene['annotation_sha256'] in test_annotations:
            excluded.append({**scene,'reason':'confirmed exact public-test duplicate'});continue
        ids=sorted(map(int,scene['rgb']))
        if ids!=list(range(len(ids))):
            excluded.append({**scene,'reason':'selected shards leave a gap in published frame IDs'});continue
        eligible.append(scene)
    train,val=split_scene_groups(eligible)
    target=settings.resource_root/'indices';target.mkdir(parents=True,exist_ok=True)
    for name,rows in [('scenes',eligible),('train',train),('val',val),('excluded_training_scenes',excluded)]:
        path=target/(name+'.jsonl')
        with path.open('w',encoding='utf8') as handle:
            for row in rows:handle.write(json.dumps(row,ensure_ascii=False)+'\n')
    (target/'sampling.yaml').write_text(yaml.safe_dump(sampling_recipe(),sort_keys=False),encoding='utf8')
    summary={'shards':len(shards),'scenes':len(eligible),'train_scenes':len(train),'val_scenes':len(val),'excluded':len(excluded),
        'train_groups':len({x['group_id'] for x in train}),'val_groups':len({x['group_id'] for x in val}),
        'train_frames':sum(x['frames'] for x in train),'val_frames':sum(x['frames'] for x in val),
        'category_counts':{c:{'train':sum(x['category']==c for x in train),'val':sum(x['category']==c for x in val),
            'train_frames':sum(x['frames'] for x in train if x['category']==c),'val_frames':sum(x['frames'] for x in val if x['category']==c)} for c in ('hand','embodied','articulated','garments')},
        'group_intersection':sorted({x['group_id'] for x in train}&{x['group_id'] for x in val}),
        'sampling':sampling_recipe(),'indices':str(target),'session_provenance':'only published original scene IDs available; no unreleased session isolation claimed'}
    if summary['group_intersection']:raise ValueError('train/val group leakage')
    atomic_json(target/'training_summary.json',summary)
    return summary
