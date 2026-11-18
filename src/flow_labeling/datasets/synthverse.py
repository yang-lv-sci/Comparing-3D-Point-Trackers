"""Published SynthVerse benchmark sequences: numeric annotation and RGB frames.

matrix_world is OpenCV C2W in these released benchmarks (validated against coords),
not the Blender convention used by some other Kubric training releases.
"""
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image
from ..contracts import SequenceInput,GroundTruth
from ..geometry import transform_points


def _annotation(path):
    if path.suffix=='.npz':
        with np.load(path,allow_pickle=False) as data:return {k:data[k] for k in data.files}
    # Explicitly authorized restricted NumPy globals, in a separate isolated process.
    with tempfile.TemporaryDirectory(prefix='flow_labeling-numeric-') as temporary:
        output=Path(temporary)/'annotation.npz'
        subprocess.run([sys.executable,'-I',str(Path(__file__).with_name('safe_npy.py')),str(path),str(output)],
            check=True,capture_output=True,text=True,timeout=120)
        with np.load(output,allow_pickle=False) as data:return {k:data[k] for k in data.files}


def load_synthverse(domain,path):
    path=Path(path); data=_annotation(path)
    required={'traj_3d','matrix_world','intrinsics','coords','occluded'}
    if not required.issubset(data):raise ValueError('SynthVerse required annotation fields missing')
    frame_paths=sorted(p for p in (path.parent/'frames').glob('*.png') if p.stem.isdigit())
    if len(frame_paths)!=len(data['traj_3d']):raise ValueError('SynthVerse RGB/trajectory frame mismatch or RGB not extracted')
    video=np.stack([np.asarray(Image.open(p).convert('RGB')) for p in frame_paths])
    world=np.asarray(data['traj_3d'],float); K=np.asarray(data['intrinsics'],float); c2w=np.asarray(data['matrix_world'],float)
    xy=np.asarray(data['coords'],float); visible=~np.asarray(data['occluded'],bool)
    if world.ndim!=3 or world.shape[-1]!=3 or xy.shape!=world.shape[:2]+(2,) or visible.shape!=world.shape[:2]:
        raise ValueError('SynthVerse trajectory schema mismatch')
    camera=transform_points(world,np.linalg.inv(c2w))
    projection=np.einsum('tij,tnj->tni',K,camera)
    projected_xy=projection[...,:2]/np.maximum(projection[...,2:],1e-8)
    positive=visible&np.isfinite(camera).all(-1)&(camera[...,2]>0)
    if not positive.any() or np.median(np.linalg.norm(projected_xy-xy,axis=-1)[positive])>1.:
        raise ValueError('SynthVerse OpenCV C2W convention failed GT reprojection validation')
    t,h,w,_=video.shape
    in_frame=np.isfinite(xy).all(-1)&(xy[...,0]>=-.5)&(xy[...,0]<=w-.5)&(xy[...,1]>=-.5)&(xy[...,1]<=h-.5)
    visible &= in_frame&np.isfinite(camera).all(-1)
    eligible=np.flatnonzero(visible.any(0))
    selected=np.sort(np.random.default_rng(0).choice(eligible,min(512,len(eligible)),replace=False))
    if not len(selected):raise ValueError('no visible queryable trajectories')
    first=visible[:,selected].argmax(0)
    queries=np.column_stack([first,xy[first,selected]])
    sample=SequenceInput(video,queries,np.arange(t),selected,
        {'dataset':domain,'sequence':path.parent.name,'target_coordinate_frame':'camera','kind':'unverified','query_sampling_seed':0})
    gt=GroundTruth(camera[:,selected],visible[:,selected],K,
        metadata={'coordinate_frame':'camera','units':'dataset_native','source':str(path),
                  'K_protocol':'TAPIP3D isotropic smallest-side256','matrix_world':'OpenCV_c2w_verified_by_reprojection',
                  'camera0_from_camera':np.linalg.inv(c2w[0])@c2w})
    return sample,gt
