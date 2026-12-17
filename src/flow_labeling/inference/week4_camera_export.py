"""Store model-only geometry by query anchor/direction. No change to sampled XYZ."""
from pathlib import Path
import numpy as np
from .camera_geometry import check_intrinsics, check_poses, single_camera


def capture_arc(adapter, rows, anchor):
    from .adapters.base import cpu_numpy
    k=np.stack([single_camera(cpu_numpy(row['intrinsic']), 3) for row in rows])
    pose=np.stack([single_camera(cpu_numpy(row['extrinsic']), 4) for row in rows])
    adapter.week4_cameras.append((int(anchor),np.arange(len(rows)),k,pose))


def capture_t4(adapter, indices, pose):
    from .adapters.base import cpu_numpy
    normalized=single_camera(cpu_numpy(adapter.model.week4_endpoint_K), 3).copy()
    adapter.week4_cameras.append((int(indices[0]),indices.copy(),normalized,cpu_numpy(pose).copy()))


def _save_branches(path, adapter, sample, pred, model):
    rows = adapter.week4_cameras
    if not rows:
        raise ValueError('missing native camera branches')
    h,w=sample.video.shape[1:3];ph,pw=pred.metadata['native_padding']
    anchors=np.array([a for a,_,_,_ in rows]);frames=np.concatenate([i for _,i,_,_ in rows])
    poses=np.concatenate([pose for _,_,_,pose in rows]);offsets=np.cumsum([0]+[len(i) for _,i,_,_ in rows])
    times=np.unique(sample.queries[:,0]).astype(int)
    if not np.array_equal(np.unique(anchors),times) or poses.shape!=(len(frames),4,4):
        raise ValueError('camera anchor or pose coverage mismatch')
    if model=='4rc':
        if len(times)!=len(rows) or any(not np.array_equal(i,np.arange(len(sample.video))) for _,i,_,_ in rows):
            raise ValueError('missing 4RC camera frame')
        K=np.concatenate([k for _,_,k,_ in rows]);use=np.ones(len(frames),bool)
    elif model=='track4world':
        directions=pred.metadata['native_anchor_directions']
        if len(rows)!=len(directions) or any(a!=d['anchor'] or i.tolist()!=d['input_frames'] for (a,i,_,_),d in zip(rows,directions)):
            raise ValueError('directional camera order mismatch')
        K=np.concatenate([np.broadcast_to(k,(len(i),3,3)) for _,i,k,_ in rows])
        K=np.diag([w+pw,h+ph,1])@K
        use=np.concatenate([np.isin(d['input_frames'],d['target_frames']) for d in directions])
    else:raise ValueError('unexpected camera model')
    check_poses(poses)
    check_intrinsics(K)
    if K.shape!=(len(frames),3,3):
        raise ValueError('invalid model camera geometry')
    with path.open('xb') as stream:
        np.savez_compressed(stream,model=model,frame_ids=sample.frame_ids,rgb_hw=[h,w],model_input_hw=[h+ph,w+pw],
                anchor_indices=anchors,branch_offsets=offsets,record_frame_indices=frames,target_mask=use,
                record_intrinsics=K,record_camera_to_model_world=poses,
                convention='Ordered query branches; later writes take precedence. Padded input pixels; model-relative C2W.')


def save(adapter, sample, pred, request):
    from ..storage import digest_file
    path = Path(request['output']).with_name('camera-parameters.npz')
    model = request['model']
    if model == 'mose3':
        from .mose3_camera_archive import save as write_camera
        write_camera(path, sample, pred)
    elif model == '4rc' and 'arc4_native_camera' in pred.metadata:
        from .arc4_camera_archive import save as write_camera
        write_camera(path, sample, pred)
    else:
        _save_branches(path, adapter, sample, pred, model)
    pred.metadata['native_camera_file'] = dict(sha256=digest_file(path), model=model)
