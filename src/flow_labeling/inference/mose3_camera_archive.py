"""Preserve MoSE3's native focal and camera-to-world tensors, never fit from GT."""
import numpy as np
from .camera_geometry import check_poses


def checked(focal, poses, ids, hw, rgb_hw):
    focal = np.asarray(focal, dtype=np.float64)
    poses = np.asarray(poses, dtype=np.float64)
    ids = np.asarray(ids)
    h, w = hw
    if (focal.shape != (2,) or not np.isfinite(focal).all() or not (focal > 0).all()
            or poses.shape != (len(ids), 4, 4) or not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3, :], [0,0,0,1], atol=1e-6, rtol=0)
            or not (np.linalg.det(poses[:, :3, :3]) > 0).all()
            or ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids)
            or list(hw) != [int(k) + (-int(k)) % 14 for k in rgb_hw]):
        raise ValueError('invalid native MoSE3 camera parameters or frame order')
    k = np.array([[focal[0],0,(w-1)/2], [0,focal[1],(h-1)/2], [0,0,1]])
    check_poses(poses)
    return focal, poses, ids, k


def geometry_payload(focal, poses, ids, hw, rgb_hw):
    focal, poses, ids, k = checked(focal.detach().float().cpu().numpy()[0],
                                  poses.detach().float().cpu().numpy()[0], ids, hw, rgb_hw)
    return dict(frame_ids=ids.tolist(), focal_px=focal.tolist(), intrinsics=k.tolist(),
                camera_to_model_world=poses.tolist(), model_input_hw=list(hw), rgb_hw=list(rgb_hw),
                convention='camera-to-model-world, model-relative scale; K uses padded model pixels; right/bottom padding only')


def save(path, sample, pred):
    c = pred.metadata.pop('mose3_native_camera')
    focal, poses, ids, k = checked(c['focal_px'], c['camera_to_model_world'], c['frame_ids'], c['model_input_hw'], c['rgb_hw'])
    if (not np.array_equal(ids, sample.frame_ids) or c['rgb_hw'] != list(sample.video.shape[1:3])
            or not np.array_equal(c['intrinsics'], k)):
        raise ValueError('native camera frame or pixel layout mismatch')
    with path.open('xb') as f:
        np.savez(f, intrinsics=k, focal_px=focal, camera_to_model_world=poses,
                 world_to_camera=np.linalg.inv(poses), camera_to_camera0=np.linalg.inv(poses[0]) @ poses,
                 frame_ids=ids, model_input_hw=c['model_input_hw'], rgb_hw=c['rgb_hw'],
                 convention=c['convention'])
