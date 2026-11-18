"""Explicit pixel and camera conversions; no ground-truth alignment here."""
import numpy as np


def downsample_input(sample,max_side):
    from PIL import Image
    from .contracts import SequenceInput
    h,w=sample.video.shape[1:3]
    scale=min(1.,max_side/max(h,w));new_h,new_w=max(1,round(h*scale)),max(1,round(w*scale))
    if scale==1:return sample
    video=np.stack([np.asarray(Image.fromarray(frame).resize((new_w,new_h),Image.Resampling.BICUBIC)) for frame in sample.video])
    queries=sample.queries.copy();queries[:,1]=(queries[:,1]+.5)*new_w/w-.5;queries[:,2]=(queries[:,2]+.5)*new_h/h-.5
    return SequenceInput(video,queries,sample.frame_ids,sample.point_ids,{**sample.metadata,'resized_from_hw':[h,w]})


def resize_queries(queries, old_hw, new_hw):
    result = np.asarray(queries, dtype=float).copy()
    scales = [(new_hw[1]-1)/max(old_hw[1]-1, 1), (new_hw[0]-1)/max(old_hw[0]-1, 1)]
    result[:, 1:] *= scales
    return result


def resize_intrinsics(intrinsics, old_hw, new_hw):
    result = np.asarray(intrinsics, dtype=float).copy()
    result[..., 0, :] *= (new_hw[1]-1)/max(old_hw[1]-1, 1)
    result[..., 1, :] *= (new_hw[0]-1)/max(old_hw[0]-1, 1)
    return result


def transform_points(points, transforms):
    points, transforms = np.asarray(points), np.asarray(transforms)
    if transforms.shape[-2:] == (3, 4):
        rotation, translation = transforms[..., :3], transforms[..., 3]
    elif transforms.shape[-2:] == (4, 4):
        rotation, translation = transforms[..., :3, :3], transforms[..., :3, 3]
    else:
        raise ValueError('expected transforms[...,4,4] or [...,3,4]')
    return np.einsum('...ij,...nj->...ni', rotation, points) + translation[..., None, :]


def lift_queries(queries, depths, intrinsics, c2w):
    result = []
    for time, x, y in queries:
        t = int(time)
        depth = depths[t, int(np.clip(round(y),0,depths.shape[1]-1)), int(np.clip(round(x),0,depths.shape[2]-1))]
        if not np.isfinite(depth) or depth <= 0:
            raise ValueError('invalid predicted query depth')
        pixel = np.array([x, y, 1.])
        camera = np.linalg.solve(intrinsics[t], pixel) * depth
        world = transform_points(camera[None], c2w[t])[0]
        result.append([t, *world])
    return np.asarray(result)


def align_predicted_anchor(trajectory,reference_cloud,anchor_cloud,anchor_pose):
    """Join predicted anchor gauges; inputs contain no ground-truth geometry."""
    reference_local=transform_points(np.asarray(reference_cloud).reshape(-1,3),np.linalg.inv(anchor_pose))
    local=np.asarray(anchor_cloud).reshape(-1,3)
    if reference_local.shape!=local.shape:raise ValueError('predicted geometry grid mismatch')
    good=np.isfinite(reference_local).all(-1)&np.isfinite(local).all(-1)
    good &= (np.linalg.norm(reference_local,axis=-1)>1e-8)&(np.linalg.norm(local,axis=-1)>1e-8)
    if not good.any():raise ValueError('degenerate predicted geometry for anchor alignment')
    scale=np.median(np.linalg.norm(reference_local[good],axis=-1))/np.median(np.linalg.norm(local[good],axis=-1))
    return transform_points(np.asarray(trajectory)*scale,np.broadcast_to(anchor_pose,(len(trajectory),4,4)))


def merge_query_directions(forward,backward,queries):
    """Backward is in reverse-video order; use it only before each query time."""
    forward,backward=np.asarray(forward),np.asarray(backward)
    if forward.shape!=backward.shape or forward.shape[:2]!=(len(forward),len(queries)):
        raise ValueError('direction coverage/query shape mismatch')
    mask=np.arange(len(forward))[:,None]<np.asarray(queries)[None,:,0]
    while mask.ndim<forward.ndim:mask=mask[...,None]
    return np.where(mask,backward[::-1],forward)


def sample_dense(dense, xy):
    """Bilinear sample [T,H,W,C] at original-source pixels [N,2]."""
    dense = np.asarray(dense)
    h, w = dense.shape[1:3]
    x, y = np.asarray(xy).T
    if (x < -.5).any() or (x > w-.5).any() or (y < -.5).any() or (y > h-.5).any():
        raise ValueError('dense sampling query outside image')
    x,y=np.clip(x,0,w-1),np.clip(y,0,h-1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0+1, w-1), np.minimum(y0+1, h-1)
    wx, wy = (x-x0)[None, :, None], (y-y0)[None, :, None]
    return ((1-wx)*(1-wy)*dense[:, y0, x0] + wx*(1-wy)*dense[:, y0, x1]
            + (1-wx)*wy*dense[:, y1, x0] + wx*wy*dense[:, y1, x1])
