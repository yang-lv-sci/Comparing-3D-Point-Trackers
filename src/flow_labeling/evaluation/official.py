"""Direct pinned official NumPy metric functions, with explicit supplemental EPE."""
import hashlib
import importlib.util
from pathlib import Path
import numpy as np
from ..inference.adapters.base import Blocked

TAPNET_SHA='c2cbab81cc06092b5f05bfe2da7bfec54e2079c9'
TAPIP_SHA='4cb7e69a1687f67d56ec3e506768f51f2c581b46'


def _source(domain,runtime_root):
    root=Path(runtime_root or Path.home()/'.cache/flow_labeling')
    if domain=='adt':
        candidates=[root/'git_source/tapnet/tapnet/tapvid3d/evaluation/metrics.py',
                    root/'source/tapnet'/TAPNET_SHA/'tapnet/tapvid3d/evaluation/metrics.py']
    else:
        candidates=[root/'source/tapip3d'/TAPIP_SHA/'evaluation/tapvid3d_metrics.py',
                    root/'git_source/tapip3d/evaluation/tapvid3d_metrics.py']
    for path in candidates:
        if path.is_file():return path
    raise Blocked('environment_missing','Pinned official scorer source absent: '+str(candidates))


def official_position_metrics(domain,sample,prediction,gt,runtime_root=None):
    source=_source(domain,runtime_root)
    from .identity import verify_scorer
    verify_scorer(source,domain)
    spec=importlib.util.spec_from_file_location('flow_labeling_pinned_'+domain,source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    tracks=prediction.tracks
    if tracks.shape!=gt.tracks.shape or not np.isfinite(tracks).all():raise ValueError('complete finite prediction required')
    visible=gt.visibility & gt.valid
    predicted=np.ones_like(visible) if prediction.visibility is None else prediction.visibility
    K=np.asarray(gt.intrinsics,float)
    h,w=sample.video.shape[1:3]
    factor=256/min(h,w)
    if K.ndim==2:
        params=np.array([K[0,0],K[1,1],K[0,2],K[1,2]])*factor
    else:
        params=np.stack([K[:,0,0],K[:,1,1],K[:,0,2],K[:,1,2]],-1)*factor
    kwargs=dict(gt_occluded=(~visible)[None],gt_tracks=gt.tracks[None],pred_occluded=(~predicted)[None],
                pred_tracks=tracks[None],intrinsics_params=params[None],scaling='median',order='b t n')
    evaluation=gt.valid.copy()
    if domain!='adt':
        evaluation &= np.arange(len(tracks))[:,None]>=sample.queries[None,:,0]
        kwargs.update(valids=gt.valid[None],query_points=sample.queries[None],bidirectional=False)
    result=module.compute_tapvid3d_metrics(**kwargs)
    apd=float(np.asarray(result['average_pts_within_thresh']).reshape(-1)[0])*100
    scale_mask=evaluation & visible & predicted
    if not scale_mask.any():raise ValueError('no visible intersection for official median scale')
    norm_gt=np.sqrt(np.maximum(np.sum(gt.tracks**2,-1),1e-12))
    norm_pred=np.sqrt(np.maximum(np.sum(tracks**2,-1),1e-12))
    scale=np.median(norm_gt[scale_mask])/np.median(norm_pred[scale_mask])
    mask=evaluation & visible
    epe=float(np.linalg.norm(tracks*scale-gt.tracks,axis=-1)[mask].mean())
    if not np.isfinite([apd,epe,scale]).all():raise ValueError('nonfinite official score; invalid sample cannot be dropped')
    metrics={'apd3d':apd,'epe3d':epe,'scale':float(scale),'n_samples':int(mask.sum()),
        'protocol':'tapvid3d_official' if domain=='adt' else 'tapip3d_compatible_causal',
        'metric_source':str(source),'metric_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'epe_definition':'supplemental_same_official_scale_gt_visible',
        'intrinsic_resolution':'isotropic_smallest_side256','units':gt.metadata.get('units','dataset_native'),
        'visibility_for_scale':'native' if prediction.visibility is not None else 'all_visible_position_only'}
    if prediction.visibility is not None:
        metrics.update(oa=float(np.asarray(result['occlusion_accuracy']).reshape(-1)[0])*100,
                       aj3d=float(np.asarray(result['average_jaccard']).reshape(-1)[0])*100)
    return metrics
