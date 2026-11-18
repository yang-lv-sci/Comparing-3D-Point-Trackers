"""Explicit numerical kernels. Official-source parity is tested separately.

WorldTrack kernel follows ARROW eval/metrics/tracking.py at the locked SHA;
strictly rejects invalid predictions rather than dropping them from EPE.
"""
import numpy as np


def worldtrack_metrics(gt, pred, *, align_scale=True):
    gt, pred = np.asarray(gt, float), np.asarray(pred, float)
    if gt.shape != pred.shape or gt.ndim != 3 or gt.shape[-1] != 3:
        raise ValueError('expected matching [T,N,3]')
    if not np.isfinite(pred).all():
        raise ValueError('predictions must be finite; missing predictions cannot be dropped')
    valid = np.isfinite(gt).all(-1)
    if not valid.any():
        raise ValueError('no finite GT samples')
    scale = 1.
    if align_scale:
        scale = np.median(np.maximum(np.linalg.norm(gt[valid], axis=-1), 1e-12))/np.median(np.maximum(np.linalg.norm(pred[valid], axis=-1), 1e-12))
    distances = np.linalg.norm(pred*scale-gt, axis=-1)[valid]
    return {'apd3d': float(100*np.mean([np.mean(distances <= threshold) for threshold in (.1, .3, .5, 1.)])),
            'epe3d': float(np.mean(distances)), 'scale': float(scale), 'n_samples': int(valid.sum()),
            'protocol': 'arrow_worldtrack_median', 'units': 'dataset_native_unverified'}


def tapvid_position_metrics(gt, pred, visibility, intrinsics, predicted_visibility=None):
    """Position-only TAPVid3D median/depth-adaptive kernel plus supplemental EPE.

    This function is not a substitute for official AJ/OA. Nonfinite outputs fail.
    """
    gt, pred = np.asarray(gt, float), np.asarray(pred, float)
    visible = np.asarray(visibility, bool)
    if pred.shape != gt.shape or not np.isfinite(pred).all():
        raise ValueError('matching finite predictions required')
    valid = visible & np.isfinite(gt).all(-1)
    pvisible = np.ones_like(valid) if predicted_visibility is None else np.asarray(predicted_visibility, bool)
    scale_mask = valid & pvisible
    if not scale_mask.any() or not valid.any():
        raise ValueError('no common visible samples for scale')
    gnorm = np.sqrt(np.maximum(np.sum(gt**2, -1), 1e-12))
    pnorm = np.sqrt(np.maximum(np.sum(pred**2, -1), 1e-12))
    scale = np.median(gnorm[scale_mask])/np.median(pnorm[scale_mask])
    distances = np.linalg.norm(pred*scale-gt, axis=-1)
    focal = np.sqrt(intrinsics[0, 0]*intrinsics[1, 1])
    thresholds = gt[..., 2]/focal
    apd = np.mean([np.mean((distances < k*thresholds)[valid]) for k in (1, 2, 4, 8, 16)])
    return {'apd3d': float(100*apd), 'epe3d': float(distances[valid].mean()), 'scale': float(scale),
            'protocol': 'tapvid3d_median_depth_adaptive', 'epe_definition': 'supplemental_gt_visible',
            'visibility_for_scale': 'native' if predicted_visibility is not None else 'all_visible_position_only',
            'n_samples': int(valid.sum())}


def aggregate_videos(records,metrics=None):
    if not records:
        raise ValueError('cannot aggregate an empty dataset')
    if metrics is not None:
        from .selection import metric_selection
        selected=metric_selection(metrics);result={'n_sequences':len(records)}
        for key in selected:
            if any(key not in row for row in records):raise ValueError('requested metric missing from scored video: '+key)
            values=[row[key] for row in records if row[key] is not None]
            if any(not np.isfinite(v) for v in values):raise ValueError('nonfinite requested metric: '+key)
            result[key]=float(np.mean(values)) if values else None
            result['n_valid_videos_'+key]=len(values)
        for key in ('n_position_valid','n_terminal_valid','n_flow_pairs','n_query_end_pairs'):
            result[key]=sum(int(row.get(key,0)) for row in records)
        return result
    if any(not np.isfinite(record[key]) for record in records for key in ('apd3d', 'epe3d')):
        raise ValueError('nonfinite sequence score must remain an explicit failed task')
    result={key:float(np.mean([record[key] for record in records])) for key in ('apd3d','epe3d')}
    result['n_sequences']=len(records)
    fields=('mse_pos_xyz','rmse_pos_3d','fde3d','mse_pos_xyz_terminal','p50','p90','p95',
            'flow_epe3d','mse_flow_xyz','flow_query_end_epe3d','mse_flow_query_end_xyz','aj3d','oa',
            'seconds_per_video','peak_vram_bytes','prediction_coverage','accs','accr','survival')
    for key in fields:
        values=[record[key] for record in records if record.get(key) is not None]
        result[key]=float(np.mean(values)) if values else None
        result['n_valid_videos_'+key]=len(values)
    for key in ('n_position_valid','n_terminal_valid','n_flow_pairs','n_query_end_pairs'):
        result[key]=sum(int(record.get(key,0)) for record in records)
    return result
