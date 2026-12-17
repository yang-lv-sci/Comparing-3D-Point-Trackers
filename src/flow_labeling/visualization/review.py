"""Projection and ranking for archived results; this module never computes benchmark scores."""
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from ..evaluation.identity import scoring_signature
from ..geometry import transform_points
from ..storage import digest_file

RANK_FIELDS = ('epe3d', 'flow_epe3d')
CONTEXT_FIELDS = ('apd3d', 'epe3d', 'fde3d', 'p90', 'flow_epe3d')


@dataclass(frozen=True)
class Overlay:
    point_ids: np.ndarray
    pred_xy: np.ndarray
    pred_visible: np.ndarray
    gt_xy: np.ndarray
    gt_visible: np.ndarray
    has_pred_visibility: bool
    native_camera: bool = False


def _spread_points(queries, point_ids, count):
    """Farthest-first in original query pixels, starting nearest the image of their centroid."""
    order = np.argsort(point_ids, kind='stable')
    xy = queries[order, 1:]
    available = np.ones(len(order), dtype=bool)
    distance = -np.square(xy - xy.mean(0)).sum(-1)
    chosen = []
    for _ in range(min(count, len(order))):
        i = int(np.argmax(np.where(available, distance, -np.inf)))
        chosen.append(order[i]); available[i] = False
        step = np.square(xy - xy[i]).sum(-1)
        distance = step if len(chosen) == 1 else np.minimum(distance, step)
    return np.asarray(chosen)


def _pixels(xyz, K, h, w):
    homogeneous = np.einsum('...ij,...nj->...ni', K, xyz)
    with np.errstate(divide='ignore', invalid='ignore'):
        xy = homogeneous[..., :2] / homogeneous[..., 2:]
    good = np.isfinite(xy).all(-1) & (xyz[..., 2] > 0)
    good &= ((xy[..., 0] >= -.5) & (xy[..., 0] < w-.5) &
             (xy[..., 1] >= -.5) & (xy[..., 1] < h-.5))
    return xy, good


def review_overlays(sample, gt, prediction, scale, camera_from_camera0, *, points, native_k=None):
    """Use archived aligned metric-space tracks, then project into original video pixels."""
    target = gt.metadata['coordinate_frame']
    tracks = prediction.tracks
    if prediction.coordinate_frame == 'world' and target in ('camera', 'camera0'):
        # Match scoring: model C2W defines the prediction frame, not the GT extrinsics.
        poses = np.asarray(prediction.metadata.get('camera_to_world'), dtype=float)
        if poses.shape != (len(tracks),4,4) or not np.isfinite(poses).all():
            raise ValueError('world prediction requires native poses for every frame')
        transforms = np.linalg.inv(poses) if target == 'camera' else np.broadcast_to(np.linalg.inv(poses[0]),poses.shape)
        tracks = transform_points(tracks, transforms)
    elif prediction.coordinate_frame != target:
        raise ValueError('review requires saved prediction and GT in the same audited evaluation reference')
    if sample.metadata['target_coordinate_frame'] != target:
        raise ValueError('review requires saved prediction and GT in the same audited evaluation reference')
    if not math.isfinite(scale) or scale <= 0 or points < 1:
        raise ValueError('invalid saved alignment scale or point count')
    t, h, w, _ = sample.video.shape
    if gt.tracks.shape != (t, len(sample.queries), 3) or prediction.tracks.shape != gt.tracks.shape:
        raise ValueError('prediction/GT/queries do not cover the same video')
    indices = _spread_points(sample.queries, sample.point_ids, points)
    pred = tracks[:, indices] * scale
    truth = gt.tracks[:, indices]
    if target == 'camera0':
        if np.shape(camera_from_camera0) != (t, 4, 4):
            raise ValueError('camera0 review requires one verified GT camera transform per frame')
        pred = transform_points(pred, camera_from_camera0)
        truth = transform_points(truth, camera_from_camera0)
    elif target != 'camera':
        raise ValueError('unsupported review coordinate frame: '+target)

    if native_k is not None:
        if target != 'camera' or native_k.shape != (t,len(sample.queries),3,3):
            raise ValueError('native reprojection requires per-frame camera-space tracks and matched intrinsics')
        pred_xy, pred_in_image = _pixels(pred[:,:,None,:], native_k[:,indices], h, w)
        pred_xy, pred_in_image = pred_xy[:,:,0], pred_in_image[:,:,0]
    else:
        pred_xy, pred_in_image = _pixels(pred, gt.intrinsics, h, w)
    gt_xy, gt_in_image = _pixels(truth, gt.intrinsics, h, w)
    after_query = np.arange(t)[:, None] >= sample.queries[indices, 0][None, :]
    pred_view = pred_in_image & after_query
    if prediction.visibility is not None:
        pred_view &= prediction.visibility[:, indices]
    gt_view = gt_in_image & after_query & gt.visibility[:, indices] & gt.valid[:, indices]
    return Overlay(sample.point_ids[indices], pred_xy, pred_view, gt_xy, gt_view, prediction.visibility is not None, native_k is not None)


def trail_segments(xy, shown, start, stop):
    """Return only contiguous multi-point trails over [start, stop)."""
    result, segment = [], []
    for i in range(start, stop):
        if shown[i]:
            segment.append(tuple(xy[i]))
        else:
            if len(segment) > 1: result.append(segment)
            segment = []
    if len(segment) > 1: result.append(segment)
    return result


def verify_saved_score(row):
    try:
        prediction = Path(row['prediction'])
        if prediction.name != 'prediction.npz':raise ValueError('not a saved prediction')
        marker = json.loads((prediction.parent/'prediction.done.json').read_bytes())
        sha = digest_file(prediction)
        proof = row['provenance']
        expected = scoring_signature(sha, proof['gt_sha256'], row['metrics']['recipe_sha256'])
        if row['inference_signature'] != marker['signature'] or sha != marker['sha256'] or row['scoring_signature'] != expected:
            raise ValueError('signature mismatch')
    except (KeyError, OSError, ValueError, TypeError) as error:
        raise ValueError('saved prediction or score identity differs for '+str(row.get('sequence'))) from error
    return prediction


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def rank_worst(records, expected_ids, *, top_k):
    if top_k < 1: raise ValueError('top_k must be positive')
    by_cell = defaultdict(list)
    failures = []
    seen = set()
    for row in records:
        if row.get('kind') != 'formal':continue
        model, domain, sequence = (row.get(k) for k in ('model','domain','sequence'))
        if (model, domain, sequence) in seen:
            raise ValueError('duplicate formal case in review: '+str((model,domain,sequence)))
        seen.add((model, domain, sequence))
        if row.get('status') != 'success' or not row.get('prediction'):
            failures.append({'model':model,'domain':domain,'sequence':sequence,
                             'status':row.get('status') if row.get('status') != 'success' else 'missing_prediction',
                             'reason':row.get('reason') or 'no successful prediction to visualize'})
            continue
        if sequence not in expected_ids[domain]:raise ValueError('case is outside the audited sequence set: '+str(sequence))
        by_cell[model, domain].append(row)

    tables = {k:[] for k in RANK_FIELDS}
    for (model, domain), rows in sorted(by_cell.items()):
        identities = {(r['metrics'].get('recipe_sha256'), r['metrics'].get('metric_sha256'), r['metrics'].get('protocol'),
                       r['metrics'].get('distance_unit',r['metrics'].get('units')), r['provenance'].get('manifest_sha256')) for r in rows}
        if len(identities) != 1 or any(x is None for x in next(iter(identities))):
            raise ValueError(f'mixed or incomplete scoring identities for {model}/{domain}')
        size = len(expected_ids[domain])
        for metric, table in tables.items():
            ordered = sorted((r for r in rows if _finite(r['metrics'].get(metric))),
                             key=lambda r:(-r['metrics'][metric],r['sequence']))
            for rank, row in enumerate(ordered[:top_k], 1):
                m = row['metrics']
                table.append({'model':model, 'domain':domain, 'sequence':row['sequence'], 'rank':rank,
                              'rank_metric':metric, 'score':m[metric], 'scored_for_metric':len(ordered),
                              'expected_sequences':size, 'coverage':'complete' if len(ordered)==size else 'partial',
                              'distance_unit':m.get('distance_unit',m.get('units')), **{k:m.get(k) for k in CONTEXT_FIELDS}})
    return tables, failures
