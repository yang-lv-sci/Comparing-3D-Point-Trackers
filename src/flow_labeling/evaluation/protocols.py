"""Coordinate/protocol guardrails separate from model execution."""
import numpy as np
from ..inference.adapters.base import Blocked
from ..geometry import transform_points
from .metrics import worldtrack_metrics, tapvid_position_metrics


def _cost_values(prediction,selected):
    cost=prediction.metadata.get('cost',{})
    values={key:cost.get(key) for key in ('seconds_per_video','peak_vram_bytes','peak_device_used_bytes','peak_allocated_bytes',
        'preload_background_bytes','memory_scope','memory_sample_interval_seconds','timing_scope')}
    values['cost_reason']=None if all(cost.get(key) is not None for key in selected) else 'requested cost not measured at original inference'
    return values


def score_prediction(domain, sample, prediction, gt, runtime_root=None,metrics=None):
    from .selection import COST,metric_selection,selected_outputs
    from .diagnostics import FLOW
    from .identity import recipe_digest
    selected=metric_selection(metrics)
    requested_cost=set(selected)&set(COST)
    if set(selected)<=set(COST):
        recipe=recipe_digest(domain,runtime_root,metrics=selected)
        return selected_outputs({**_cost_values(prediction,requested_cost),'protocol':'recorded_inference_cost',
                                 'metric_sha256':recipe,'recipe_sha256':recipe,'selected_metrics':list(selected)},selected)
    target=gt.metadata['coordinate_frame']
    tracks=prediction.tracks
    if prediction.coordinate_frame!=target:
        poses=prediction.metadata.get('camera_to_world')
        if poses is None:
            raise Blocked('protocol_unsupported','prediction lacks own camera transforms for '+prediction.coordinate_frame+' -> '+target)
        poses=np.asarray(poses)
        if prediction.coordinate_frame=='world' and target=='camera':
            tracks=transform_points(tracks,np.linalg.inv(poses))
        elif prediction.coordinate_frame=='camera0' and target=='camera':
            relative=np.linalg.inv(poses)@poses[0]
            tracks=transform_points(tracks,relative)
        elif prediction.coordinate_frame=='camera' and target=='camera0':
            relative=np.linalg.inv(poses[0])@poses
            tracks=transform_points(tracks,relative)
        elif prediction.coordinate_frame=='world' and target=='camera0':
            tracks=transform_points(tracks,np.broadcast_to(np.linalg.inv(poses[0]),poses.shape))
        else:
            raise Blocked('protocol_unsupported','coordinate conversion is not established')
    if domain in {'po','dr'}:
        from .worldtrack import official_worldtrack
        result=official_worldtrack(gt.tracks,tracks,runtime_root)
    else:
        from .official import official_position_metrics
        from ..contracts import Prediction
        aligned=Prediction(tracks,prediction.visibility,target,prediction.metadata)
        result=official_position_metrics(domain,sample,aligned,gt,runtime_root)
    from .diagnostics import diagnostic_metrics
    mask=gt.valid & np.isfinite(gt.tracks).all(-1)
    if domain not in {'po','dr'}:mask &= gt.visibility
    if domain in {'interaction','objects','embodied'}:mask &= np.arange(len(tracks))[:,None]>=sample.queries[None,:,0]
    reference=gt.metadata.get('camera0_from_camera')
    if target=='camera' and reference is None and set(selected)&FLOW:
        raise ValueError('Fixed-reference GT camera transforms are required for the complete Flow metrics')
    unit=gt.metadata.get('units','dataset_native')
    diagnostic=diagnostic_metrics(gt.tracks,tracks*result['scale'],mask,sample.queries,
        camera0_from_camera=reference if target=='camera' else None,frame_ids=sample.frame_ids,
        timestamps=gt.metadata.get('timestamps_ns'),distance_unit=unit,
        scene_flow_protocol=gt.metadata.get('scene_flow_protocol'),survival_thresholds=gt.metadata.get('survival_thresholds'),metrics=metrics)
    result.update(diagnostic)
    if requested_cost:result.update(_cost_values(prediction,requested_cost))
    result['distance_unit']=unit;result['squared_unit']=unit+'^2'
    result['aj3d_reason']=None if 'aj3d' in result else 'no native visibility output or matching official visibility protocol'
    result['oa_reason']=None if 'oa' in result else 'no native visibility output or matching official visibility protocol'
    if 'aj3d' in selected:result.setdefault('aj3d',None)
    if 'oa' in selected:result.setdefault('oa',None)
    from .identity import recipe_digest
    result['recipe_sha256']=recipe_digest(domain,runtime_root,metrics=metrics)
    result['units']=gt.metadata.get('units','unverified')
    if metrics is not None:result['selected_metrics']=list(selected)
    return selected_outputs(result,metrics)
