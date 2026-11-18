"""Selected diagnostics over already scale-aligned positions and fixed GT masks."""
import numpy as np
from ..geometry import transform_points
from .selection import metric_selection,selected_outputs

POSITION={'mse_pos_xyz','rmse_pos_3d','fde3d','mse_pos_xyz_terminal','p50','p90','p95'}
ADJACENT={'flow_epe3d','mse_flow_xyz','accs','accr'}
CUMULATIVE={'flow_query_end_epe3d','mse_flow_query_end_xyz'}
FLOW=ADJACENT|CUMULATIVE


def _flow_values(gt,pred,mask):
    count=int(mask.sum())
    if not count:return None,None,0,None
    errors=np.linalg.norm(pred-gt,axis=-1)[mask]
    magnitude=np.linalg.norm(gt,axis=-1)[mask]
    return float(errors.mean()),float(np.square(errors).mean()/3),count,float(magnitude.mean())


def diagnostic_metrics(gt,pred_aligned,mask,queries,*,camera0_from_camera=None,frame_ids=None,timestamps=None,
                       distance_unit=None,scene_flow_protocol=None,survival_thresholds=None,metrics=None):
    requested=set(metric_selection(metrics))
    gt,pred=np.asarray(gt,float),np.asarray(pred_aligned,float);mask=np.asarray(mask,bool)
    if gt.shape!=pred.shape or gt.shape[:2]!=mask.shape or gt.ndim!=3:raise ValueError('diagnostic array coverage mismatch')
    if not np.isfinite(pred).all():raise ValueError('missing prediction cannot be removed from the denominator')
    mask=mask & np.isfinite(gt).all(-1)
    count=int(mask.sum());terminal=mask[-1];n_last=int(terminal.sum())
    result={'n_position_valid':count,'n_terminal_valid':n_last,'terminal_frame':len(gt)-1,
            'terminal_source_frame':int(frame_ids[-1]) if frame_ids is not None else len(gt)-1,
            'prediction_coverage':1.}
    if requested & POSITION:
        error=np.linalg.norm(pred-gt,axis=-1);values=error[mask]
        if not count:result['position_reason']='no valid GT positions under the fixed evaluation mask'
        if 'mse_pos_xyz' in requested:result['mse_pos_xyz']=float(np.square(values).mean()/3) if count else None
        if 'rmse_pos_3d' in requested:result['rmse_pos_3d']=float(np.sqrt(np.square(values).mean())) if count else None
        for name,fraction in (('p50',.5),('p90',.9),('p95',.95)):
            if name in requested:result[name]=float(np.quantile(values,fraction,method='linear')) if count else None
        result['quantile_method']='linear'
        last=error[-1,terminal]
        if 'fde3d' in requested:result['fde3d']=float(last.mean()) if n_last else None
        if 'mse_pos_xyz_terminal' in requested:result['mse_pos_xyz_terminal']=float(np.square(last).mean()/3) if n_last else None
        if not n_last and requested&{'fde3d','mse_pos_xyz_terminal'}:result['terminal_reason']='no valid GT at fixed terminal frame'
        if metrics is None:result['epe3d_diagnostic']=float(values.mean()) if count else None
    if requested&FLOW:
        if camera0_from_camera is not None:
            matrices=np.asarray(camera0_from_camera,float)
            if matrices.shape!=(len(gt),4,4):raise ValueError('fixed reference transforms must align with every GT frame')
            fixed_gt=transform_points(gt,matrices);fixed_pred=transform_points(pred,matrices)
            result['flow_reference']='GT-calibrated camera0 (scoring only)'
        else:fixed_gt,fixed_pred=gt,pred;result['flow_reference']='existing shared coordinate frame'
    if requested&ADJACENT:
        pair_mask=mask[:-1]&mask[1:]
        flow_gt=fixed_gt[1:]-fixed_gt[:-1];flow_pred=fixed_pred[1:]-fixed_pred[:-1]
        epe,mse,pairs,magnitude=_flow_values(flow_gt,flow_pred,pair_mask)
        result.update(flow_epe3d=epe,mse_flow_xyz=mse,n_flow_pairs=pairs,flow_gt_magnitude_mean=magnitude,
                      flow_pair_policy='fixed adjacent frames; no bridging invalid GT')
        if not pairs:result['flow_reason']='no fixed adjacent pair with valid GT at both ends'
        if frame_ids is not None:result['flow_delta_source_frames']=np.unique(np.diff(frame_ids)).astype(int).tolist()
        if timestamps is not None:result['flow_delta_t_ns']=np.unique(np.diff(np.asarray(timestamps,dtype=np.int64))).astype(int).tolist()
        for field in requested&{'accs','accr'}:
            result[field]=None
            if not scene_flow_protocol or field not in scene_flow_protocol:
                result[field+'_reason']='no matching Scene Flow protocol with explicit absolute/relative thresholds selected'
            elif distance_unit not in ('meters','m'):
                result[field+'_reason']='absolute Scene Flow thresholds require verified meter units'
            else:
                absolute,relative=scene_flow_protocol[field]
                if absolute<=0 or relative<=0:raise ValueError('Scene Flow thresholds must be positive')
                result[field]=scene_flow_accuracy(flow_gt,flow_pred,pair_mask,absolute,relative)
                result[field+'_reason']=None if pairs else result['flow_reason']
                result.setdefault('scene_flow_thresholds',{})[field]={'absolute_m':absolute,'relative':relative}
    if requested&CUMULATIVE or 'survival' in requested:
        q=np.asarray(queries)[:,0].astype(int);ids=np.arange(len(q))
    if requested&CUMULATIVE:
        eligible=mask[q,ids]&mask[-1]&((len(gt)-1-q)>0)
        cum_gt=fixed_gt[-1]-fixed_gt[q,ids];cum_pred=fixed_pred[-1]-fixed_pred[q,ids]
        ce,cm,cq,_=_flow_values(cum_gt,cum_pred,eligible);groups={}
        for delta in np.unique(len(gt)-1-q):
            select=eligible&((len(gt)-1-q)==delta)
            if not select.any():continue
            ge,gm,gn,_=_flow_values(cum_gt,cum_pred,select)
            groups[str(int(delta))]={'flow_epe3d':ge,'mse_flow_xyz':gm,'n_pairs':gn}
        result.update(flow_query_end_epe3d=ce,mse_flow_query_end_xyz=cm,n_query_end_pairs=cq,flow_query_end_by_delta_frames=groups)
        if not cq:result['query_end_reason']='no valid query-to-fixed-terminal GT pair'
    if 'survival' in requested:
        result['survival']=None
        if survival_thresholds is None:
            result['survival_reason']='no matching long-sequence Survival protocol with explicit thresholds selected'
        elif not mask.all() or np.any(q!=0):
            result['survival_reason']='Survival requires continuous framewise GT and first-frame queries'
        else:
            thresholds=np.asarray(survival_thresholds,float)
            if thresholds.ndim!=1 or not len(thresholds) or not np.isfinite(thresholds).all() or np.any(thresholds<=0):
                raise ValueError('Survival thresholds must be a nonempty positive finite list in the position unit')
            result['survival']=survival(gt,pred,mask,thresholds);result['survival_reason']=None
            result['survival_thresholds']=thresholds.tolist()
            result['survival_definition']='mean fraction of frames before first threshold failure; 0-based fail index / T; unit fraction'
    return selected_outputs(result,metrics)


def scene_flow_accuracy(gt_flow,pred_flow,mask,absolute,relative,epsilon=1e-12):
    mask=np.asarray(mask,bool);error=np.linalg.norm(np.asarray(pred_flow)-gt_flow,axis=-1)
    norm=np.linalg.norm(gt_flow,axis=-1)
    return float(100*np.mean(((error<absolute)|(error/np.maximum(norm,epsilon)<relative))[mask])) if mask.any() else None


def survival(gt,pred,mask,thresholds):
    gt,pred,mask=np.asarray(gt),np.asarray(pred),np.asarray(mask,bool)
    if not mask.all():raise ValueError('Survival requires continuous framewise GT, not interpolated missing times')
    distance=np.linalg.norm(pred-gt,axis=-1);values=[]
    for threshold in thresholds:
        failed=distance>threshold
        first=np.where(failed.any(0),failed.argmax(0),len(gt))
        values.append(float(np.mean(first/len(gt))))
    return float(np.mean(values))
