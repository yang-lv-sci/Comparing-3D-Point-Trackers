"""Named score outputs; internal official alignment dependencies are not extra results."""
PRIMARY=('apd3d','epe3d')
DIAGNOSTIC=('mse_pos_xyz','rmse_pos_3d','fde3d','mse_pos_xyz_terminal','p50','p90','p95',
            'flow_epe3d','mse_flow_xyz','flow_query_end_epe3d','mse_flow_query_end_xyz','accs','accr','survival')
COST=('seconds_per_video','peak_vram_bytes')
ALL_METRICS=PRIMARY+DIAGNOSTIC+('aj3d','oa')+COST
DEFAULT_METRICS=ALL_METRICS


def metric_selection(values=None):
    if values is None:return DEFAULT_METRICS
    if not isinstance(values,(tuple,list)) or not values or any(not isinstance(x,str) for x in values):
        raise ValueError('metrics must be a nonempty list of metric IDs')
    if len(set(values))!=len(values):raise ValueError('duplicate metrics')
    unknown=set(values)-set(ALL_METRICS)
    if unknown:raise ValueError('unknown metrics: '+','.join(sorted(unknown)))
    return tuple(values)


def selected_outputs(result,metrics):
    selected=set(metric_selection(metrics))
    return {key:value for key,value in result.items()
            if key not in ALL_METRICS or key in selected
            if not key.endswith('_reason') or key[:-7] not in ALL_METRICS or key[:-7] in selected}
