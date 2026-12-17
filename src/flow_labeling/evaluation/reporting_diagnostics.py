"""Complete per-video diagnostics, with the same formal completeness gate as Table A."""
from ..config import MODEL_IDS,DOMAINS
from .metrics import aggregate_videos

FIELDS=('apd3d','epe3d','mse_pos_xyz','rmse_pos_3d','fde3d','mse_pos_xyz_terminal','p50','p90','flow_epe3d','mse_flow_xyz')
CONDITIONAL=('aj3d','oa','p95','accs','accr','survival')
COST=('seconds_per_video','peak_vram_bytes')


def matches_requested_metrics(record,fields):
    metrics=record.get('metrics',{})
    return set(metrics.get('selected_metrics',()))==set(fields) and all(field in metrics for field in fields)


def diagnostic_tables(records,verified_cells=(),selection=None):
    from .selection import selected_outputs
    models=selection['models'] if selection else MODEL_IDS
    domains=selection['domains'] if selection else DOMAINS
    fields=selection['metrics'] if selection else (*FIELDS,*CONDITIONAL,*COST)
    per_video=[]
    for row in records:
        if row.get('kind')!='formal' or row.get('model') not in models or row.get('domain') not in domains:continue
        metrics=row.get('metrics',{})
        mismatch=selection and row.get('status')=='success' and not matches_requested_metrics(row,fields)
        if selection:metrics={} if mismatch else selected_outputs(metrics,fields)
        values={field:metrics.get(field) for field in fields}
        values.update(metrics)
        values.update({key:row.get(key) for key in ('model','domain','sequence','status','reason')})
        if mismatch:values.update(status='scorer_mismatch',reason='saved score does not match suite metrics; run score again')
        if row.get('model') == 'pi4':
            values['pi4_mode'] = row.get('pi4_mode')
        per_video.append(values)
    verified={(r['model'],r['domain']):r for r in verified_cells}
    summary=[]
    for model in models:
        for domain in domains:
            rows=[r for r in records if r.get('kind')=='formal' and r.get('model')==model and r.get('domain')==domain]
            valid=[r for r in rows if r.get('status')=='success' and r.get('metrics')]
            mismatched=selection and any(not matches_requested_metrics(r,fields) for r in valid)
            if mismatched:valid=[]
            expected=max([r.get('expected_sequences') or 0 for r in rows] or [0])
            gate=verified.get((model,domain),{})
            value={'model':model,'domain':domain,'scope':'complete' if gate.get('coverage_verified') or gate.get('status')=='success' else 'partial',
                   'status':gate.get('status','unverified'),'evaluated_sequences':len(valid),'expected_sequences':expected or None,
                   'failed_sequences':len(rows)-len(valid)}
            if model == 'pi4':
                value['pi4_mode'] = gate.get('pi4_mode')
            if selection:value['metric_panel']='full' if set(FIELDS)<=set(fields) else 'reduced'
            signatures={(r['metrics'].get('recipe_sha256'),r['metrics'].get('metric_sha256'),r['metrics'].get('protocol'),
                         r['metrics'].get('distance_unit',r['metrics'].get('units')),
                         r.get('provenance',{}).get('manifest_sha256')) for r in valid}
            unique=len({r['sequence'] for r in valid})==len(valid)
            if mismatched:
                value.update(scope='partial',status='scorer_mismatch',reason='saved scores do not match suite metrics; run score again')
            elif gate.get('status')=='stale_prediction':
                value.update(scope='partial',reason=gate['reason'])
            elif len(signatures)>1:
                value.update(status='scorer_mismatch',reason='mixed scorer recipes, units or dataset manifests')
            elif not unique:
                value.update(status='duplicate_sequences',reason='duplicate video IDs cannot be averaged')
            elif valid:
                value.update(aggregate_videos([r['metrics'] for r in valid],metrics=fields if selection else None))
                first=valid[0]['metrics']
                value['distance_unit']=first.get('distance_unit',first.get('units','unverified'))
                value['squared_unit']=first.get('squared_unit',value['distance_unit']+'^2')
                for key in ('position_reason','terminal_reason','flow_reason','query_end_reason','aj3d_reason','oa_reason','accs_reason','accr_reason','survival_reason','cost_reason','memory_scope','timing_scope'):
                    reasons=sorted({r['metrics'][key] for r in valid if r['metrics'].get(key)})
                    value[key]='; '.join(reasons) if reasons else None
            else:value['reason']='no successful uniform diagnostic set; see per-video statuses'
            for field in fields:value.setdefault(field,None)
            summary.append(value)
    return {'per_video':per_video,'diagnostics':summary}
