"""Publication tables from validated, fully covered runs; never paper/demo numbers."""
import csv
import io
import json
from pathlib import Path
from ..config import MODEL_IDS, DOMAINS
from .metrics import aggregate_videos
from ..storage import atomic_json


def combine_efficiency_profiles(model,records):
    row={'model':model,'status':'pending','parameters':None,'rtx4090_seconds':None,'b300_seconds':None,
         'rtx4090_peak_allocated_bytes':None,'b300_peak_allocated_bytes':None,'b300_status':'not_measured'}
    for profile in ('rtx4090','b300'):
        selected=[record for record in records if record.get('device_profile')==profile]
        if not selected:continue
        record=selected[-1];row[profile+'_status']=record['status'];row['status']=record['status']
        if record['status']=='success':
            row['parameters']=record.get('parameter_count');row[profile+'_seconds']=record['seconds_per_video']
            row[profile+'_peak_allocated_bytes']=record.get('peak_allocated_bytes')
            row[profile+'_videos_per_hour']=record.get('videos_per_hour')
    return row


def _score_matches_prediction(row):
    from .identity import scoring_signature
    from ..storage import digest_file, valid_prediction
    try:
        path=Path(row['prediction'])
        if path.name != 'prediction.npz' or not valid_prediction(path.parent, row['inference_signature']):
            return False
        sha=digest_file(path)
        expected=scoring_signature(sha,row['provenance']['gt_sha256'],row['metrics']['recipe_sha256'])
        return row['scoring_signature']==expected
    except (OSError,ValueError,KeyError,TypeError):
        return False


def render_tables(records, timings, runtime_root=None,selection=None):
    from .reporting_diagnostics import matches_requested_metrics
    models=selection['models'] if selection else MODEL_IDS
    domains=selection['domains'] if selection else DOMAINS
    metric_fields=selection['metrics'] if selection else None
    primary_requested=selection is None or {'apd3d','epe3d'}<=set(metric_fields)
    accuracy = []
    for model in models:
        for domain in domains:
            selected = [row for row in records if row.get('model')==model and row.get('domain')==domain and row.get('kind')=='formal']
            complete = {row['sequence']: row for row in selected if row.get('status')=='success' and row.get('metrics')}
            expected = max([row.get('expected_sequences') or 0 for row in selected] or [0])
            cell = {'model': model, 'domain': domain, 'apd3d': None, 'epe3d': None,
                    'completed_sequences': len(complete), 'expected_sequences': expected or None,
                    'status': 'pending' if primary_requested else 'not_requested', 'reason': ''}
            if model == 'pi4' and complete:
                modes = {row.get('pi4_mode') for row in complete.values()}
                if len(modes) != 1 or None in modes:
                    raise ValueError('cannot aggregate mixed or unmarked Pi4 modes')
                cell['pi4_mode'] = modes.pop()
            if selection and any(not matches_requested_metrics(row,metric_fields) for row in complete.values()):
                cell.update(status='scorer_mismatch',reason='saved scores do not match suite metrics; run score again')
            elif expected and len(complete)==expected and len(selected)==len(complete):
                metrics=list(complete.values())
                protocols={row['metrics'].get('protocol') for row in metrics}
                scorer_hashes={row['metrics'].get('metric_sha256') for row in metrics}
                recipes={row['metrics'].get('recipe_sha256') for row in metrics}
                manifests={row.get('provenance',{}).get('manifest_sha256') for row in metrics}
                if len(protocols)!=1 or len(scorer_hashes)!=1 or len(recipes)!=1:
                    cell.update(status='scorer_mismatch',reason='mixed scorer content or scoring recipes')
                elif any(not row.get('provenance') for row in metrics) or None in manifests or len(manifests)!=1:
                    cell.update(status='dataset_unverified',reason='formal labels without one frozen published-data manifest are not proof')
                elif None in scorer_hashes or None in recipes:
                    cell.update(status='scorer_unverified',reason='missing scorer content/recipe identity')
                else:
                    from .identity import recipe_digest
                    try:
                        from ..datasets.provenance import index_path
                        from ..storage import digest_file
                        root=Path(runtime_root or Path.home()/'.cache/flow_labeling')
                        index=index_path(root,domain)
                        trusted=json.loads(index.read_text()) if index.is_file() else None
                        if trusted is None or digest_file(index)!=next(iter(manifests)):
                            cell.update(status='dataset_unverified',reason='result provenance is not the current trusted dataset manifest')
                            accuracy.append(cell);continue
                        for row in metrics:
                            entry=trusted['sequences'].get(row['sequence'],{})
                            proof=row['provenance']
                            if entry.get('input_sha256')!=proof.get('input_sha256') or entry.get('gt_sha256')!=proof.get('gt_sha256'):
                                raise ValueError('result input/GT proof differs from frozen published data')
                        current=recipe_digest(domain,root,metrics=metric_fields)
                        if next(iter(recipes))!=current:
                            cell.update(status='scorer_mismatch',reason='scoring implementation changed; run score again')
                        else:
                            expected_ids=set(trusted['sequences'])
                            if expected_ids!=set(complete):
                                cell.update(status='dataset_unverified',reason='frozen sequence ID set does not match results')
                            elif any(not _score_matches_prediction(row) for row in metrics):
                                cell.update(status='stale_prediction',reason='archived prediction or scoring signature changed; verify saved artifacts and score again')
                            else:cell.update(aggregate_videos([row['metrics'] for row in metrics],metrics=metric_fields),
                                             status='success' if primary_requested else 'not_requested',coverage_verified=True)
                    except Exception as error:cell.update(status='scorer_unverified',reason=str(error))
            elif selected:
                cell['status'] = ('incomplete' if complete else selected[0].get('status', 'failed')) if primary_requested else 'not_requested'
                cell['reason'] = '; '.join(sorted({row.get('reason', '') for row in selected if row.get('reason')}))
            accuracy.append(cell)
    efficiency = []
    for model in models:
        valid = [r for r in timings if r.get('model')==model and r.get('kind')=='formal'
                 and r.get('provenance',{}).get('manifest_sha256') and r.get('timing_signature')]
        row=combine_efficiency_profiles(model,valid)
        efficiency.append(row)
    return {'accuracy': accuracy, 'efficiency': efficiency}


def write_reports(output, records, timings=(), formats=('csv', 'md', 'tex'),runtime_root=None,selection=None):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    models=selection['models'] if selection else MODEL_IDS
    domains=selection['domains'] if selection else DOMAINS
    tables=render_tables(records,timings,runtime_root,selection=selection)
    from .reporting_diagnostics import diagnostic_tables,FIELDS as CORE_FIELDS,CONDITIONAL,COST
    FIELDS=CORE_FIELDS
    if selection:
        import yaml
        (output/'resolved_suite.yaml').write_text(yaml.safe_dump(selection,sort_keys=False),encoding='utf8')
        FIELDS=tuple(x for x in selection['metrics'] if x not in (*CONDITIONAL,*COST))
        CONDITIONAL=tuple(x for x in CONDITIONAL if x in selection['metrics'])
        COST=tuple(x for x in COST if x in selection['metrics'])
    tables.update(diagnostic_tables(records,tables['accuracy'],selection=selection))
    pi4_modes = {row['pi4_mode'] for row in tables['accuracy'] if row.get('pi4_mode')}
    if len(pi4_modes) > 1:
        raise ValueError('cannot mix Pi4 modes in one report')
    extended = 'edge-depth-ray-v1' in pi4_modes
    atomic_json(output/'tables.json',tables)
    for name, rows in tables.items():
        if 'csv' in formats:
            fields=list(dict.fromkeys(key for row in rows for key in row))
            with (output/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as handle:
                writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    lines=['# Public baselines — measured results only','', '| Model | '+' | '.join(domains)+' |','|---|'+'---|'*len(domains)]
    for model in models:
        cells=[next(r for r in tables['accuracy'] if r['model']==model and r['domain']==d) for d in domains]
        values=[f"{r['apd3d']:.2f} / {r['epe3d']:.4f}" if r['status']=='success' else '— ('+r['status']+')' for r in cells]
        lines.append('| '+model+' | '+' | '.join(values)+' |')
    lines += ['', 'APD3D ↑ / EPE3D ↓; benchmark-specific units and alignment. No cross-domain average.',
              'ADT EPE is supplemental, not an official TAPVid-3D return value.',
              '', '## Efficiency', '', '| Model | Status | 4090 s/video | B300 |', '|---|---|---|---|']
    if extended:
        lines.insert(1, '\nPi4: edge-depth-ray-v1 (non-native extrapolation).')
    for row in tables['efficiency']:
        lines.append(f"| {row['model']} | {row['status']} | {row['rtx4090_seconds'] if row['rtx4090_seconds'] is not None else '—'} | {row['b300_seconds'] if row['b300_seconds'] is not None else 'not measured'} |")
    panel='full ten-metric panel' if not selection or set(CORE_FIELDS)<=set(selection['metrics']) else 'reduced metric panel'
    lines += ['', '## Diagnostics (per-video first, then equal-video mean)', '', 'Selection: '+panel+'.',
              'Distance and squared units are separate; PO is relative, not meters. Partial rows are diagnostics, not formal full-column results.',
              'CSV/JSON per-video records preserve terminal IDs, valid counts, pair/time definitions, scoring identities and N/A reasons.',
              '', '| '+' | '.join(('Model','Domain','Coverage','Units (distance / squared)',*FIELDS))+' |', '|'+'---|'*(4+len(FIELDS))]
    for row in tables['diagnostics']:
        if not row['evaluated_sequences']:continue
        values=['—' if row.get(key) is None else f'{row[key]:.6g}' for key in FIELDS]
        coverage=f"{row['evaluated_sequences']}/{row['expected_sequences']} ({row['scope']})"
        units=row.get('distance_unit','unverified')+' / '+row.get('squared_unit','unverified')
        lines.append('| '+' | '.join((row['model'],row['domain'],coverage,units,*values))+' |')
    lines += ['', '## Conditional metrics and full-pipeline costs', '',
              '| '+' | '.join(('Model','Domain',*CONDITIONAL,*COST,'N/A / memory scope'))+' |',
              '|'+'---|'*(3+len(CONDITIONAL)+len(COST))]
    for row in tables['diagnostics']:
        if not row['evaluated_sequences']:continue
        values=['—' if row.get(key) is None else f'{row[key]:.6g}' for key in (*CONDITIONAL,*COST)]
        reasons='; '.join(row[key] for key in ('position_reason','terminal_reason','flow_reason','query_end_reason','aj3d_reason','oa_reason','accs_reason','accr_reason','survival_reason','cost_reason','memory_scope') if row.get(key))
        lines.append('| '+' | '.join((row['model'],row['domain'],*values,reasons))+' |')
    if 'md' in formats: (output/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if 'tex' in formats:
        tex=['% Generated from validated run records; missing cells remain --.', '\\begin{tabular}{l'+'c'*len(domains)+'}', '\\hline', 'Model & '+' & '.join(domains)+r' \\']
        for model in models:
            cells=[next(r for r in tables['accuracy'] if r['model']==model and r['domain']==d) for d in domains]
            label = 'pi4 (edge-depth-ray-v1)' if extended and model == 'pi4' else model
            tex.append(label.replace('_',r'\_')+' & '+' & '.join(f"{r['apd3d']:.2f}/{r['epe3d']:.4f}" if r['status']=='success' else '--' for r in cells)+r' \\')
        tex += ['\\hline','\\end{tabular}']
        (output/'accuracy.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
        efficiency_tex=['% Measured hardware profiles only. -- means not measured.',r'\begin{tabular}{lrrr}',r'\hline',r'Model & Parameters & 4090 s/video & B300 s/video \\']
        for row in tables['efficiency']:
            def number(value):return '--' if value is None else str(value)
            efficiency_tex.append(row['model'].replace('_',r'\_')+' & '+number(row['parameters'])+' & '+number(row['rtx4090_seconds'])+' & '+number(row['b300_seconds'])+r' \\')
        efficiency_tex.extend([r'\hline',r'\end{tabular}'])
        (output/'efficiency.tex').write_text('\n'.join(efficiency_tex)+'\n',encoding='utf-8')
        def escape(value):
            replacements={'_':r'\_','%':r'\%','&':r'\&','#':r'\#','^':r'\textasciicircum{}','{':r'\{','}':r'\}'}
            return ''.join(replacements.get(c,c) for c in str(value))
        diagnostics_tex=['% '+panel,r'\begin{tabular}{llll'+'r'*len(FIELDS)+'}',r'\hline',
                         ' & '.join(('Model','Domain','Coverage','Distance / squared unit',*(escape(key) for key in FIELDS)))+r' \\']
        conditional_tex=[r'\begin{tabular}{ll'+'r'*(len(CONDITIONAL)+len(COST))+'p{8cm}}',r'\hline',
                         ' & '.join(('Model','Domain',*(escape(key) for key in (*CONDITIONAL,*COST)),'Coverage / N/A / memory scope'))+r' \\']
        for row in tables['diagnostics']:
            if not row['evaluated_sequences']:continue
            values=['--' if row.get(key) is None else f'{row[key]:.6g}' for key in FIELDS]
            units=escape(row.get('distance_unit','unverified'))+' / '+escape(row.get('squared_unit','unverified'))
            coverage=str(row['evaluated_sequences'])+'/'+str(row['expected_sequences'])+' ('+row['scope']+')'
            label = row['model'] + (' ('+escape(row['pi4_mode'])+')' if row.get('pi4_mode') else '')
            diagnostics_tex.append(' & '.join((label,row['domain'],coverage,units,*values))+r' \\')
            conditional=['--' if row.get(key) is None else f'{row[key]:.6g}' for key in (*CONDITIONAL,*COST)]
            reasons='; '.join(row[key] for key in ('position_reason','terminal_reason','flow_reason','query_end_reason','aj3d_reason','oa_reason','accs_reason','accr_reason','survival_reason','cost_reason','memory_scope') if row.get(key))
            conditional_tex.append(' & '.join((label,row['domain'],*conditional,escape('; '.join(filter(None, (coverage,reasons))))))+r' \\')
        diagnostics_tex += [r'\hline',r'\end{tabular}']
        conditional_tex += [r'\hline',r'\end{tabular}']
        (output/'diagnostics.tex').write_text('\n'.join(diagnostics_tex)+'\n',encoding='utf-8')
        (output/'conditional_costs.tex').write_text('\n'.join(conditional_tex)+'\n',encoding='utf-8')
    return tables
