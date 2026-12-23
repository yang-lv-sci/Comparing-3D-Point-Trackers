"""Summarize archived full adapter.predict timings. No model or GPU needed."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
DETAIL = HERE / 'inference-times.csv'
SUMMARY = HERE / 'inference-time-summary.csv'
SCOPES = {
    'full adapter.predict; excludes input decode, first parent model load and output serialization': 'adapter',
    'full adapter.predict, synchronized on all leased CUDA devices; excludes input decode and parent model load': 'team',
}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return row['model'], row['domain'], row['sequence']


def extract(row):
    data = (HERE / row['source']).read_bytes()
    if hashlib.sha256(data).hexdigest() != row['receipt_sha256']:
        raise ValueError(f'Receipt changed: {key(row)}')
    rec = json.loads(data)
    if rec.get('schema') == 'week2.nullable-terminal.cpu-replay.v1':
        rec = rec['record']
    if (key(rec) != key(row) or rec['status'] != 'success' or rec['prediction_reused']
            or rec['scoring_signature'] != row['scoring_signature']):
        raise ValueError(f'Unexpected receipt: {key(row)}')
    metrics = rec['metrics']
    scope = SCOPES[metrics['timing_scope']]
    return dict(model=row['model'], domain=row['domain'], sequence=row['sequence'],
                seconds_per_video=metrics['seconds_per_video'], timing_scope=scope,
                leased_devices=len(rec['physical_ranks']) if scope == 'team' else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', action='store_true', help='Create both CSVs from the original run directories')
    args = parser.parse_args()
    cases = [r for r in read(HERE / 'per-clip.csv') if r['eight_common'] == 'True']
    if args.extract and (DETAIL.exists() or SUMMARY.exists()):
        raise FileExistsError('Refusing to overwrite archived timings')
    detail = [extract(r) for r in cases] if args.extract else read(DETAIL)
    if list(map(key, cases)) != list(map(key, detail)) or len(set(map(key, cases))) != len(cases):
        raise ValueError('Timing rows differ from the common clips')
    result = []
    for model in dict.fromkeys(r['model'] for r in cases):
        for domain in dict.fromkeys(r['domain'] for r in cases):
            group = [r for r in detail if (r['model'], r['domain']) == (model, domain)]
            times = [float(r['seconds_per_video']) for r in group]
            if not times or not all(math.isfinite(t) and t > 0 for t in times):
                raise ValueError(f'Invalid timing: {model}/{domain}')
            devices = sorted({str(r['leased_devices']) for r in group if r['leased_devices']})
            result.append(dict(model=model, domain=domain, clips=str(len(times)),
                               median_seconds=f'{median(times):.2f}', mean_seconds=f'{fmean(times):.2f}',
                               leased_device_counts=';'.join(devices)))
    if args.extract:
        save(DETAIL, detail)
        save(SUMMARY, result)
    elif result != read(SUMMARY):
        raise ValueError('Timing summary does not match the per-clip data')
    print(f'{len(detail)} timings, {len(result)} model/domain summaries')


if __name__ == '__main__':
    main()
