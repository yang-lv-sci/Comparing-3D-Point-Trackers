"""Recount the published comparison from its CSVs without model dependencies."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

REPORT = Path(__file__).resolve().parents[1] / 'output_results/reports/Week4'
DIAGNOSTIC = 'spatrackerv2'


def rows(name):
    with (REPORT / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    audit = json.loads((REPORT / 'metrics-audit.json').read_bytes())
    digest = hashlib.sha256((REPORT / 'per-clip.csv').read_bytes()).hexdigest()
    check(digest == audit['files']['per-clip.csv'], 'per-clip.csv digest mismatch')
    models = audit['models']
    domains = audit['common_by_domain']
    clips = rows('per-clip.csv')
    records = {(r['model'], r['domain'], r['sequence']): r for r in clips}
    check(len(records) == len(clips), 'duplicate case')
    summary = rows('summary.csv')
    means = {(r['model'], r['domain'], r['scope']): r for r in summary}
    check(len(means) == len(summary) == 2 * len(models) * len(domains), 'summary rows')
    counts = Counter()
    wins = Counter()
    for domain, expected in domains.items():
        manifest = REPORT.parents[2] / 'metadata/frozen' / (domain + '.json')
        ids = set(json.loads(manifest.read_bytes())['sequences'])
        own = {m: {s for s in ids if records[m, domain, s]['status'] == 'success'} for m in models}
        common = set.intersection(*own.values())
        check(sorted(common) == expected, f'{domain}: common IDs')
        for m in models:
            counts[m] += len(own[m])
            for scope, pool in [('own', own[m]), ('eight', common)]:
                row = means[m, domain, scope]
                check(int(row['clips']) == len(pool), (m, domain, scope))
                for metric in ['mse_pos_xyz', 'mse_flow_xyz', 'epe3d', 'flow_epe3d', 'apd3d']:
                    value = fmean(float(records[m, domain, s][metric]) for s in pool)
                    if domain == 'adt' and metric != 'apd3d':
                        value *= 10000 if metric.startswith('mse_') else 100
                    check(math.isclose(float(row[metric]), value, rel_tol=1e-12), (m, domain, scope, metric))
        by_model = Counter()
        for s in common:
            scores = {}
            for m in models:
                if m == DIAGNOSTIC:
                    continue
                case = records[m, domain, s]
                scores[m] = float(case['mse_pos_xyz']) + float(case['mse_flow_xyz'])
            best = min(scores.values())
            winners = [m for m, value in scores.items() if value == best]
            for m in winners:
                by_model[m] += 1 / len(winners)
        wins.update(by_model)
        print(f'{domain}: {len(common)}/{len(ids)}', dict(by_model))
    check(sum(counts.values()) == audit['checked'], 'successful count')
    total = sum(map(len, domains.values()))
    check(math.isclose(sum(wins.values()), total), 'win count')
    print(f'{sum(counts.values())}/{len(clips)} successful, {total} common clips')
    for m in sorted(models, key=lambda name: -wins[name]):
        result = 'diagnostic only' if m == DIAGNOSTIC else f'{wins[m]:g} wins ({wins[m]/total:.2%})'
        print(f'{m}: {counts[m]} successful, {result}')


if __name__ == '__main__':
    main()
