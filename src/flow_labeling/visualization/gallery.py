"""Week3/4 selection on verified archives, independent of the original server layout."""
from html import escape
import math

from .review import rank_worst

FIELDS = ('mse_pos_xyz', 'mse_flow_xyz')


def paired_extremes(rows, expected, models):
    # Reuse the same duplicate, frozen membership and per-cell identity checks as worst.
    _, failures = rank_worst(rows, expected, top_k=1)
    by_cell = {(m, d): {} for m in models for d in expected}
    signatures = {d: set() for d in expected}
    for row in rows:
        if row.get('kind') != 'formal' or row.get('status') != 'success' or not row.get('prediction'):
            continue
        model, domain, sequence = (row[k] for k in ('model','domain','sequence'))
        scores = row['metrics']
        if not all(isinstance(scores.get(k), (float,int)) and not isinstance(scores[k], bool)
                   and math.isfinite(scores[k]) and scores[k] >= 0 for k in FIELDS):
            failures.append(dict(model=model, domain=domain, sequence=sequence,
                                 status='missing_metric', reason='requires both position and flow MSE'))
            continue
        signatures[domain].add((scores['recipe_sha256'], scores['metric_sha256'], scores['protocol'],
                                scores.get('distance_unit', scores.get('units'))))
        by_cell[model, domain][sequence] = sum(scores[k] for k in FIELDS)
    selected = {}
    coverage = {}
    for domain, ids in expected.items():
        if len(signatures[domain]) > 1:
            raise ValueError('incompatible scoring identities in '+domain)
        common = set(ids).intersection(*(by_cell[m, domain] for m in models))
        coverage[domain] = dict(paired=len(common), expected=len(ids), sequences=sorted(common))
        for model in models:
            scores = by_cell[model, domain]
            order = sorted(common, key=lambda s: (scores[s], s))
            if not order:
                continue
            ends = [('only', order[0])] if len(order)==1 else [('min', order[0]), ('max', order[-1])]
            for label, sequence in ends:
                selected[model, domain, sequence] = dict(rank=label, mse_sum=scores[sequence])
    return selected, coverage, failures


def write_index(output, run, videos, coverage):
    page = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>轨迹对照复核</title>
<style>html{color-scheme:light dark}body{font:16px/1.6 system-ui,sans-serif;max-width:1280px;margin:auto;padding:24px 16px;overflow-wrap:anywhere}
h1,h2,h3,p{margin:.5em 0}section{display:grid;gap:24px;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr))}
article{min-width:0}video{display:block;width:100%;border-radius:6px}small{font-variant-numeric:tabular-nums}</style>
<h1>轨迹对照复核</h1>''', '<p>批次：'+escape(run)+' · <a href="review.json">查看选择依据与未评分记录</a></p>',
            '<p>左侧为预测，右侧为参考真值。只比较所选模型均有有效评分的同一批视频，按位置 MSE 与 Flow MSE 之和选两端，不跨数据列排名。</p>']
    labels = {'min':'最小', 'max':'最大', 'only':'唯一配对'}
    for domain, pool in coverage.items():
        page.append(f"<h2>{escape(domain)} · 共同有效 {pool['paired']} / {pool['expected']}</h2><section>")
        if not pool['paired']:
            page.append('<p>没有共同有效的视频。</p>')
        for v in videos:
            if v['domain'] != domain:
                continue
            name = escape(v['model']+' · '+v['sequence'])
            mode = ' · '+escape(v['pi4_mode']) if v.get('pi4_mode') else ''
            video, poster = escape(v['video']), escape(v['poster'])
            if not all((output/f).is_file() for f in (v['video'],v['poster'])):
                raise ValueError('missing rendered video or poster')
            page.append(f'''<article><h3>{name} · {labels[v['rank']]}{mode}</h3>
<video controls preload="none" aria-label="{name}" poster="{poster}" src="{video}"></video>
<small>位置 MSE {v['metrics']['mse_pos_xyz']:.6g} · Flow MSE {v['metrics']['mse_flow_xyz']:.6g} · <a href="{video}">打开视频</a></small></article>''')
        page.append('</section>')
    (output/'index.html').write_text('\n'.join(page+['</html>']), encoding='utf-8')
