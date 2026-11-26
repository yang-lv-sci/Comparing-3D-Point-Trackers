"""Author the private Week1 HTML record from verified benched attempts."""
import argparse
from collections import Counter
from html import escape
import json
from math import isfinite
import os
from pathlib import Path
from shutil import which
from statistics import fmean

MODELS=('tapip3d','spatrackerv2')
NAMES={'tapip3d':'TAPIP3D','spatrackerv2':'SpatialTrackerV2'}
DOMAINS={'adt':('ADT',50),'interaction':('SynthVerse Interaction',100),'objects':('SynthVerse Objects',120),
         'embodied':('SynthVerse Embodied',25),'po':('PointOdyssey',50)}
FIELDS={'apd3d':'APD3D','epe3d':'轨迹 EPE3D','mse_pos_xyz':'整段 MSE','rmse_pos_3d':'整段 RMSE','fde3d':'FDE',
        'mse_pos_xyz_terminal':'末帧 MSE','p50':'P50','p90':'P90','flow_epe3d':'Flow-EPE','mse_flow_xyz':'Flow-MSE'}
COND={'aj3d':'AJ3D','oa':'OA'}
COST_FIELDS={'seconds_per_video':'秒/段','peak_vram_bytes':'峰值显存 GiB'}
DISPLAY_FIELDS={**FIELDS,**COND,**COST_FIELDS}
HIGHER={'apd3d','aj3d','oa'}
RANK_FIELD='mse_pos_xyz'


def finite(v):
    return type(v) in (int,float) and isfinite(v)


def key(row):
    return tuple(row[k] for k in ('model','domain','sequence'))


def merge_attempts(original, retry):
    values={key(row):row for row in original}
    if len(values)!=len(original):raise ValueError('duplicate original case')
    replaced=set()
    for new in retry:
        k=key(new); old=values.get(k)
        if not old or old['status']=='success' or k in replaced:
            raise ValueError(f'retry must refer to one original failed case once: {k}')
        for field in ('manifest_sha256','input_sha256','gt_sha256'):
            if old.get('provenance',{}).get(field)!=new.get('provenance',{}).get(field):
                raise ValueError(f'changed frozen case: {k} ({field})')
        if new['status']=='success' and old.get('model_identity')!=new.get('model_identity'):
            raise ValueError(f'changed model identity; report separately rather than mixing model variants: {k}')
        if new['status']=='success':values[k]=new
        replaced.add(k)
    return list(values.values())


def weighted_raw_totals(records, fields):
    """Count-weight the original metric values over jointly scorable clips."""
    good={key(x):x['metrics'] for x in records if x['status']=='success'}
    if len(good)!=sum(x['status']=='success' for x in records):
        raise ValueError('ambiguous pairing: duplicate success key')
    pairs={d:[] for d in DOMAINS}
    for m,d,seq in good:
        if m!=MODELS[0] or (MODELS[1],d,seq) not in good:continue
        pair=tuple(good[model,d,seq] for model in MODELS)
        if any(pair[0].get(k)!=pair[1].get(k) for k in ('protocol','recipe_sha256','distance_unit','squared_unit')):
            raise ValueError(f'paired samples disagree on scoring recipe: {d}/{seq}')
        pairs[d].append(pair)
    result={}
    for field in fields:
        counts={}; values={m:[] for m in MODELS}
        for d,items in pairs.items():
            eligible=[pair for pair in items if all(finite(x.get(field)) for x in pair)]
            if not eligible:continue
            counts[d]=len(eligible)
            for i,m in enumerate(MODELS):values[m].extend(pair[i][field] for pair in eligible)
        result[field]={'n':sum(counts.values()),'counts':counts,
                       'means':{m:fmean(vals) if vals else None for m,vals in values.items()}}
    return result


def cost_summary(records):
    good=[x.get('metrics',{}) for x in records if x['status']=='success']
    secs=[x['seconds_per_video'] for x in good if finite(x.get('seconds_per_video')) and x['seconds_per_video']>0]
    mem=[x['peak_vram_bytes'] for x in good if finite(x.get('peak_vram_bytes')) and x['peak_vram_bytes']>=0]
    return dict(n_time=len(secs),n_memory=len(mem),seconds_per_video=fmean(secs) if secs else None,
                maximum_peak_bytes=max(mem,default=None),mean_peak_bytes=fmean(mem) if mem else None)


def fmt(v):
    return f'{v:.6g}' if finite(v) else 'N/A'


def gib(v):
    return f'{v/2**30:.3f}' if finite(v) else 'N/A'


def table(headers, data):
    return '<div class="table" tabindex="0"><table><thead><tr>'+''.join('<th scope="col">'+escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(
       '<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in data)+'</tbody></table></div>'


def link(origin,path,text):
    return f'<a href="{escape(os.path.relpath(path,origin),quote=True)}">{escape(text)}</a>'


def highlight(values,field):
    present=[x for x in values if finite(x)]
    best=(max if field in HIGHER else min)(present) if len(present)>=2 else None
    show=gib if field=='peak_vram_bytes' else fmt
    return [f'<strong>{show(v)}</strong>' if finite(v) and v==best else show(v) for v in values]


def heading(field):
    return DISPLAY_FIELDS[field]+(' ↑' if field in HIGHER else ' ↓')


def mse_examples(items):
    """Select extremes within each model/dataset; never compare across units."""
    result=[]
    for d in DOMAINS:
        for m in MODELS:
            eligible=[r for r in items if (r['model'],r['domain'])==(m,d) and r['status']=='success'
                      and finite(r['metrics'].get(RANK_FIELD))]
            if not eligible:continue
            best=min(eligible,key=lambda x:(x['metrics'][RANK_FIELD],x['sequence']))
            worst=min(eligible,key=lambda x:(-x['metrics'][RANK_FIELD],x['sequence']))
            if key(best)==key(worst):
                result.append({'row':best,'ranks':['最低 MSE','最高 MSE'],'n':len(eligible)})
            else:
                result.extend(({'row':best,'ranks':['最低 MSE'],'n':len(eligible)},
                               {'row':worst,'ranks':['最高 MSE'],'n':len(eligible)}))
    return result


STYLE='''
/* Research record: one reading column; wide metric tables scroll locally. */
:root{--bg:#f1f6f7;--paper:#ffffff;--ink:#142d3a;--muted:#455b65;--rule:#c5d7dc;--accent:#176169;
 --display:"Microsoft YaHei UI", "PingFang SC",system-ui,sans-serif;--body:system-ui,"Microsoft YaHei",sans-serif;--mono:ui-monospace,Consolas,monospace;}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#121e25;--paper:#182830;--ink:#e6f1f3;--muted:#b7ccd4;--rule:#37505b;--accent:#90ded9;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#121e25;--paper:#182830;--ink:#e6f1f3;--muted:#b7ccd4;--rule:#37505b;--accent:#90ded9;color-scheme:dark}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);font:1rem/1.65 var(--body);font-variant-numeric:tabular-nums}
main{max-width:82rem;margin-inline:auto;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:2.75rem;display:grid;gap:1.4rem;min-width:0}
header{border-block-start:4px solid var(--accent);padding-block:1.25rem .45rem} h1,h2,h3{font-family:var(--display);line-height:1.25;text-wrap:balance;margin:0}
h1{font-size:clamp(2rem,5vw,3.5rem);letter-spacing:-.035em} h2{font-size:1.45rem} h3{font-size:1.1rem}
p{max-width:70ch;margin:0} section{background:var(--paper);border:1px solid var(--rule);padding:clamp(.85rem,2vw,1.5rem);display:grid;gap:.85rem;min-width:0}
.dataset{display:grid;gap:.45rem;min-width:0;padding-block:.45rem} .dataset+.dataset{border-block-start:1px solid var(--rule);padding-top:1rem}
summary{cursor:pointer;color:var(--accent);font-size:.9rem} details>div{margin-block-start:.6rem} ul{margin-block:0;padding-inline-start:1.4rem} li+li{margin-block-start:.3rem}
.nav{display:flex;flex-wrap:wrap;gap:.6rem 1rem;font-size:.88rem} a{color:var(--accent);text-underline-offset:.22em} :focus-visible{outline:2px solid var(--accent);outline-offset:4px}
.flag{font-family:var(--mono);font-size:.83rem;letter-spacing:.045em;color:var(--accent)} .note{color:var(--muted);font-size:.88rem}
.summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,11rem),1fr));gap:.9rem;margin:.9rem 0}
.stat{border-block-start:1px solid var(--rule);padding-block:.55rem;display:grid;gap:.15rem;min-width:0}.stat strong{font-size:1.55rem;line-height:1.22}
.table{max-width:100%;overflow-x:auto;min-width:0} table{border-collapse:collapse;text-align:left;font-size:.89rem;width:100%;font-variant-numeric:tabular-nums}
th{background:var(--bg);font-weight:600;white-space:nowrap} td,th{padding:.43rem .55rem;border-bottom:1px solid var(--rule);vertical-align:top}
td:not(:last-child){white-space:nowrap} code{font-family:var(--mono);overflow-wrap:anywhere}
.examples{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,18rem),1fr));gap:1rem}
figure{margin:0;min-width:0} img{width:100%;max-width:100%;height:auto;border:1px solid var(--rule);display:block} figcaption{padding-block:.5rem;font-size:.85rem}
@media(max-width:40rem){main{padding-block:1.4rem} .summary{gap:.45rem} td,th{padding:.4rem}}
'''


def make_html(out, run, original, rows, cells, weighted, media, notes, reports=None):
    esc=escape; ok=sum(row['status']=='success' for row in rows); expected=len(rows)
    verified=sum(c['scope']=='complete' for c in cells.values()); base=out.parent
    reports=reports or run
    scored_files=[(path,label) for path,label in ((reports/'per_video.csv','逐段指标与成本 CSV'),
                  (reports/'tables.json','汇总指标 JSON')) if path.is_file()]
    ops_files=[(path,label) for path,label in ((run.parent/(run.name+'.log'),'运行日志'),
               (run.parent/(run.name+'.command.sh'),'启动命令'),
               (run.parent/(run.name+'.failure-analysis-final.log'),'失败原因')) if path.is_file()]
    sections=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><title>Week1 实验结果</title><style>',STYLE,'</style></head><body><main>',
     '<header><div class="flag">WEEK 1 · 公开基准评测</div><h1>Week1 实验结果</h1>',
     '<p class="note">'+('完整覆盖' if ok==expected and verified==10 else '部分覆盖 · 未通过全量验收')+'　|　仅记录可核验的推理和评分。</p>',
     '<div class="summary">'+''.join(f'<div class="stat"><span class="note">{esc(k)}</span><strong>{esc(v)}</strong></div>' for k,v in (('成功段数',f'{ok}/{expected}'),('覆盖完整的模型 × 测试集',f'{verified}/10'),('原批次',original['phase'])))+'</div>',
     '<nav class="nav" aria-label="报告目录"><a href="#scores">分测试集</a><a href="#weighted">加权比较</a><a href="#cost">成本</a><a href="#correspondence">样本对照</a><a href="#files">结果文件</a></nav></header>']
    fields=(*FIELDS,*COST_FIELDS,*COND)
    headers=['模型','成功 / 应评',*(heading(f) for f in fields)]
    coverage=Counter((r['model'],r['domain']) for r in rows if r['status']=='success')
    all_models={m:[r for r in rows if r['model']==m] for m in MODELS}
    def performance(measure):
        return {f:highlight([measure[m].get(f) for m in MODELS],f) for f in fields}
    def cost_values(rs):
        stat=cost_summary(rs)
        return {'seconds_per_video':stat['seconds_per_video'],'peak_vram_bytes':stat['maximum_peak_bytes']}
    model_totals={m:{**{f:weighted[f]['means'][m] for f in (*FIELDS,*COND)},**cost_values(all_models[m])} for m in MODELS}
    best=performance(model_totals)
    sections+=['<section id="weighted"><h2>五列原始数值加权总表</h2>',
      '<p><strong>↑ 越高越好，↓ 越低越好；粗体为同列数值最优。</strong>误差和准确率均用原始评分，不归一化。先按测试集取同一段且两模型该项有效的值，再按有效配对段数加权。不同测试集的距离单位及阈值不同；混合单位总值只作描述，不当作某种统一物理单位或官方分数。</p>',
      table(headers,[[NAMES[m],f'{sum(coverage[m,d] for d in DOMAINS)}/345',*(best[f][i] for f in fields)] for i,m in enumerate(MODELS)]),
      '<p class="note">耗时按各模型实际成功且已计时的段数加权；峰值显存取各段中的最大值，不是峰值的平均。两模型成本样本覆盖可能不同。</p>',
      '<details><summary>查看各项的实际加权段数</summary>'+table(['指标',*[d[0] for d in DOMAINS.values()],'有效配对总数'],
          [[heading(f),*(str(weighted[f]['counts'].get(d,0)) for d in DOMAINS),str(weighted[f]['n'])] for f in (*FIELDS,*COND)])+'</details></section>']
    sections+=['<section id="scores"><h2>五个测试集的详细结果</h2><p>每个测试集单独比较两模型。每项先逐段评分，再对各模型有效成功段取均值；有缺项时，两行的成功片段不一定相同，粗体不代表全量排名。</p>']
    for d,(label,n) in DOMAINS.items():
        vals={m:{**cells[m,d],**cost_values([x for x in all_models[m] if x['domain']==d])} for m in MODELS}
        cmp=performance(vals)
        detail=[[NAMES[m],f'{coverage[m,d]}/{n} · '+('完整' if cells[m,d]['scope']=='complete' else '部分'),*(cmp[f][i] for f in fields)]
                for i,m in enumerate(MODELS)]
        units=' / '.join(str(cells[MODELS[0],d].get(k,'—')) for k in ('distance_unit','squared_unit'))
        sections += ['<div class="dataset">',f'<h3>{esc(label)}</h3><p class="note">距离 / 平方单位：{esc(units)}</p>',table(headers,detail)]
        if d=='po':
            sections += ['<p class="note">本轮 PO 的成功预测保存了逐帧可见性，但 WorldTrack 评分器没有计算 AJ3D / OA。N/A 不是 0 分，也不表示轨迹不可见。</p>']
        else:
            for m in MODELS:
                c=cells[m,d]
                for f,label_f in COND.items():
                    if not finite(c.get(f)):
                        sections += [f'<p class="note">{NAMES[m]} {label_f} N/A：{esc(c.get(f+"_reason") or "无符合本列协议的有效样本")}</p>']
        sections += ['</div>']
    sections+=['<h3>AJ3D 和 OA 有什么用？</h3><p><strong>OA（遮挡判断准确率）</strong>看模型是否能判断这个点在某帧可见。比如点被零件挡住，模型仍说它可见，OA 会记错。<strong>AJ3D（平均 Jaccard）</strong>同时要求可见性判断和三维位置正确：只有预测为可见且位置满足测试集距离阈值时才记入正确重合，误报可见也会受到惩罚。两项用来判断遮挡场景里的可靠性，不能替代 MSE 或 EPE。</p><p class="note">它们只在有原生可见性输出且该测试集协议定义了这两项时报告；不适用留 N/A，不参与加权。</p></section>']
    sections+=['<section id="cost"><h2>耗时与显存口径</h2><p>秒/段是成功样本同步 <code>adapter.predict</code> 的均值，含预处理、几何估计、追踪和后处理，不含父模型首次加载、输入解码、写盘或评分。峰值显存用设备采样峰值减父模型加载前的基线，含几何子进程，也可能受同卡并发影响。各表显示逐段峰值中的最大值。</p></section>']
    sections+=['<section id="correspondence"><h2>逐段数值与可视化</h2>',
      '<h3>评测用哪些查询点？</h3><ul><li><strong>ADT：</strong>使用发布标注的全部 <code>queries_xyt</code>，仅重排为内部的 <code>(t,x,y)</code>。</li><li><strong>SynthVerse 三列：</strong>从至少有一帧可见、投影在图内且坐标有效的轨迹中，用固定随机种子 0 无放回选最多 512 点；每点从首次可见帧查询。</li><li><strong>PointOdyssey：</strong>固定取前 64 帧；选首帧可见且投影在图内的点，把首帧作为查询时刻。</li></ul><p>同一段的两模型使用相同的查询、原始帧 ID 和点 ID。模型只得到 RGB 和查询等推理输入，不读评测 GT。</p>',
      '<h3>预测怎样与测试集 GT 对齐？</h3><p>先按视频 ID、原始帧 ID、点 ID 与查询哈希核对对应关系，再使用该测试集的评分坐标系和已保存的逐段官方尺度对齐预测。ADT 和 SynthVerse 在当帧相机坐标评估位置；PO 在首帧相机坐标 <code>camera0</code> 评估。Flow 先统一到 <code>camera0</code> 再比较相邻帧位移。有效位置和配对帧由 GT 掩码和该列协议确定，不因模型自报不确定就删掉分母。没有额外为视频拟合 GT 或对每条轨迹重新对齐。</p>',
      '<h3>视频怎样绘制？</h3><p>左右两栏叠在同一原始 RGB 帧上，左侧是按评分尺度对齐的预测，右侧是 GT。先从已评测查询里按原图查询像素的空间距离做确定性的最远点采样，从最靠近质心的点开始，每段最多显示 12 点，不按误差挑点。两栏用完全相同的点 ID；PO 使用冻结的逐帧相机外参把 <code>camera0</code> 轨迹投回当帧，再用相机内参投影，其他列直接在当帧相机坐标投影。首次查询前、无效投影、出画或有可见性信息时判为不可见的位置不连线。预览以 15 帧/秒播放，不是采集帧率；每段保留正式评测的全部帧。</p>',
      '<h3>按整段 MSE 选出的最好与最差视频</h3><p>每个模型 × 测试集仅在成功且整段 <code>mse_pos_xyz</code> 有效的片段中排序，取最低与最高各一段。不是按末帧 MSE，不跨测试集混排，失败片段没有 MSE 因而不参与。这里比较的是每组已测片段的极值，不是两模型共用同一排序样本。</p>',
      '<div class="examples">']
    if not media:sections+=['<p>本版未生成轨迹视频。逐段数值仍可在原始 CSV 中查阅。</p>']
    for item in media:
        m,d,k=(item[x] for x in ('model','domain','sequence')); title=f'{NAMES[m]} · {DOMAINS[d][0]} · {k}'
        roles='／'.join(item['mse_rank']); mse=fmt(item['metrics'][RANK_FIELD]); units=esc(str(cells[m,d].get('squared_unit','—')))
        sections+=[f'<figure><img loading="lazy" alt="{esc(title,quote=True)} 轨迹对照" src="{esc(item["poster"],quote=True)}"><figcaption><strong>{esc(title)}</strong><br><strong>{esc(roles)}：{mse} {units}</strong>（本组 {item["mse_rank_n"]} 段）<br>轨迹 EPE3D {fmt(item["metrics"]["epe3d"])} · Flow-EPE {fmt(item["metrics"]["flow_epe3d"])} · <a href="{esc(item["video"],quote=True)}">播放对照 MP4</a></figcaption></figure>']
    sections+=['</div></section><section id="files"><h2>推理结果与产物</h2>',f'<p>原运行目录：<code>{esc(str(run))}</code></p>',
      '<p><strong>推理的主要产物是三维点轨迹，不是视频。</strong>每个成功样本的 <code>&lt;模型&gt;/&lt;测试集&gt;/&lt;样本ID&gt;/prediction.npz</code> 是 NumPy NPZ 归档。</p>',
      table(['字段','类型 / 形状','存储内容'],[
          ['<code>tracks</code>','float64 [T,N,3]','T 帧中 N 个查询点的 XYZ 原始预测，未乘评分对齐尺度。'],
          ['<code>visibility</code>','可选 bool [T,N]','模型原生输出的逐帧逐点可见性；不支持时没有此字段。'],
          ['<code>coordinate_frame</code>','标量字符串','XYZ 的坐标参考，例：当帧 camera 或首帧 camera0。'],
          ['<code>metadata</code>','标量 JSON 字符串','含帧 ID、点 ID、查询 SHA-256、成本及运行环境等元信息。原始 RGB 和 GT 不存进这个文件。']]),
      '<ul><li>'+link(base,run/'run.json','run.json')+'：运行配置、每段状态、模型身份与评分签名。</li>'
      '<li><code>prediction.done.json</code>：预测文件 SHA-256 和推理身份签名。<code>request.json</code>：输入包路径和模型选项。<code>status.json</code>、<code>worker.log</code>：单段状态与日志。</li>'
      + ''.join('<li>'+link(base,path,label)+'</li>' for path,label in (*scored_files,*ops_files))+'</ul>']
    if media:sections+=['<p><a href="review-mse-index.json">review-mse-index.json</a> 保存 MSE 排名、视频与图像路径、逐段指标、预测 SHA-256 及评分签名。视频和关键帧属于可视化产物，不参与评分。</p>']
    for note in notes:sections.append(f'<p class="note">{esc(note)}</p>')
    sections+=['</section></main></body></html>']
    return '\n'.join(sections)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path,help='Archived run directory containing run.json')
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--retry-manifest',type=Path)
    p.add_argument('--media',action='store_true')
    p.add_argument('--ffmpeg',help='Local ffmpeg executable, defaults to PATH or imageio-ffmpeg')
    p.add_argument('--note',action='append',default=[])
    a=p.parse_args()
    from ..config import Settings
    from ..evaluation.reporting import render_tables, _score_matches_prediction
    from ..evaluation.reporting_diagnostics import diagnostic_tables
    from ..storage import atomic_json,digest_file
    from .__main__ import _review_sources,_render
    run=a.run.resolve(strict=True); out=a.out.resolve(); manifest=json.loads((run/'run.json').read_text())
    rows=manifest['records']
    expected={(m,d):count for m in MODELS for d,(_,count) in DOMAINS.items()}
    if len(rows)!=len({key(x) for x in rows}) or Counter(key(x)[:2] for x in rows)!=expected:
        raise ValueError('expected a terminal full-attempt run of the two trackers and five Week1 datasets')
    # The serial CLI does not store phase in run.json; it commits that file
    # only after all attempts. Never display a partial column as complete.
    if 'phase' not in manifest:
        manifest['phase']='completed' if all(x['status']=='success' for x in rows) else 'incomplete'
    if manifest['phase'] not in ('completed','incomplete'):
        raise ValueError('the evaluation has not reached a terminal attempted state')
    retry=[]
    if a.retry_manifest:retry=json.loads(a.retry_manifest.read_text())['records']
    combined=merge_attempts(rows,retry)
    for x in combined:
        if x['status']=='success' and not _score_matches_prediction(x):raise ValueError('Unverified scoring receipt: '+str(key(x)))
    settings=Settings.from_file(a.config); selection=manifest['suite']
    if not set(DISPLAY_FIELDS) <= set(selection['metrics']):
        raise ValueError('Week1 HTML requires the ten metrics, costs, and applicable visibility fields')
    reports_dir = run if (run/'tables.json').is_file() else settings.reports_root/run.name
    accurate=render_tables(combined,[],settings.runtime_root,selection=selection)['accuracy']
    diagnostics=diagnostic_tables(combined,accurate,selection=selection)['diagnostics']
    cells={(x['model'],x['domain']):x for x in diagnostics}
    assert set(cells)=={(m,d) for m in MODELS for d in DOMAINS}
    totals=weighted_raw_totals(combined,(*FIELDS,*COND))
    out.parent.mkdir(parents=True,exist_ok=True); assert not out.exists()
    notes=list(a.note)
    notes.append(f'后续诊断补跑尝试：{len(retry)} 段，新增成功 {sum(x["status"]=="success" for x in retry)} 段。')
    notok=Counter(x['model']+'/'+x['domain'] for x in combined if x['status']!='success')
    if notok:notes.append('未成功组合：'+'；'.join(f'{k} {v} 段' for k,v in sorted(notok.items())))
    media=[]
    if a.media:
        from concurrent.futures import ThreadPoolExecutor

        choices=mse_examples(combined)
        _review_sources(settings,[x['row'] for x in choices])
        ffmpeg = a.ffmpeg or which('ffmpeg')
        if not ffmpeg:
            from imageio_ffmpeg import get_ffmpeg_exe
            ffmpeg = get_ffmpeg_exe()
        target=out.parent/'review-mse'; target.mkdir(exist_ok=False)
        def render_choice(choice):
            row=choice['row']
            item=_render(ffmpeg,settings,row,target,points=12,fps=15,trail=12)
            for k in ('poster','video'):
                assert (target/item[k]).stat().st_size>0
                item[k]='review-mse/'+item[k]
            item.update(mse_rank=choice['ranks'],mse_rank_n=choice['n'],
                        prediction_sha256=digest_file(row['prediction']),scoring_signature=row['scoring_signature'],
                        metrics={k:row['metrics'].get(k) for k in (*FIELDS,*COND,*COST_FIELDS)})
            print('MSE example ready',row['model'],row['domain'],row['sequence'],choice['ranks'],flush=True)
            return item
        with ThreadPoolExecutor(max_workers=3) as pool:
            media=list(pool.map(render_choice,choices))
        index=out.parent/'review-mse-index.json'; assert not index.exists()
        atomic_json(index,{'run_id':run.name,'rank_metric':RANK_FIELD,'videos':media})
    with out.open('x',encoding='utf-8') as f:
        f.write(make_html(out,run,manifest,combined,cells,totals,media,notes,reports=reports_dir))
    print(out,flush=True)


if __name__=='__main__':main()
