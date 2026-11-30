import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))
import paths as _project_paths

from pathlib import Path
import json,itertools,datetime,csv
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from paths import stage

base=stage('scale')
files=sorted((base/'raw').glob('*_s[012]_n[0-9]*.json'))
raw=[json.loads(f.read_text()) for f in files]; s=pd.DataFrame(r['summary'] for r in raw)
assert len(s)==45 and not s.duplicated(['graph','n','seed']).any()
assert set(s.groupby('graph').size())=={9,12}
s=s.sort_values(['graph','n','seed']);s.to_csv(base/'summary.csv',index=False)
intervals=[];head=[]
for (ds,n),unit in s.groupby(['graph','n']):
    assert set(unit.seed)==set(range(3))
    item=dict(graph=ds,n=n,seeds=3)
    idx=np.random.default_rng(0).integers(3,size=(10000,3))
    for metric in ['lcc_frac','closure_pct','changed_pct','dp_ties','dp_answer_disagree','dp_row_disagree','closure_row_disagree','t_price_s','t_online_s','t_closure_s','t_map_s','price_bytes','map_bytes']:
        v=unit[metric].to_numpy();ci=np.quantile(v[idx].mean(axis=1),[.025,.975])
        intervals.append(dict(graph=ds,n=n,metric=metric,mean=v.mean(),ci_low=ci[0],ci_high=ci[1]))
        item[metric]=v.mean()
    item['min_predicates']=int(unit.nonempty.min());item['timing']='/'.join(sorted(set(unit.timing)))
    head.append(item)
pd.DataFrame(intervals).to_csv(base/'intervals.csv',index=False)
pd.DataFrame(head).to_csv(base/'across_seeds.csv',index=False)
rows=[]
for dat in raw:
    row=dat['summary']
    for i,t in enumerate(dat['predicates']):
        if t:rows.append(dict(graph=row['graph'],n=row['n'],seed=row['seed'],timing=row['timing'],predicate=i,**t))
t=pd.DataFrame(rows)
t.to_csv(base/'raw'/'predicate_times.csv',index=False)
# Pair repeated query keys across prefixes, also expose same-support timings.
sc=[]
for (ds,n),f in t.groupby(['graph','n']):
    sc.append(dict(graph=ds,n=n,n_predicate_seed=len(f),median_per_source_us=(f.online_s/f['size']).median()*1e6,within_n_spearman_size_online_s=spearmanr(f['size'],f.online_s).statistic,median_selected_sources=f['size'].median(),max_selected_sources=f['size'].max()))
pd.DataFrame(sc).to_csv(base/'runtime_by_support.csv',index=False)
lines=['\\begin{tabular}{lrrrrrr}','Graph & Sources & LCC (\\%) & Closure (\\%) & Edge changed (\\%) & DP rows differing & Online (ms) '+chr(92)*2]
for r in head:
    lines.append(f"{r['graph'].replace('_','-')} & {r['n']} & {100*r['lcc_frac']:.2f} & {r['closure_pct']:.2f} & {r['changed_pct']:.2f} & {r['dp_row_disagree']:.0f} & {1000*r['t_online_s']:.2f} "+chr(92)*2)
(base/'table.tex').write_text('\n'.join(lines+['\\end{tabular}'])+'\n')
(base/'log.txt').write_text(f"{len(s)} completed seed-prefix evaluations, {len(t)} nonempty predicate-seed-prefix observations, {s.queried_rows.sum()} queried rows. Sum of case wall times excluding retrieval {s.wall_s.sum():.2f} seconds. See timing field and isolation events.\n")
