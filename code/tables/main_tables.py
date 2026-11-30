"""Replay persisted mappings for Tables 1 and 2 and combine seed-balanced runs."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))
import paths as _project_paths

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from paths import SOURCE, stage

OUT = stage("tables")
ORIG = SOURCE
OLD = ORIG / "confirmatory_v27"
RAW = OUT / "raw/main"
RAW.mkdir(parents=True,exist_ok=True)
GRAPHS = ["FBDB15K_norm","FBYG15K_norm","DBP15K_zh_en","DBP15K_fr_en"]
ABBR = dict(zip(GRAPHS,["FB--DB","FB--YG","ZH--EN","FR--EN"]))
CDNAME = {50:"CDMEA 50",200:"CDMEA 200"}
ORDER = ["Visual cosine","Anchor graph","Equal mixture","DES base","DES depth 2","DES + TFP","CDMEA 50","CDMEA 200"]
CHOSEN = dict(zip(GRAPHS,[3,2,3,2]))

def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def workload(tag,block,regime):
    return np.load(OLD / f"{tag}_block{block}_{regime}_workload.npz")

def evaluate(tag,seed,block,regime,name,decoder,p,z,sha):
    g,U=z['gold'],z['coarse_U']
    assert (z['coarse_V']).all()
    assert len(p)==len(g) and (p>=0).all()
    counts=np.array([[len(set(p[u])&set(g[u])),len(set(p[u])),len(set(g[u]))] for u in U])
    tp,pred,true=counts.sum(0)
    return dict(graph=tag,seed=seed,block=block,regime=regime,learner=name,decoder=decoder,
          n=len(g),correct=int((p==g).sum()),tp=int(tp),pred=int(pred),gold=int(true),
          identity_accuracy=float((p==g).mean()),query_f1=float(2*tp/(pred+true)),score_sha256=sha)

def score_run(tag, seed, block, regime, learner, scores, z, include_row=False):
    sha=hashlib.sha256(scores.tobytes()).hexdigest()
    rows=[evaluate(tag,seed,block,regime,learner,"dense",linear_sum_assignment(scores,maximize=True)[1],z,sha)]
    if include_row:
        rows.append(evaluate(tag,seed,block,regime,learner,"row",scores.argmax(1),z,sha))
    return rows

def original():
    for tag in GRAPHS:
        rows=[]
        for seed in range(CHOSEN[tag]):
            folder='desalign_v21_gpu' if tag.startswith('FBDB') or (seed==1 and tag in ['FBYG15K_norm','DBP15K_fr_en']) else 'desalign_v11'
            prefix=f'{folder}__{tag}_block{seed}'
            for b in range(4):
                for regime in ['closed','expanded']:
                    suffix=f'_initial_test{b}_{regime}'
                    cases=[('DES depth 2',prefix+suffix+'_depth2')]
                    if regime=='closed':
                        cases.extend([('DES base',prefix+suffix+'_depth0'),('DES + TFP','TFP__'+prefix+suffix)])
                        cases.extend((name,f'{f}__{tag}_seed{seed}'+suffix) for name,f in zip(ORDER,['visual_zero_shot','anchor128','visual_anchor_equal']))
                        if tag==GRAPHS[0] or seed==0:
                            pref='cdmea_v14__block0' if tag==GRAPHS[0] and seed==0 else f'cdmea_v23_gpu__{tag}_block{seed}'
                            cases.extend((CDNAME[e],pref+f'_epoch{e}'+suffix+'_CDI_CSLS') for e in CDNAME)
                    with workload(tag,b,regime) as z:
                        for name,stem in cases:
                            meta=json.loads((OLD/'results'/f'{stem}.json').read_text())
                            with np.load(OLD/'results'/f'{stem}.npz') as maps:
                                for dec in ['dense','row'] if name=='DES depth 2' else ['dense']:
                                    r=evaluate(tag,seed,b,regime,name,dec,maps[dec],z,meta['score_sha256'])
                                    ref=next(m for m in meta['rows'] if m['decoder']==dec and m['query_set']=='coarse')
                                    assert abs(ref['micro_f1']-r['query_f1'])<1e-12 and r['identity_accuracy']==ref['entity_accuracy']
                                    rows.append(r)
        write_csv(RAW/f'original_{tag}.csv',rows)

def ci(x):
    rng=np.random.default_rng(0)
    s,b=x.shape
    a=rng.integers(s,size=(10000,s)); k=rng.integers(b,size=(10000,b))
    vals=x[a[:,:,None],k[:,None,:]].mean((1,2))
    return (x.mean(),*np.percentile(vals,[2.5,97.5]))

def aggregate():
    from collections import defaultdict
    groups=defaultdict(dict)
    for path in sorted(RAW.glob('*.csv')):
        for r in csv.DictReader(path.open(encoding='utf8')):
            tag,name=r['graph'],r['learner']
            for metric in ['identity_accuracy','query_f1']:
                k=(tag,r['regime'],name,r['decoder'],metric)
                coord=(int(r['seed']),int(r['block']))
                assert coord not in groups[k], (k,coord,path)
                groups[k][coord]=float(r[metric])*100
    summary=[]
    for (tag,regime,name,decoder,metric),cells in groups.items():
        count=(3 if tag==GRAPHS[0] else 1) if name.startswith('CDMEA') else CHOSEN[tag]
        want=3 if name.startswith('CDMEA') else 5
        seeds=sorted({s for s,b in cells if all((s,k) in cells for k in range(4))})
        data=np.array([[cells[s,b] for b in range(4)] for s in seeds])
        orig=ci(data[[s<count for s in seeds]])
        cur=ci(data)
        for panel in ([1,2] if name=='DES depth 2' and regime=='closed' and decoder=='dense' else [1] if name=='DES depth 2' else [2]):
            summary.append(dict(table=panel,graph=tag,regime=regime,learner=name,decoder=decoder,metric=metric,unit="percent",
                       original_seeds=count,old_mean=orig[0],old_lo=orig[1],old_hi=orig[2],
                       available_seeds=','.join(map(str,seeds)),target_seeds=want,balanced_complete=len(seeds)==want,
                       available_mean=cur[0],available_lo=cur[1],available_hi=cur[2]))
    write_csv(OUT/'main_summary.csv',summary)
    return summary
if __name__=='__main__':
    if '--replay' in sys.argv: original()
    aggregate()
