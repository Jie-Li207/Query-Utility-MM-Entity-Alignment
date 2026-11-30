"""Conditional catalog bootstrap and E11/E12 exports from frozen per-predicate outcomes."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))

import paths as layout
import os
for n in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[n]='1'
import csv
import itertools
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

HERE=layout.stage('catalog');HARM=layout.stage('scope_harm')/'catalog'
SAMPLES=10000

def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))

def save(path,rows):
    def field(v):return '' if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader()
        w.writerows({k:field(v) for k,v in r.items()} for r in rows)

def ci(v):
    valid=v[np.isfinite(v)]
    return tuple(np.quantile(valid,[.025,.975])) if len(valid) else (np.nan,np.nan)

def divide(a,b):
    a,b=np.broadcast_arrays(np.asarray(a,dtype=float),np.asarray(b,dtype=float))
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b>0)

@lru_cache(maxsize=8)
def design(sizes):
    # For a repeated block, the two positions resample predicates independently.
    rng=np.random.default_rng(0);chosen=rng.integers(2,size=(SAMPLES,2));out=[]
    for i in range(2):
        for b,n in enumerate(sizes):
            where=chosen[:,i]==b
            ticks=rng.multinomial(n,np.full(n,1/n),size=int(where.sum())).astype('float64')
            out.append((i,b,where,ticks))
    return chosen,out

def draws(arrs):
    arrs=[np.asarray(a,dtype=float) for a in arrs]
    scalar=arrs[0].ndim==1
    if scalar:arrs=[a[:,None] for a in arrs]
    _,plan=design(tuple(map(len,arrs)));v=np.empty((SAMPLES,2,arrs[0].shape[1]))
    for i,b,w,t in plan:v[w,i,:]=t@arrs[b]
    return v[:,:,0] if scalar else v

def catalog():
    unit=read(HERE/'summary.csv');d=read(HERE/'raw/predicate_metrics.csv')
    keys=('catalog','generator','reranker','k','decoder','rejection')
    u=defaultdict(dict);groups=defaultdict(lambda:[[],[]])
    for r in unit:u[tuple(r[x] for x in keys)][int(r['block'])]=r
    for r in d:groups[tuple(r[x] for x in keys)][int(r['block'])].append(r)
    intervals=[];lookup={}
    for key,blocks in groups.items():
        blockrows=[u[key][b] for b in (0,1)]
        sizes=tuple(map(len,blocks));which,_=design(sizes)
        arrs=[[[float(x[f]) for f in ('full_tp','full_fp','full_fn','local_tp','local_fp','local_fn',
                                      'changed','closure_share')] for x in r] for r in blocks]
        a=draws(arrs)
        full=2*a[:,:,0]/(2*a[:,:,0]+a[:,:,1]+a[:,:,2])
        local=2*a[:,:,3]/(2*a[:,:,3]+a[:,:,4]+a[:,:,5])
        boot={'query_f1':full.mean(1),'f1_delta':(local-full).mean(1),
              'changed_pct':100*(a[:,:,6]/np.array(sizes)[which]).mean(1),
              'closure_pct':100*(a[:,:,7]/np.array(sizes)[which]).mean(1)}
        for field in ('acc','query_f1','changed_pct','f1_delta','closure_pct','lcc_frac','indeg_skew',
                      'hub1_share','dp_ties','dp_answer_disagree','dp_row_disagree','price_bytes','map_bytes'):
            if blockrows[0][field]=='':continue
            values=np.array([float(r[field]) for r in blockrows])
            lo,hi=ci(boot[field] if field in boot else values[which].mean(1))
            r=dict(**dict(zip(keys,key)),metric=field,estimate=values.mean(),ci_low=lo,ci_high=hi,
                   n_blocks=2,predicates_block0=sizes[0],predicates_block1=sizes[1])
            intervals.append(r);lookup[key+(field,)]=r
    save(HERE/'intervals.csv',intervals)
    def get(c,gen,rank,metric):
        return lookup[c,gen,rank,'16','Pool','none',metric]
    evidence=[]
    tex=[r'\begin{table*}[t]',r'\centering',r'\caption{Catalog Pool, $k=16$, rejection off. Percent and conditional bootstrap 95\% intervals. Accuracy uses all 256 source rows in each block.}',r'\begin{tabular}{lllccc}\toprule',r'Catalog & Candidates & Scorer & Pool accuracy & Changed answers & Edge closure \\\midrule']
    for name in sorted({r['catalog'] for r in unit}):
        for gen,rank in itertools.product(('lex','ridge'),repeat=2):
            fields=[]
            for metric in ('acc','changed_pct','closure_pct'):
                x=get(name,gen,rank,metric);scale=100 if metric=='acc' else 1
                v,l,h=[x[k]*scale for k in ('estimate','ci_low','ci_high')]
                fields.append(f'{v:.1f} [{l:.1f},{h:.1f}]')
            tex.append(' & '.join([name,gen,rank,*fields])+r'\\')
        x=get(name,'lex','lex','changed_pct')['estimate'];prev=get(name,'lex','ridge','changed_pct')['estimate']
        inc=get(name,'ridge','lex','changed_pct')['estimate']
        vals=[(get(name,g,r,'lcc_frac')['estimate'],get(name,g,r,'changed_pct')['estimate'])
              for g,r in itertools.product(('lex','ridge'),repeat=2)]
        evidence.append(dict(catalog=name,lex_lex_changed_pct=x,lex_ridge_changed_pct=prev,ridge_lex_changed_pct=inc,
                             x1_under10_and_below_baseline=x<10 and x<prev,x2_inconsistent_above_consistent=inc>x,
                             spearman_lcc_vs_changed_within_catalog=(spearmanr(*zip(*vals)).statistic
                             if len(set(v[0] for v in vals))>1 else np.nan)))
    tex.extend([r'\bottomrule\end{tabular}',r'\end{table*}'])
    (HERE/'table.tex').write_text('\n'.join(tex)+'\n',encoding='utf8');save(HERE/'expectations.csv',evidence)
    association=[]
    for name in [*sorted({r['catalog'] for r in unit}),'combined']:
        for ks in [(16,),(1,4,16,64)]:
            cells=[(val['estimate'],lookup[key[:-1]+('changed_pct',)]['estimate'])
                   for key,val in lookup.items()
                   if (key[0]==name or name=='combined') and int(key[3]) in ks
                   and key[4:]==('Pool','none','lcc_frac')]
            ordered=[np.sign(y2-y1) for x1,y1 in cells for x2,y2 in cells if x1<x2]
            ux=len({x for x,y in cells})
            association.append(dict(catalog=name,ks='/'.join(map(str,ks)),n_cells=len(cells),
                 n_distinct_lcc=ux,spearman_rho=spearmanr(*zip(*cells)).statistic if ux>1 else np.nan,
                 greater_lcc_changed_down=sum(i<0 for i in ordered),greater_lcc_changed_equal=sum(i==0 for i in ordered),
                 greater_lcc_changed_up=sum(i>0 for i in ordered)))
    save(HERE/'structure_association.csv',association)
    dense=defaultdict(list)
    for r in read(HERE/'raw/dense_reference.csv'):
        dense[r['catalog'],r['reranker'],r['decoder']].append(r)
    all_gallery=[]
    for (name,rank,dec),rs in sorted(dense.items()):
        rs.sort(key=lambda r:int(r['block']))
        counts=[]
        for r in rs:
            with np.load(HERE/'raw'/f"dense_{name}_b{r['block']}_{rank}.npz") as a:
                pred=a[dec];g=a['gold']
                def cnt(u):
                    p,t=set(pred[u]),set(g[u]);return [len(p&t),len(p-t),len(t-p)]
                counts.append(np.array([cnt(u) for u in a['U']]))
        s=draws(counts);which,_=design(tuple(map(len,counts)))
        bf=(2*s[:,:,0]/(2*s[:,:,0]+s[:,:,1]+s[:,:,2])).mean(1)
        for metric in ('acc','query_f1'):
            values=np.array([float(r[metric]) for r in rs])
            lo,hi=ci(values[which].mean(1) if metric=='acc' else bf)
            all_gallery.append(dict(catalog=name,reranker=rank,decoder=dec,metric=metric,estimate=values.mean(),
                               ci_low=lo,ci_high=hi,n_blocks=2,n_targets=rs[0]['n_targets']))
    save(HERE/'unrestricted_gallery.csv',all_gallery)

def harm():
    cases=defaultdict(lambda:[[],[]]);price={}
    def key(r):return (r['catalog'],r['generator'],r['reranker'],r['decoder'])
    for r in read(HARM/'raw/predicates.csv'):cases[key(r)][int(r['block'])].append(r)
    for r in read(HARM/'raw/price_cells.csv'):
        price[key(r),int(r['block']),int(r['predicate']),r['price_scope'],r['order']]=np.array(
            [float(r[k]) for k in ('count','sum_cents','mean_cents')])
    summary=[];iv=[];valrows=[];pooled_rows=[];directions=[];tex=[r'\begin{table*}[t]',r'\centering',
        r'\caption{Catalog row F1 in percent, $k=16$, rejection off. The interval is for local minus full in percentage points. The last column conditions on identifier answers that change.}',
        r'\begin{tabular}{llllrrrr}\toprule',r'Catalog & Candidates & Scorer & Decoder & Full & Local & Difference [95\% CI] & Worse (\%) \\\midrule']
    for k,blocks in sorted(cases.items()):
        name,g,s,dec=k;setting=f'{g}_{s}_k16';sizes=tuple(map(len,blocks))
        A=[np.array([[int(r['changed']),float(r['full_row_f1']),float(r['local_row_f1'])] for r in block]) for block in blocks]
        bmean=lambda arrays:float(np.mean([np.mean(a) for a in arrays]))
        changed=[a[:,0].astype(bool) for a in A];cnt=sum(x.sum() for x in changed)
        dif=[a[:,2]-a[:,1] for a in A];worse=sum(((v<0)&b).sum() for v,b in zip(dif,changed))
        equal=sum(((v==0)&b).sum() for v,b in zip(dif,changed))
        better=sum(((v>0)&b).sum() for v,b in zip(dif,changed))
        assert worse+equal+better==cnt
        directions.append(dict(corpus=name,setting=setting,decoder=dec,n_predicates=sum(sizes),n_changed=int(cnt),
                          n_worse=int(worse),n_equal=int(equal),n_better=int(better),
                          frac_worse=divide(worse,cnt).item(),frac_equal=divide(equal,cnt).item(),
                          frac_better=divide(better,cnt).item()))
        both=[np.column_stack([a[:,1],a[:,2],a[:,0],a[:,1]*a[:,0],a[:,2]*a[:,0]]) for a in A]
        samples=draws(both);which,_=design(sizes)
        full=bmean([a[:,1] for a in A]);local=bmean([a[:,2] for a in A])
        bt=((samples[:,:,1]-samples[:,:,0])/np.array(sizes)[which]).mean(1)
        l,h=ci(bt)
        for metric,delta,dist,fa,la in [
            ('row_f1_all_delta',local-full,bt,full,local),
            ('row_f1_changed_delta',divide(sum((v*b).sum() for v,b in zip(dif,changed)),cnt).item(),
             divide((samples[:,:,4]-samples[:,:,3]).sum(1),samples[:,:,2].sum(1)),
             divide(sum(a[v,1].sum() for a,v in zip(A,changed)),cnt).item(),
             divide(sum(a[v,2].sum() for a,v in zip(A,changed)),cnt).item())]:
            lo,hi=ci(dist);iv.append(dict(corpus=name,setting=setting,decoder=dec,metric=metric,estimate=delta,ci_low=lo,ci_high=hi,
                        full=fa,local=la,frac_worse_changed=divide(worse,cnt).item(),n_changed=int(cnt),
                        valid_bootstrap=int(np.isfinite(dist).sum())))
        result='N/A' if not cnt else f'{100*worse/cnt:.1f}'
        tex.append(' & '.join([name,g,s,dec,f'{100*full:.1f}',f'{100*local:.1f}',f'{100*(local-full):+.2f} [{100*l:+.2f},{100*h:+.2f}]',result])+r'\\')
        for scope in (['primary'] if name=='Abt-Buy' else ['primary','GBP','nominal_all']):
            pooled={}
            for j,order in enumerate(('full','local'),1):
                scores=[[] for b in blocks]
                for b,records in enumerate(blocks):
                    for r in records:
                        ix=(k,b,int(r['predicate']),scope)
                        expected=price[ix+('gold',)];actual=price[ix+(order,)]
                        valid=np.isfinite(expected)&np.isfinite(actual)
                        scores[b].append(np.r_[np.where(valid,np.abs(actual-expected),0),np.where(valid,expected,0),valid])
                arrs=list(map(np.array,scores))
                totals=np.concatenate(arrs).sum(0)
                samples_v=draws(arrs).sum(1)
                pooled[order]=(divide(totals[:3],totals[3:6]),divide(samples_v[:,:3],samples_v[:,3:6]))
                for jval,field in enumerate(('count','sum','mean')):
                    lo,hi=ci(pooled[order][1][:,jval])
                    pooled_rows.append(dict(corpus=name,setting=setting,decoder=dec,price_scope=scope,order=order,
                                      metric=field,abs_err_numerator=totals[jval],reference_denominator=totals[3+jval],
                                      n_comparable=int(totals[6+jval]),n_predicates=sum(sizes),
                                      estimate=pooled[order][0][jval],ci_low=lo,ci_high=hi))
                for b,a in enumerate(A):
                    t=arrs[b].sum(0);errs=divide(t[:3],t[3:6]);vals={}
                    for f,e,n in zip(('count','sum','mean'),errs,t[6:]): vals.update({f+'_err':e,f+'_cells':int(n)})
                    valrows.append(dict(corpus=name,setting=setting,block=b,decoder=dec,order=order,price_scope=scope,**vals))
                    if scope!='primary':continue
                    c=changed[b];nch=int(c.sum());delta=dif[b][c]
                    summary.append(dict(corpus=name,setting=setting,seed='deterministic',block=b,decoder=dec,order=order,field='price',
                                    row_f1_all=a[:,j].mean(),row_f1_changed=a[c,j].mean() if nch else np.nan,
                                    frac_worse=np.mean(delta<0) if nch else np.nan,frac_equal=np.mean(delta==0) if nch else np.nan,
                                    frac_better=np.mean(delta>0) if nch else np.nan,n_changed=nch,n_pred=len(a),**vals))
            if scope=='primary':
                ef,sf=pooled['full'];el,sl=pooled['local']
                for j,f in enumerate(('count','sum','mean')):
                    boot=sl[:,j]-sf[:,j];lo,hi=ci(boot)
                    iv.append(dict(corpus=name,setting=setting,decoder=dec,metric=f+'_err_delta',estimate=el[j]-ef[j],ci_low=lo,ci_high=hi,
                        full=ef[j],local=el[j],frac_worse_changed=divide(worse,cnt).item(),n_changed=int(cnt),valid_bootstrap=int(np.isfinite(boot).sum())))
    tex.extend([r'\bottomrule\end{tabular}',r'\end{table*}'])
    (HARM/'table.tex').write_text('\n'.join(tex)+'\n',encoding='utf8')
    save(HARM/'summary.csv',summary);save(HARM/'intervals.csv',iv);save(HARM/'values_by_currency.csv',valrows)
    save(HARM/'pooled_value_errors.csv',pooled_rows)
    save(HARM/'changed_directions.csv',directions)

if __name__=='__main__':
    with threadpool_limits(1):catalog();harm()
