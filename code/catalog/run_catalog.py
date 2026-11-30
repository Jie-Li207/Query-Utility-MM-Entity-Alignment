"""Apply frozen lexical/ridge scores to both selection orders, with the two rejection settings."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))

import paths as layout
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'): os.environ[name]='2'
sys.dont_write_bytecode=True
import numpy as np
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import skew
from threadpoolctl import threadpool_limits
import catalog_audit as orig
from price_queries import cents

HERE=layout.stage('catalog')
RES=layout.ARTIFACTS
HARM=layout.stage('scope_harm')/'catalog'
DATA=layout.WORK/'catalog/data'
CACHE=layout.WORK/'catalog/cache'
OLD=layout.stage('catalog_reference')
SEALS=layout.reference('catalog_seals')
DECODERS=('Row','Edge','Pool','Fixed','Closure')

def save(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def counts(p,g):
    a=set(p[p>=0]);b=set(g[g>=0]);return [len(a&b),len(a-b),len(b-a)]

def f1(c):
    t,p,n=np.asarray(c).sum(axis=0);return 2*t/(2*t+p+n) if 2*t+p+n else 1.

def solve(w,m):
    n,c=w.shape
    dummies=np.full((n,n),-10**12,dtype=np.int64)
    np.fill_diagonal(dummies,0)
    _,p=linear_sum_assignment(np.column_stack([np.where(m&(w>0),w,-10**12),dummies]),maximize=True)
    return np.where(p<c,p,-1)

def remap(p,keys):
    out=np.full(len(p),-1,dtype=int);valid=p>=0;out[valid]=keys[p[valid]];return out

def source_labels(c,m):
    n,k=c.shape
    row=np.repeat(np.arange(n),k);col=n+c.ravel()
    a=csr_matrix((np.ones(2*len(row),dtype=np.uint8),(np.r_[row,col],np.r_[col,row])),shape=(n+m,n+m))
    return connected_components(a,directed=False)[1][:n]

def edge_match(w,mask,labels):
    # The canonical matching is chosen independently within each connected component.
    # This makes closure replay deterministic even for equal, quantized lexical scores.
    out=np.full(len(labels),-1,dtype=int)
    for lab in np.unique(labels):
        ix=np.flatnonzero(labels==lab);cols=np.flatnonzero(mask[ix].any(axis=0))
        z=np.ix_(ix,cols)
        out[ix]=remap(solve(w[z],mask[z]),cols)
    return out

def dense(w,cols,ix):
    sub=w[np.ix_(ix,cols)]
    return remap(solve(sub,np.ones(sub.shape,bool)),cols)

def currency(name,rows):
    cur=[];amount=[]
    for r in rows:
        txt=r['price'].strip()
        if name=='Abt-Buy': v=cents(txt); unit='USD' if v is not None else ''
        elif not txt: v=None;unit=''
        else:
            parts=txt.split();assert len(parts)==1 or parts[1:]==['gbp']
            num=Decimal(parts[0])*100; assert num==int(num)
            v=int(num);unit='GBP' if len(parts)>1 else 'unmarked'
        cur.append(unit);amount.append(-1 if v is None else v)
    return np.array(cur),np.array(amount,np.int64)

def aggregates(p,x):
    vals=x[p[p>=0]]; vals=vals[vals>=0]
    return [len(vals),np.sum(vals,dtype=np.int64) if len(vals) else np.nan,np.mean(vals) if len(vals) else np.nan]

def measure_case(S,C,g,U,price,kind,tau,keys):
    n,m=S.shape;ix_all=np.arange(n);pool=np.unique(C)
    mask=np.zeros((n,m),bool);np.put_along_axis(mask,C,True,axis=1)
    deg=mask.sum(axis=0);labels=source_labels(C,m)
    primary=kind=='none'
    q=np.rint((S if primary else S-tau)*1e6).astype(np.int64)
    mn=int(q[mask].min()); bonus=1+n*int(np.ptp(q[mask]))
    edge_w=q-mn+bonus if primary else q
    # Pool may have fewer columns than rows. A common shift prioritises real matches.
    pool_w=q-int(q.min())+1+n*int(np.ptp(q)) if primary else q
    row=C[ix_all,np.argmax(q[ix_all[:,None],C],axis=1)]
    if not primary: row=np.where(q[ix_all,row]>0,row,-1)
    ef=edge_match(edge_w,mask,labels) if primary else solve(edge_w,mask)
    pf=dense(pool_w,pool,ix_all)
    full={'Row':row,'Edge':ef,'Pool':pf,'Fixed':pf,'Closure':ef}
    arrays={'C':C.astype(np.int32),'gold':g.astype(np.int32),'U':U,'labels':labels.astype(np.int32)}
    for name in DECODERS:
        arrays[name+'_full']=full[name].astype(np.int32)
        arrays[name+'_local']=np.full((len(U),n),-2,dtype=np.int32)
    # Compact target coordinates and indexed prices as in the original graph DP-Local accounting.
    local_mask=mask[:,pool];local_w=edge_w[:,pool];ce=np.searchsorted(pool,C)
    ref=np.where(ef>=0,np.searchsorted(pool,ef),-1)
    prices,ties,_=orig.local_certificate(local_w,local_mask,ref)
    exceptions={int(i):int(ref[i]) for i in np.flatnonzero(ties)}
    arrays.update(price_targets=pool.astype(np.int64),dual_prices=prices,
                  tie_rows=np.flatnonzero(ties).astype(np.int64),tie_winners=ref[ties].astype(np.int64))
    dp_rows=dp_answers=0
    closure_cache={};details=[];harms=[];pricecells=[]
    for j,sel in enumerate(U):
        ix=np.flatnonzero(sel);assert len(ix)
        closure=np.flatnonzero(np.isin(labels,labels[ix]));cl_key=closure.tobytes()
        if cl_key not in closure_cache:
            if len(closure)==n:
                # Solve again, including a full-component closure, as an explicit replay.
                cp=edge_match(edge_w,mask,labels) if primary else solve(edge_w,mask)
            else:
                cp=edge_match(edge_w[closure],mask[closure],labels[closure]) if primary else solve(edge_w[closure],mask[closure])
            closure_cache[cl_key]=cp
        cl=closure_cache[cl_key][np.searchsorted(closure,ix)]
        local_row=C[ix,np.argmax(q[ix[:,None],C[ix]],axis=1)]
        if not primary: local_row=np.where(q[ix,local_row]>0,local_row,-1)
        local={'Row':local_row,'Edge':edge_match(edge_w[ix],mask[ix],source_labels(C[ix],m)) if primary else solve(edge_w[ix],mask[ix]),
               'Pool':dense(pool_w,np.unique(C[ix]),ix),'Fixed':dense(pool_w,pool,ix),'Closure':cl}
        replay=orig.online_query(local_w,ce,prices,exceptions,ix)
        dp_rows+=np.count_nonzero(replay!=ref[ix]);dp_answers+=int(set(replay[replay>=0])!=set(ref[ix][ref[ix]>=0]))
        for name in DECODERS:
            f=full[name][ix];l=local[name];truth=g[ix]
            arrays[name+'_local'][j,ix]=l
            changed=int(set(l[l>=0])!=set(f[f>=0]))
            cf,cc=counts(f,truth),counts(l,truth)
            details.append(dict(**keys,decoder=name,rejection=kind,predicate=j,selected=len(ix),changed=changed,
                                full_tp=cf[0],full_fp=cf[1],full_fn=cf[2],local_tp=cc[0],local_fp=cc[1],
                                local_fn=cc[2],closure_share=len(closure)/n))
            if primary and keys['k']==16 and name in ('Edge','Pool'):
                frow=[2*int(((p==truth)&(p>=0)).sum())/(len(truth)+int((p>=0).sum())) for p in (f,l)]
                harms.append(dict(**keys,decoder=name,predicate=j,selected=len(ix),changed=changed,full_row_f1=frow[0],local_row_f1=frow[1]))
                for label,p in [('gold',truth),('full',f),('local',l)]:
                    for unit,x in price.items():
                        a=aggregates(p,x)
                        pricecells.append(dict(**keys,decoder=name,predicate=j,order=label,price_scope=unit,count=a[0],sum_cents=a[1],mean_cents=a[2]))
    assert dp_rows==dp_answers==0
    if primary: assert np.all(arrays['Closure_local'][U]==np.broadcast_to(ef,U.shape)[U])
    out=[]
    top=max(1,int(np.ceil(.01*m)))
    for name in DECODERS:
        rows=[r for r in details if r['decoder']==name];p=full[name]
        metrics=[f1([[r[o+'_tp'],r[o+'_fp'],r[o+'_fn']] for r in rows]) for o in ('full','local')]
        out.append(dict(**keys,decoder=name,rejection=kind,acc=float(np.mean(p==g)),query_f1=metrics[0],
                        changed_pct=100*np.mean([r['changed'] for r in rows]),f1_delta=metrics[1]-metrics[0],
                        closure_pct=100*np.mean([r['closure_share'] for r in rows]),lcc_frac=np.bincount(labels).max()/n,
                        indeg_skew=float(skew(deg)),hub1_share=float(np.sort(deg)[-top:].sum()/deg.sum()),
                        dp_ties=int(ties.sum()) if name=='Edge' else '',dp_answer_disagree=int(dp_answers) if name=='Edge' else '',
                        dp_row_disagree=int(dp_rows) if name=='Edge' else '',
                        price_bytes=pool.nbytes+prices.nbytes+16*int(ties.sum()) if name=='Edge' else '',
                        map_bytes=ef.nbytes if name=='Edge' else '',matched=int((p>=0).sum()),sources=n,
                        threshold='' if primary else tau,quantized_min=mn,cardinality_bonus=bonus if primary else 0))
    return out,details,harms,pricecells,arrays


def run():
    for n in ('fbdb_pool','fbdb_closed_assign','abt_buy_set_f1','retail_pool','retail_edge'):
        assert any(r['check']==n and r['match']=='True' for r in csv.DictReader((layout.stage('preflight')/'summary.csv').open()))
    assert (RES/'PREREGISTRATION.md').is_file()
    summary=[]; detail=[];hr=[];pr=[];dense_rows=[];receipts=[]
    for name in orig.ARCHIVES:
        a,b,pairs=orig.load(name,DATA);seal=hashlib.sha256(pairs.astype('<i8').tobytes()).hexdigest()
        assert seal==SEALS[name]
        x,la,rb=orig.score(a,b,pairs[:128])
        base_currency,all_prices=currency(name,b)
        tau=json.loads((OLD/(name+'_results.json')).read_bytes())['tau']
        for block,part in enumerate(np.array_split(pairs[256:768],2)):
            cache=CACHE/f'{name}_block{block}_removed0.npz'
            with np.load(cache) as z:
                left,right,g,U,ridge=(z[key] for key in ('left','right','gold','U','scores'))
                anchor_edges=z['edge']
            with np.load(OLD/f'{name}_block{block}.npz') as z:
                for key,arr in [('left',left),('right',right),('gold',g),('U',U)]: np.testing.assert_array_equal(arr,z[key])
                old={key:z[key] for key in ('pool','edge')}
            assert np.array_equal(left,part[:,0]) and np.array_equal(right[g],part[:,1]) and np.array_equal(U,orig.predicates(a,left))
            assert np.array_equal(right,np.setdiff1d(np.arange(len(b)),pairs[:256,1]))
            lex=(x[left]@x[len(a)+right].T).toarray()
            np.testing.assert_allclose(la[left]@rb[right].T,ridge,rtol=0,atol=1e-12)
            mats={'lex':lex,'ridge':ridge};top={gen:np.argsort(-m,axis=1,kind='stable')[:,:64] for gen,m in mats.items()}
            assert np.all(np.take_along_axis(anchor_edges,top['lex'][:,:16],axis=1)) and anchor_edges.sum()==len(left)*16
            cur=base_currency[right];v=all_prices[right];primary='USD' if name=='Abt-Buy' else 'unmarked'
            price={'primary':np.where(cur==primary,v,-1)}
            if name!='Abt-Buy': price['GBP']=np.where(cur=='GBP',v,-1);price['nominal_all']=v
            receipts.append(dict(catalog=name,block=block,left_right_pairs_sha256=seal,
                                 source_zip_sha256=orig.ARCHIVES[name][2],cache_sha256=orig.digest(cache.read_bytes()),
                                 archived_map_sha256=orig.digest((OLD/f'{name}_block{block}.npz').read_bytes()),
                                 price_classes=dict(Counter(cur)),predicates=len(U),gallery=len(right),threshold=tau))
            for reranker,S in mats.items():
                ri,ci=linear_sum_assignment(S,maximize=True);assert np.array_equal(ri,np.arange(len(left)))
                row=np.argmax(S,axis=1)
                np.savez_compressed(HERE/'raw'/f'dense_{name}_b{block}_{reranker}.npz',
                                    gold=g,U=U,Row=row,Assignment=ci)
                for dec,p in [('Row',row),('Assignment',ci)]:
                    dense_rows.append(dict(catalog=name,block=block,reranker=reranker,decoder=dec,
                                           gallery='all',n_targets=S.shape[1],acc=np.mean(p==g),
                                           query_f1=f1([counts(p[u],g[u]) for u in U])))
                for generator,C64 in top.items():
                    for k in (1,4,16,64):
                        keys=dict(catalog=name,block=block,generator=generator,reranker=reranker,k=k)
                        for kind in ('none','calibrated'):
                            ss,dd,hh,pp,arrays=measure_case(S,C64[:,:k],g,U,price,kind,tau,keys)
                            if k==16 and generator=='lex' and reranker=='ridge' and kind=='calibrated':
                                for orig_name,alias in [('edge','Edge'),('pool','Pool')]:
                                    np.testing.assert_array_equal(arrays[alias+'_full'],old[orig_name])
                            fn=f'{name}_b{block}_{generator}_{reranker}_k{k}_{kind}.npz'
                            np.savez_compressed(HERE/'raw'/fn,**arrays)
                            summary.extend(ss);detail.extend(dd);hr.extend(hh);pr.extend(pp)
            print(name,block,'complete',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
    save(HERE/'summary.csv',summary);save(HERE/'raw/predicate_metrics.csv',detail);save(HERE/'raw/dense_reference.csv',dense_rows)
    save(HARM/'raw/predicates.csv',hr);save(HARM/'raw/price_cells.csv',pr)
    (HERE/'raw/seals.json').write_text(json.dumps(receipts,indent=2),encoding='utf8')

if __name__=='__main__':
    (HERE/'raw').mkdir(parents=True, exist_ok=True)
    (HARM/'raw').mkdir(parents=True, exist_ok=True)
    with threadpool_limits(2): run()
