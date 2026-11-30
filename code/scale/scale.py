"""Sealed hash-prefix scale replay. Dense gallery scores are transient retrieval batches only."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))
import paths as _project_paths

import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
import argparse, hashlib, json, sys, time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from threadpoolctl import threadpool_limits
import psutil
from paths import CODE, LIB, SOURCE, WORK, stage

src=SOURCE
out=stage("scale")
sys.path[:0]=[str(LIB),str(CODE/"dp_local")]
import catalog_audit as audit
import query_scope as scope
from confirmatory_data import DATASETS
cache=WORK/'scale'
def h(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def tofile(p,dat):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dat,ensure_ascii=True,allow_nan=False),encoding='utf8');tmp.replace(p)

def setup(ds,seed):
    tag=ds.replace('/','_')
    m=read(src/'confirmatory_v27'/f'{tag}_identities.json')
    seal=next(row['seal'] for row in read(stage('preflight')/'raw/seals.json') if row['graph']==ds)
    assert seal==m['original_sealed_list_sha256']
    pairs=np.array(m['test']);left=pairs[:,0];right=np.array(m['gallery'])
    U,keys=scope.graph_queries(ds,left,np.array(m['dev'])[:,0])
    old=src/'revision_v53'/f'{tag}_block0_manifest.json'
    keyref=read(old)['query_keys'] if old.exists() else read(stage('scope_fr')/'raw/block0_manifest.json')['queries']
    assert json.loads(json.dumps(keys))==keyref
    found=list((src/'frozen_v27').glob(f'*__{tag}_block{seed}_initial_node_embeddings.npy'))
    if found:
        assert len(found)==1
        pre=str(found[0]).removesuffix('_node_embeddings.npy')
        embpaths=[Path(pre+suffix+'_node_embeddings.npy') for suffix in ('','_depth1','_depth2')]
    else:
        embpaths=[(WORK/'ladder'/'emb')/f'{tag}_n128_seed{seed}_d{d}.npy' for d in range(3)]
    fname=f'{tag}_seed{seed}_density.npy'
    denpath=next(folder/fname for folder in (src/'revision_v53',WORK/'e5_scope',WORK/'graph/cache') if (folder/fname).exists())
    den=np.load(denpath)
    first=8192 if tag.startswith('FB') else (0 if 'fr_en' in tag else 4096)
    if 'fr_en' in tag:ref=stage('scope_fr')/'raw'/f'{tag}_seed{seed}_block0_csls10_k16.npz'
    else:
        f=f'{tag}_seed{seed}_block0_csls10_k16.npz'
        ref=next(folder/f for folder in (src/'revision_v53',stage('tables')/'raw/scope/new') if (folder/f).exists())
    assert len(left)==m['original_sealed_count'] and len(right)==len(den)
    cache.mkdir(parents=True,exist_ok=True)
    target=cache/f'{tag}_{seed}.npz'
    if not target.exists():
        emb=[np.load(p,mmap_mode='r') for p in embpaths];targets=[np.ascontiguousarray(e[right].T) for e in emb]
        C=np.empty((len(left),16),np.int32); scores=np.zeros_like(C,dtype=np.int64)
        for j in range(0,len(left),256):
            ix=left[j:j+256]
            base=emb[0][ix]@targets[0]
            sim=2*base-den
            cand=np.argsort(-sim,axis=1,kind='stable')[:,:16]
            full=(base+emb[1][ix]@targets[1]+emb[2][ix]@targets[2])/3
            C[j:j+len(ix)]=cand
            scores[j:j+len(ix)]=np.rint(np.take_along_axis(full,cand,axis=1)*1_000_000).astype(np.int64)
        with np.load(ref) as w:
            assert np.array_equal(C[first:first+len(w['C'])],w['C']),(tag,seed,ref)
        with target.with_suffix('.tmp').open('wb') as f:np.savez(f,C=C,scores=scores)
        target.with_suffix('.tmp').replace(target)
        tofile(out/'raw'/f'{tag}_seed{seed}_inputs.json',dict(dataset=ds,seed=seed,sealed_identity_hash=seal,keys=keys,n=len(left),m=len(right),density_sha256=h(denpath.read_bytes()),embedding_paths=list(map(str,embpaths)),reference=str(ref),reference_candidate_block_matches=True,candidate_sha256=h(C.tobytes()),score_sha256=h(scores.tobytes()),source_order_sha256=h(left.tobytes())))
    with np.load(target) as w:C=w['C'];scores=w['scores']
    return C,scores,U

def solve(C,w,m):
    """Original component and within-component CSR ordering, with weights stored on edges."""
    n=len(C);k=C.shape[1]
    labels=scope.components(C,m)
    order=np.argsort(labels,kind='stable')
    groups=np.split(order,np.flatnonzero(np.diff(labels[order]))+1)
    p=np.full(n,-1,np.int64)
    for ix in groups:
        cols=np.unique(C[ix]);jj=np.searchsorted(cols,C[ix]).ravel()
        scores=w[ix].ravel().astype(float)
        costs=1+(scores.max()-scores)/max(float(np.ptp(scores)),1e-12)
        t=len(ix);g=len(cols);rows=np.arange(t)
        mat=csr_matrix((np.r_[costs,np.full(t,2*t+1.)],(np.r_[np.repeat(rows,k),rows],np.r_[jj,g+rows])),shape=(t,g+t))
        rr,cc=min_weight_full_bipartite_matching(mat);assert np.array_equal(rr,rows)
        real=cc<g;p[ix[real]]=cols[cc[real]]
    return p,labels

def one(ds,seed,n,Craw,qraw,U,isolated):
    tag=ds.replace('/','_');outfile=out/'raw'/f'{tag}_s{seed}_n{n}.json'
    if isolated:outfile=outfile.with_suffix('.pending')
    elif outfile.exists():return
    t=time.perf_counter();start=datetime.now(timezone.utc).isoformat()
    cols,C=np.unique(Craw[:n],return_inverse=True);C=C.reshape((n,16))
    q=qraw[:n];m=len(cols);B=int(n)*int(np.ptp(q))+1
    w=q-int(q.min())+B
    p,labels=solve(C,w,m)
    # The unchanged certificate code accepts a dense pair-indexed weight matrix.
    # Fill only candidate edges. Keeping one matrix per case bounds peak memory.
    dense=np.zeros((n,m),dtype=np.int64);np.put_along_axis(dense,C,w,axis=1)
    mask=dense>0
    if n==256:
        pref,lab=scope.edge(dense,C)
        assert np.array_equal(p,pref) and np.array_equal(labels,lab)
    tick=time.perf_counter();prices,tied,_=audit.local_certificate(dense,mask,p);price_s=time.perf_counter()-tick
    del mask
    winners={int(i):int(p[i]) for i in np.flatnonzero(tied)}
    queries=[np.flatnonzero(mask[:n]) for mask in U]
    cachemap=p.copy()
    # Original online_query enumerates the sorted admitted targets for each selected source.
    allowed=np.sort(C,axis=1)
    trace=[]
    for index,subset in enumerate(queries):
        if not len(subset):
            trace.append(None);continue
        a=time.perf_counter();online=audit.online_query(dense,allowed,prices,winners,subset);online_s=time.perf_counter()-a
        a=time.perf_counter();cached=cachemap[subset];cached_s=time.perf_counter()-a
        a=time.perf_counter();closure=np.flatnonzero(np.isin(labels,labels[subset]));re=solve(C[closure],w[closure],m)[0][np.searchsorted(closure,subset)];closure_s=time.perf_counter()-a
        local=solve(C[subset],w[subset],m)[0]
        if isolated and (index+1)%10==0:print(tag,seed,n,'completed predicate',index+1,'of',len(queries),flush=True)
        trace.append(dict(size=len(subset),closure=len(closure),changed=scope.answer(cached)!=scope.answer(local),dp_answer=scope.answer(online)!=scope.answer(cached),dp_rows=int((online!=cached).sum()),closure_rows=int((re!=cached).sum()),online_s=online_s,cache_s=cached_s,closure_s=closure_s))
    non=[r for r in trace if r]
    sums=lambda k:sum(r[k] for r in non)
    row=dict(graph=ds,n=n,seed=seed,k=16,decoder='Edge',gallery_targets=len(read(src/'confirmatory_v27'/f'{tag}_identities.json')['gallery']),union_targets=m,n_predicates=len(trace),nonempty=len(non),queried_rows=sums('size'),lcc_frac=float(np.bincount(labels).max()/n),closure_pct=100*sums('closure')/(len(non)*n),changed_pct=100*sums('changed')/len(non),dp_ties=int(tied.sum()),dp_answer_disagree=sums('dp_answer'),dp_row_disagree=sums('dp_rows'),closure_row_disagree=sums('closure_rows'),t_price_s=price_s,t_online_s=sums('online_s'),t_closure_s=sums('closure_s'),t_map_s=sums('cache_s'),price_bytes=cols.astype(np.int64).nbytes+prices.nbytes+16*len(winners),map_bytes=p.nbytes,timing='E9-guarded' if isolated else 'non-isolated',start_utc=start,wall_s=time.perf_counter()-t)
    tofile(outfile,dict(summary=row,predicates=trace,assignment_sha256=h(p.tobytes()),prices_sha256=h(prices.tobytes()),cardinality_bonus=B))
    print(tag,seed,n,'closures',round(row['closure_pct'],2),'time',round(row['wall_s'],2),'disagreements',row['dp_row_disagree'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--graph',choices=DATASETS);ap.add_argument('--seed',type=int);ap.add_argument('--sizes',choices=['small','large','all','prepare'],default='all');ap.add_argument('--guarded',action='store_true');args=ap.parse_args()
    (out/'raw').mkdir(parents=True,exist_ok=True)
    threadpool_limits(2)
    if args.guarded:psutil.Process().cpu_affinity([0,2])
    for ds in ([args.graph] if args.graph else DATASETS):
        for seed in ([args.seed] if args.seed is not None else range(3)):
            c,q,u=setup(ds,seed)
            for n in sorted(set(min(z,len(c)) for z in (256,1024,4096,len(c)))):
                if args.sizes=='prepare' or (args.sizes=='small' and n==len(c)) or (args.sizes=='large' and n!=len(c)):continue
                one(ds,seed,n,c,q,u,args.guarded)




