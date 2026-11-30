import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))
import paths as _project_paths

from experiment_paths import *
import argparse,sys,time
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
import numpy as np
import query_scope as scope
from scipy.optimize import linear_sum_assignment
from scipy.stats import skew
from threadpoolctl import threadpool_limits
from desalign_baseline import BASE

def metrics(pred,gold,U):
    counts=[scope.counts(pred[u],gold[u]) for u in U]
    return dict(acc=float((pred==gold).mean()),query_f1=scope.f1(counts),TP_FP_FN=np.sum(counts,axis=0).tolist(),mapping=pred.tolist())

def decode(S):
    row=S.argmax(1)
    r,p=linear_sum_assignment(S,maximize=True)
    assert np.array_equal(r,np.arange(len(S)))
    return [('row',row),('dense',p)]

def process(ds,seed):
    stem=stage(ds,seed); start=time.perf_counter()
    result=OUT/'raw'/(stem+'_eval.json')
    if result.exists():return
    seal(ds)
    label=config(ds)
    a=read(OUT/'raw'/(stem+'_train.json')); assert a['complete'] and a['mask_ratio']==0
    e=[np.load(W/'emb'/f'{stem}_d{d}.npy',mmap_mode='r') for d in range(3)]
    def score(L,G): return sum(z[L]@z[G].T for z in e)/3
    out=dict(dataset=ds,labels=BUDGET[ds],config=label,seed=seed,checkpoint_sha256=a['checkpoint_sha256'],main=[],continuation=[],scope_cases=[])
    m=read(R/'confirmatory_v27'/(tag(ds)+'_identities.json'));gallery=np.asarray(m['gallery'])
    for b in range(4):
        for reg in ('closed','expanded'):
            workload=R/'confirmatory_v27'/f'{tag(ds)}_block{b}_{reg}_workload.npz'
            with np.load(workload) as z:
                S=score(z['left'],z['right'])
                for dec,p in decode(S):out['main'].append(dict(block=b,regime=reg,decoder=dec,**metrics(p,z['gold'],z['coarse_U'])))
    cont=read(R/'candidate_v29'/(tag(ds)+'_manifest.json'))
    assert cont['parent_seal_sha256']==m['original_sealed_list_sha256']
    with np.load(R/'candidate_v29'/(tag(ds)+'_workload.npz')) as z:
        for size in (256,1024):
            right=np.asarray(cont['nested_target_order'][:size]);order=np.random.default_rng(29002+size).permutation(size)
            gold=np.argsort(order)[:256]
            for dec,p in decode(score(cont['sources'],right)[:,order]):
                out['continuation'].append(dict(targets=size,decoder=dec,**metrics(p,gold,z['coarse_U'])))
    fullleft=np.asarray([int(l.split(b'\t',1)[0]) for l in (BASE/ds/'ent_ids_1').read_bytes().splitlines() if l])
    den=scope.density(e[0],fullleft,gallery,W/'prepare'/(stem+'_density.npy'))
    scope.O=OUT/'raw'/'scope';scope.O.mkdir(exist_ok=True)
    for b in range(4):
        left,gold,keys,path=blockdata(ds,b);gold=np.asarray(gold)
        with np.load(path) as z:U=z['U'];np.testing.assert_array_equal(z['gold'],gold)
        base=e[0][left]@e[0][gallery].T
        S=(base+e[1][left]@e[1][gallery].T+e[2][left]@e[2][gallery].T)/3
        C=scope.top(2*base-den,64)
        for k in (1,4,16,64):
            run=f'{stem}_block{b}_csls10_k{k}'
            scope.evaluate_case(run,S,C[:,:k],gold,U,keys,dict(dataset=ds,seed=seed,block=b,retriever='csls10',k=k,scorer=label))
            out['scope_cases'].append(run)
    out['wall_s']=time.perf_counter()-start
    put(result,out)
if __name__=='__main__':
    with threadpool_limits(2): process(sys.argv[1],int(sys.argv[2]))
