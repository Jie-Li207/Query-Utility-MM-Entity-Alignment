"""Table 1/2 scoring controls for the additional 128-label seeds."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))
import paths as _project_paths

import argparse
import gc
import sys
import time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from main_tables import CHOSEN, GRAPHS, OLD, ORIG, OUT, RAW, score_run, workload, write_csv
from paths import CODE
sys.path.insert(0,str(CODE/'label_ladder'))
from ladder_train import prepare, read, W
from tfp_numpy import norm,propagate
from threadpoolctl import threadpool_limits

def triples(ds):
    root=ORIG/'public_data/desalign/selected/desalign_datasets'/ds
    return np.concatenate([np.loadtxt(root/f'triples_{s}',dtype=np.int64) for s in [1,2]])

def controls(tag,seed):
    dest=RAW/f'new_controls_{tag}_{seed}.csv'
    if dest.exists():return
    ds=tag.replace('_','/',1)
    kgs,full,present,*rest=prepare(ds,seed)
    del full,present,rest
    f=norm(kgs['images_list'])
    T=triples(ds)
    edge=np.r_[T[:,[0,2]],T[:,[2,0]]]
    n=kgs['ent_num']
    A=csr_matrix((np.ones(len(edge),np.float32),(edge[:,0],edge[:,1])),shape=(n,n))
    A.sum_duplicates()
    A.data[:]=1
    A=A.multiply(1/np.maximum(np.asarray(A.sum(1)),1)).tocsr()
    Z0=np.zeros((n,128),np.float32)
    for j,(a,c) in enumerate(kgs['train_ill']):
        Z0[a,j]=Z0[c,j]=1
    del kgs
    Z=Z0.copy()
    for _ in range(8):Z=.15*Z0+.85*(A@Z)
    Z=norm(Z)
    rows=[]
    for block in range(4):
        with workload(tag,block,'closed') as z:
            l,r=z['left'],z['right']
            v=f[l]@f[r].T
            anc=Z[l]@Z[r].T
            for label,s in [('Visual cosine',v),('Anchor graph',anc),('Equal mixture',.5*(v+anc))]:
                rows.extend(score_run(tag,seed,block,'closed',label,s,z))
    write_csv(dest,rows)

def des(tag,seed):
    dest=RAW/f'new_des_{tag}_{seed}.csv'
    if dest.exists():return
    arr=[np.load(W/'emb'/f'{tag}_n128_seed{seed}_d{d}.npy',mmap_mode='r') for d in range(3)]
    rows=[]
    for b in range(4):
        for reg in ['closed','expanded']:
            with workload(tag,b,reg) as z:
                l,r=z['left'],z['right']
                base=arr[0][l]@arr[0][r].T
                depth=(base+arr[1][l]@arr[1][r].T+arr[2][l]@arr[2][r].T)/3
                rows.extend(score_run(tag,seed,b,reg,'DES depth 2',depth,z,True))
                if reg=='closed':rows.extend(score_run(tag,seed,b,reg,'DES base',base,z))
    man=read(OLD/f'{tag}_identities.json')
    # Project only final features of requested rows. Propagation uses the full graph.
    selected=np.array(man['test'][:2048]).ravel()
    lookup={int(v):i for i,v in enumerate(selected)}
    ds=tag.replace('_','/',1)
    features=norm(propagate(arr[0],np.array(man['train']),triples(ds),selected,rel_dim=512,mini_dim=16,seed=24001+seed,project_first=True))
    for b in range(4):
        with workload(tag,b,'closed') as z:
            l=[lookup[i] for i in z['left']]
            r=[lookup[i] for i in z['right']]
            rows.extend(score_run(tag,seed,b,'closed','DES + TFP',features[l]@features[r].T,z))
    write_csv(dest,rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('operation',choices=['controls','des'])
    p.add_argument('--graph')
    p.add_argument('--seed',type=int)
    a=p.parse_args()
    with threadpool_limits(2):
        for tag in GRAPHS if a.graph is None else [a.graph]:
            for seed in range(CHOSEN[tag],5) if a.seed is None else [a.seed]:
                if a.operation=='des' and not (W/'emb'/f'{tag}_n128_seed{seed}_d2.npy').exists():
                    continue
                tick=time.monotonic()
                (controls if a.operation=='controls' else des)(tag,seed)
                print(tag,seed,a.operation,round(time.monotonic()-tick,2),flush=True)
                gc.collect()
