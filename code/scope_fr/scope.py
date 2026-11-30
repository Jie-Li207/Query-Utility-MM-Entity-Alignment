"""Run original Table 4 decoders on FR or on CDMEA's released full-block CDI score."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))

import paths as layout
import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

R=layout.SOURCE
import query_scope as scope
import numpy as np
import faiss
import torch
from export_frozen import jobs as des_jobs
from confirmatory_data import b
from cdmea_retrieval import density3, jobs as cd_jobs

parser=argparse.ArgumentParser()
parser.add_argument('mode',choices=['fr_des','fr_cd','fr_cd_new','same','summarize'])
parser.add_argument('--cache',type=Path,default=layout.WORK/'graph/cache')
parser.add_argument('--extra-state',help='JSON record with dataset, seed, epoch, features (normalized joint/image NPZ), candidate_template (NPZ path with {block} and {k}), verification (export record).')
parser.add_argument('--extend-des',action='store_true')
parser.add_argument('--seed',type=int)
parser.add_argument('--epoch',type=int)
parser.add_argument('--fr-same',action='store_true',help='Write distinctly labelled FR-CDI self-reranking results.')
args=parser.parse_args()
O=layout.stage('scope_fr')
raw=O/'raw'
raw.mkdir(parents=True, exist_ok=True)
if args.fr_same:
    raw=raw/'same_source'
    raw.mkdir(parents=True,exist_ok=True)
scope.O=raw
cache=args.cache
cache.mkdir(parents=True,exist_ok=True)
def read(p):
    return json.loads(p.read_text('utf8'))
def des_embeddings(tag,seed,folder):
    prefix=folder+'__'+tag+f'_block{seed}_initial'
    return [np.load(R/'frozen_v27'/(prefix+d+'_node_embeddings.npy'),mmap_mode='r') for d in ('','_depth1','_depth2')]
def csls3(emb,left,right):
    a=emb[left]@emb[right].T
    return 2*a-np.partition(a,-3,axis=1)[:,-3:].mean(1)[:,None]-np.partition(a,-3,axis=0)[-3:].mean(0)[None,:]
def top(s):
    return scope.top(s,64)
def run_case(tag,seed,blk,gen,k,S,C,gold,U,keys,**extra):
    stem=f'{tag}_seed{seed}_block{blk}_{gen}_k{k}'
    if (raw/(stem+'.json')).is_file(): return
    scope.evaluate_case(stem,S,C[:,:k],gold,U,keys,dict(dataset=tag,seed=seed,block=blk,retriever=gen,k=k,**extra))
def fr_groups():
    ds='DBP15K/fr_en'; tag=ds.replace('/','_')
    man=read(R/'confirmatory_v27'/f'{tag}_identities.json')
    dev=np.asarray(man['dev'])[:,0]; right=np.asarray(man['gallery'])
    fullleft=np.asarray([int(line.split(b'\t',1)[0]) for line in (b.BASE/ds/'ent_ids_1').read_bytes().splitlines() if line])
    lookup={i:j for j,i in enumerate(right)}
    blocks=[]
    for blk in range(4):
        pair=np.asarray(man['test'][192*blk:192*(blk+1)])
        left=pair[:,0]; gold=np.array([lookup[i] for i in pair[:,1]])
        U,keys=scope.graph_queries(ds,left,dev)
        info=dict(graph=tag,block=blk,seal=man['original_sealed_list_sha256'],cohort='reused, not an independent holdout',main_offsets=[192*blk,192*(blk+1)],source_ids=left.tolist(),gold=gold.tolist(),queries=keys)
        scope.dump(raw/f'block{blk}_manifest.json',info)
        blocks.append((left,gold,U,keys))
    return tag,right,fullleft,blocks
def fr_des():
    tag,right,fullleft,blocks=fr_groups()
    jobs=[('DBP15K/fr_en',seed,'new') for seed in [2,3,4]] if args.extend_des else list(des_jobs())
    for ds,seed,folder in jobs:
        if ds!='DBP15K/fr_en': continue
        emb=([np.load((layout.WORK/'ladder/emb')/f'{tag}_n128_seed{seed}_d{d}.npy',mmap_mode='r') for d in range(3)]
             if folder=='new' else des_embeddings(tag,seed,folder))
        target=np.ascontiguousarray(emb[0][right])
        den=scope.density(emb[0],fullleft,right,cache/f'{tag}_seed{seed}_density.npy')
        index=faiss.IndexHNSWFlat(emb[0].shape[1],16,faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction=100;index.hnsw.efSearch=64
        index.add(target)
        for blk,(left,gold,U,keys) in enumerate(blocks):
            base=emb[0][left]@target.T
            S=(base+emb[1][left]@emb[1][right].T+emb[2][left]@emb[2][right].T)/3
            for gen,C in [('cosine',top(base)),('csls10',top(2*base-den)),('hnsw',index.search(np.ascontiguousarray(emb[0][left]),64)[1])]:
                for k in (1,4,16,64):
                    run_case(tag,seed,blk,gen,k,S,C,gold,U,keys,scorer='DESAlign_depth2')
def cd_block_run(J,I,emb,seed,epoch,tag,right,left,gold,U,keys,blk,jd,imd,err):
    C=top(2*(J[left]@J[right].T)-jd-.2*(2*(I[left]@I[right].T)-imd))
    if args.fr_same:
        # Freeze CDI once on the full block and gallery exactly as in E6.
        S=.5*(csls3(J,left,right)-.2*csls3(I,left,right))-.2
        scorer='CDI_CSLS3'
        ref=O/'raw'/f'{tag}_seed{seed}_block{blk}_CDMEA{epoch}_k64.npz'
        with np.load(ref) as saved:assert np.array_equal(C,saved['C'])
    else:
        S=sum(e[left]@e[right].T for e in emb)/3
        scorer='DESAlign_depth2'
    for k in [1,4,16,64]:
        run_case(tag,seed,blk,f'CDMEA{epoch}',k,S,C,gold,U,keys,scorer=scorer,development_max_error=err)

def fr_cd_new():
    tag,right,fullleft,blocks=fr_groups()
    seed=args.seed;epoch=args.epoch
    assert seed in [1,2] and epoch in [50,200]
    name=f'{tag}_block{seed}_epoch{epoch}'
    state=read(layout.stage('tables')/'raw/cdmea_training'/(name+'_export.json'))
    f=(layout.WORK/'seed_balance/cdmea')/(name+'_features.npz')
    import hashlib
    with f.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==state['features_sha256']
    with np.load(f) as z:J,I=z['joint'],z['image']
    err=state['development_max_error'];assert err<1e-5
    if seed==1:emb=des_embeddings(tag,1,'desalign_v21_gpu')
    else:emb=[np.load((layout.WORK/'ladder/emb')/f'{tag}_n128_seed{seed}_d{d}.npy',mmap_mode='r') for d in range(3)]
    jd=density3(J,fullleft,right,cache/f'{name}_joint_density.npy')
    imd=density3(I,fullleft,right,cache/f'{name}_image_density.npy')
    for blk,(left,gold,U,keys) in enumerate(blocks):
        cd_block_run(J,I,emb,seed,epoch,tag,right,left,gold,U,keys,blk,jd,imd,err)

def fr_cd():
    from types import SimpleNamespace
    import desalign_crosskg as cross
    from cdmea_cpu.models import MultiModalEncoderDualNew
    from cdmea_chunked import ChunkedRRGAT
    from cdmea_baseline import graph_arrays
    tag,right,fullleft,blocks=fr_groups()
    ds='DBP15K/fr_en'
    kgs,full,_,dev_l,dev_r,*_=cross.prepare(ds,0)
    a=SimpleNamespace(cuda=False,attr_dim=300,img_dim=300,hidden_units='300,300,300',heads='2,2',tau=.1,dropout=0.,gph_no_proxy=True,fusion_id=10,inner_view_num=4,with_weight=1,use_multi_loss=False,structure_encoder='RRGAT-gphimg',dist=2,csls_k=3)
    if kgs['att_features'].shape[1]<1000:kgs['att_features']=np.pad(kgs['att_features'],((0,0),(0,1000-kgs['att_features'].shape[1])))
    model=MultiModalEncoderDualNew(args=a,ent_num=kgs['ent_num'],img_feature_dim=full.shape[1],img_features=torch.nn.functional.normalize(torch.from_numpy(kgs['images_list'])),rel_features=torch.from_numpy(kgs['rel_features']).float(),att_features=torch.from_numpy(kgs['att_features']).float(),**graph_arrays(b.BASE/ds,kgs['ent_num']))
    model.e_encoder.__class__=ChunkedRRGAT; model.r_encoder.__class__=ChunkedRRGAT
    del kgs,full
    emb=des_embeddings(tag,0,'desalign_v11')
    for epoch in [50,200]:
        path=R/'cdmea_v23_gpu'/f'{tag}_block0_epoch{epoch}.pt'
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.eval()
        with torch.no_grad():
            _,im,_,_,joint=model.joint_emb_generate(only_joint=False)
            dev=-(model.compute_csls_dis(joint,dev_l,dev_r)-.2*model.compute_csls_dis(im,dev_l,dev_r)).numpy()/4
            ref=np.load(path.with_name(path.stem+'_initial_scores.npz'))['normalized']
            err=float(np.abs(dev-ref).max())
            assert err<1e-5,err
            J=torch.nn.functional.normalize(joint).numpy();I=torch.nn.functional.normalize(im).numpy()
        jd=density3(J,fullleft,right,cache/f'{tag}_cd{epoch}_joint.npy')
        imd=density3(I,fullleft,right,cache/f'{tag}_cd{epoch}_image.npy')
        for blk,(left,gold,U,keys) in enumerate(blocks):
            cd_block_run(J,I,emb,0,epoch,tag,right,left,gold,U,keys,blk,jd,imd,err)
def same():
    states=[]
    if args.extra_state:
        states=[read(Path(args.extra_state))]
    else:
        for ds,seed,folder,stem,epoch in cd_jobs():
            tag=ds.replace('/','_');name=f'{tag}_cdmea_seed{seed}_epoch{epoch}'
            ver=R/'revision_v53'/(name+'_export.json')
            assert read(ver)['checkpoint_sha256']==scope.sha((R/folder/f'{stem}_epoch{epoch}.pt').read_bytes())
            states.append(dict(dataset=ds,seed=seed,epoch=epoch,features=R/'revision_v53'/(name+'_features.npz'),candidate_template=str(R/'revision_v53'/(name+'_block{block}_cdi_k{k}.npz')),verification=ver))
    for state in states:
        ds=state['dataset'];seed=state['seed'];epoch=state['epoch'];tag=ds.replace('/','_')
        ver=read(Path(state['verification']));assert ver['development_max_error']<1e-5
        with np.load(state['features']) as em:J,I=em['joint'],em['image']
        for blk in range(4):
            sm=read(R/'revision_v53'/f'{tag}_block{blk}_manifest.json')
            left,right=sm['sources'],sm['targets']
            S=.5*(csls3(J,left,right)-.2*csls3(I,left,right))-.2
            for k in [1,4,16,64]:
                with np.load(state['candidate_template'].format(block=blk,k=k)) as z:
                    assert np.array_equal(z['gold'],sm['gold'])
                    run_case(tag,seed,blk,f'CDMEA{epoch}',k,S,z['C'],z['gold'],z['U'],sm['query_keys'],scorer='CDI_CSLS3',checkpoint_sha256=ver['checkpoint_sha256'])
def summarize():
    groups={}
    for p in raw.glob('*_k*.json'):
        v=read(p);groups.setdefault((v['dataset'],v['retriever'],v['k']),[]).append(v)
    rows=[]
    for (tag,ret,k),group in sorted(groups.items()):
        s=sorted({v['seed'] for v in group});blocks=sorted({v['block'] for v in group})
        assert blocks==list(range(4))
        index={(v['seed'],v['block']):v for v in group}
        for name,getter in [('Edge',lambda v:v['plans']['edge_local']['changed_fraction']),('Pool',lambda v:v['plans']['pool_local']['changed_fraction']),('Fixed',lambda v:v['plans']['pool_fixed']['changed_fraction']),('Closure',lambda v:v['graph']['mean_closure_fraction']),('Closure_disagreement',lambda v:v['plans']['edge_closure']['changed_fraction']),('Pool_F1_delta',lambda v:v['plans']['pool_local']['delta_f1'])]:
            a=100*np.array([[getter(index[i,b]) for b in blocks] for i in s])
            rng=np.random.default_rng(0);i=rng.integers(len(s),size=(10000,len(s)));j=rng.integers(4,size=(10000,4))
            lo,hi=np.percentile(a[i[:,:,None],j[:,None,:]].mean((1,2)),[2.5,97.5])
            rows.append(dict(graph=tag,retriever=ret,k=k,metric=name,mean_pct=a.mean(),lo_pct=lo,hi_pct=hi,seeds='/'.join(map(str,s)),blocks=4))
    with (O/('same_source_summary.csv' if args.fr_same else 'summary.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=[r'\begin{tabular}{llrrrr}',r'\hline',r'Graph & Retriever & Edge & Pool & Fixed & Closure context \\',r'\hline']
    for tag,ret,k in sorted(groups):
        if k!=16:continue
        subset={r['metric']:r for r in rows if (r['graph'],r['retriever'],r['k'])==(tag,ret,k)}
        values=[f"{subset[m]['mean_pct']:.1f} [{subset[m]['lo_pct']:.1f}, {subset[m]['hi_pct']:.1f}]" for m in ['Edge','Pool','Fixed','Closure']]
        label={'DBP15K_fr_en':'FR--EN','FBDB15K_norm':'FB--DB','FBYG15K_norm':'FB--YG','DBP15K_zh_en':'ZH--EN'}[tag]
        lines.append(' & '.join([label,ret]+values)+r' \\')
    lines.extend([r'\hline',r'\end{tabular}'])
    (O/('same_source_table.tex' if args.fr_same else 'table.tex')).write_text('\n'.join(lines)+'\n')
start=time.perf_counter()
{'fr_des':fr_des,'fr_cd':fr_cd,'fr_cd_new':fr_cd_new,'same':same,'summarize':summarize}[args.mode]()
print('Completed',args.mode,'in',time.perf_counter()-start,'seconds.',flush=True)


