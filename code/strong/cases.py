"""Resolve frozen scope maps. Roles are never inferred from numeric outputs."""
from experiment_paths import *
import csv
import numpy as np
from scipy.stats import skew

DES='DES128_CSLS10'
CDI='CDMEA200_CDI_DES128'
OWN='CDMEA200_CDI_OWN'
SHORT={'FBDB15K/norm':'FB--DB','FBYG15K/norm':'FB--YG','DBP15K/zh_en':'ZH--EN','DBP15K/fr_en':'FR--EN'}
replay=Path(os.environ.get('CANDIDATE_FIG5_REPLAY',str(OUT.parents[3]/'work/fig5_replay')))
def findscope(ds,setting,s,b,k):
    base=f'{tag(ds)}_seed{s}_block{b}'
    if setting==config(ds):files=[OUT/'raw/scope'/f'{stage(ds,s)}_block{b}_csls10_k{k}.json']
    elif setting==OWN:
        root=R1/('E7_fr_scope/raw/same_source' if ds.endswith('fr_en') else 'E6_cdmea_scope/raw')
        files=[root/f'{base}_CDMEA200_k{k}.json']
    elif ds.endswith('fr_en'):
        ret='csls10' if setting==DES else 'CDMEA200'
        files=[R1/'E7_fr_scope/raw'/f'{base}_{ret}_k{k}.json']
    elif setting==DES:
        name=f'{base}_csls10_k{k}.json'
        files=[R/'revision_v53'/name,R1/'E5_seed_balance/raw/scope/new'/name,replay/SHORT[ds].replace('--','').lower()/name]
    else:
        assert setting==CDI and k==16
        files=[R/'revision_v53'/f'{tag(ds)}_cdmea_seed{s}_epoch200_block{b}_cdi_k{k}.json',
               R1/'E5_seed_balance/raw/scope/new'/f'{base}_CDMEA200_CDI_k{k}.json']
    for p in files:
        if p.is_file() and p.with_suffix('.npz').is_file():return p
    raise FileNotFoundError(files)

def validate(rec,ds,setting,s,b,k):
    assert rec['dataset'].replace('/','_')==tag(ds)
    assert (rec['seed'],rec['block'],rec['k'])==(s,b,k),rec
    if setting==CDI:assert rec['retriever'] in ('CDMEA200','CDMEA200_CDI') and rec['scorer']=='DESAlign_depth2'
    elif setting==OWN:assert rec['retriever']=='CDMEA200' and rec['scorer']=='CDI_CSLS3'
    else:assert rec['retriever']=='csls10' and rec['scorer']==('DESAlign_depth2' if setting==DES else config(ds))
    assert rec['n']==(192 if ds.endswith('fr_en') else 256)

def scopecell(ds,setting,s,b,k):
    p=findscope(ds,setting,s,b,k);rec=read(p);validate(rec,ds,setting,s,b,k)
    row=dict(graph=ds,config=setting,seed=s,block=b,k=k)
    for alias,plan in [('edge','edge_local'),('pool','pool_local'),('fixed','pool_fixed')]:
        x=rec['plans'][plan]
        row['scope_'+alias]=x['changed_fraction']
        row[alias+'_f1_delta']=x['delta_f1']
    row['closure_frac']=rec['graph']['mean_closure_fraction']
    with np.load(p.with_suffix('.npz')) as z:
        C=z['C']; labels=z['labels']
        assert C.shape==(rec['n'],k)
        deg=np.bincount(C.ravel(),minlength=rec['m'])
        row.update(lcc_frac=np.bincount(labels).max()/rec['n'], indeg_skew=float(skew(deg,bias=True)),
                   hub1_share=np.sort(deg)[-int(np.ceil(.01*len(deg))):].sum()/deg.sum())
    row['nonempty']=rec['plans']['edge_local']['nonempty_queries']
    row['json_sha256']=sha(p);row['npz_sha256']=sha(p.with_suffix('.npz'))
    return row

def rowcsv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def boot_array(a,draw=None):
    a=np.asarray(a);n,b=a.shape;rng=np.random.default_rng(0)
    if draw is None:draw=(rng.integers(0,n,(10000,n)),rng.integers(0,b,(10000,b)))
    I,J=draw
    return a[I[:,:,None],J[:,None,:]].mean((1,2))

def quant(draw):
    valid=draw[np.isfinite(draw)]
    return ((float('nan'),float('nan')) if not len(valid) else tuple(np.quantile(valid,[.025,.975]))) + (int(10000-len(valid)),)
