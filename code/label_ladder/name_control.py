"""Separate optional DBP15K-only 128-label name control. Invoke only after E9 timings."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))

import argparse,sys,pickle,gc,csv,json,hashlib,os,time
from pathlib import Path
from paths import WORK as SHARED_WORK
import numpy as np
import torch
import ladder_train as train
import ladder_eval as evaluate
from threadpoolctl import threadpool_limits

BASE_OUT=train.OUT
BASE_WORK=train.W
OPT=BASE_OUT/'optional_names'
WORK=BASE_WORK/'name_runs'

def run(ds,seed):
    name=ds.split('/')[1]
    (OPT/'raw').mkdir(exist_ok=True,parents=True)
    for d in ('models','prepare','emb'):(WORK/d).mkdir(exist_ok=True,parents=True)
    baseline=train.read(BASE_OUT/'raw'/(train.tag(ds)+'_budget_plan.json'))
    salt=train.read(OPT/'raw'/f'{name}_features.json')
    original_prepare=train.prepare
    def with_names(graph,index):
        res=original_prepare(graph,index);kgs=res[0]
        for k in ('name','char'):
            with (SHARED_WORK/'name_inputs'/'embedding'/f'dbp_{name}_{k}.pkl').open('rb') as f:
                value=pickle.load(f)
            assert hashlib.sha256(value.tobytes()).hexdigest()==salt[k+'_sha256']
            kgs[k+'_features']=torch.nn.functional.normalize(torch.Tensor(value))
            del value
        return res
    train.prepare=with_names;train.plan=lambda d:baseline
    train.OUT=OPT;train.W=WORK;evaluate.OUT=OPT;evaluate.W=WORK
    stem=train.prefix(ds,128,seed)
    dest=OPT/'raw'/(stem+'_eval.json')
    if dest.exists():return
    with threadpool_limits(2):
        train.train(ds,seed,128,name_control=True)
        # Evaluate the new state; the four-modality historical 128-label model is only
        # its paired control and cannot supply this run's outcomes.
        result=evaluate.new(ds,seed,128);result.update(name_control=True,character_features_used=False)
        assert len(result['main'])==16 and len(result['continuation'])==4
        train.put(dest,result)
    for i in range(3):
        path=(WORK/'emb'/f'{stem}_d{i}.npy').resolve()
        assert path.parent==(WORK/'emb').resolve();path.unlink(missing_ok=True)

def report():
    from ladder_report import raw_arrays,save_csv
    rows=[];summ=[];lines=[r'\begingroup\footnotesize\setlength{\tabcolsep}{3pt}\begin{tabular}{llrrr}',
                              r'Graph & Control & Expanded accuracy & Advantage reduction & Pool disagreement \\']
    for ds in ('DBP15K/zh_en','DBP15K/fr_en'):
        for label,root in [('Four modalities',BASE_OUT),('With names',OPT)]:
            records=[raw_arrays(train.read(root/'raw'/(train.prefix(ds,128,s)+'_eval.json'))) for s in range(3)]
            rng=np.random.default_rng(0);I=rng.integers(3,size=(10000,3));J=rng.integers(4,size=(10000,4))
            boot={};point={}
            for s,record in enumerate(records):
                item={k:float(v.mean()) for k,v in record.items()}
                item['rel_reduction']=1-item['cont_adv_1024']/item['cont_adv_256'] if item['cont_adv_256'] else None
                rows.append(dict(graph=ds,method=label,seed=s,**item))
            for key in records[0]:
                x=np.asarray([r[key] for r in records]);point[key]=x.mean()
                boot[key]=x[I[:,:,None],J[:,None,:]].mean((1,2)) if x.shape[1]==4 else x[:,0][I].mean(1)
            with np.errstate(divide='ignore',invalid='ignore'):
                point['rel_reduction']=1-point['cont_adv_1024']/point['cont_adv_256'];boot['rel_reduction']=1-boot['cont_adv_1024']/boot['cont_adv_256']
            fmt={}
            for k in point:
                v=boot[k][np.isfinite(boot[k])];lo,hi=np.quantile(v,[.025,.975])
                summ.append(dict(graph=ds,method=label,metric=k,mean=point[k],lo95=lo,hi95=hi,n_seed=3,n_undefined=10000-len(v)))
                fmt[k]=f"{100*point[k]:.2f} [{100*lo:.2f}, {100*hi:.2f}]"
            lines.append(' & '.join(['ZH--EN' if ds.endswith('zh_en') else 'FR--EN',label,fmt['expanded_acc'],fmt['rel_reduction'],fmt.get('scope_pool','--')])+r' \\')
    keys=list(dict.fromkeys(k for r in rows for k in r))
    save_csv(OPT/'summary.csv',[{k:r.get(k) for k in keys} for r in rows])
    save_csv(OPT/'intervals.csv',summ)
    lines.append(r'\end{tabular}\endgroup');(OPT/'table.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',action='store_true');p.add_argument('dataset',nargs='?');p.add_argument('seed',nargs='?',type=int);args=p.parse_args()
    if args.report:report()
    else:run(args.dataset,args.seed)
