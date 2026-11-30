"""Train original 128-label CDMEA on new seeds. Resume checkpoints include optimizer and RNGs."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))
import paths as _project_paths

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from paths import LIB, SOURCE, stage

R=SOURCE
sys.path.insert(0,str(LIB))
import cdmea_gpu_training as old
import numpy as np
import torch
from main_tables import score_run,write_csv,workload

O=stage('tables')
parser=argparse.ArgumentParser()
parser.add_argument('--scratch',required=True,type=Path)
parser.add_argument('--dataset',choices=['FBYG15K/norm','DBP15K/zh_en','DBP15K/fr_en'])
parser.add_argument('--seed',choices=[1,2],type=int)
args=parser.parse_args()
scratch=args.scratch.resolve()
scratch.mkdir(parents=True,exist_ok=True)
raw=O/'raw/cdmea_training'
raw.mkdir(parents=True,exist_ok=True)
def install_file(temp, target):
    for attempt in range(100):
        try:
            temp.replace(target)
            return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.1)
def write_json(path,obj):
    tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(obj,indent=2));install_file(tmp,path)
def checkpoint(path,record):
    tmp=path.with_suffix('.tmp.pt');torch.save(record,tmp);install_file(tmp,path)
def sha(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save_epoch(ds,tag,seed,epoch,model,dev_left,dev_right,stem):
    model.eval()
    checkpoint_file=scratch/f'{stem}_epoch{epoch}.pt'
    checkpoint(checkpoint_file,{k:v.cpu() for k,v in model.state_dict().items()})
    with torch.no_grad():
        _,img,_,_,joint=model.joint_emb_generate(only_joint=False)
        J=torch.nn.functional.normalize(joint).cpu().numpy()
        I=torch.nn.functional.normalize(img).cpu().numpy()
        def score(left,right):
            return (-(model.compute_csls_dis(joint,left,right)-.2*model.compute_csls_dis(img,left,right))/4).cpu().numpy()
        def cd(E):
            a=E[dev_left]@E[dev_right].T
            return 2*a-np.partition(a,-3,axis=1)[:,-3:].mean(1)[:,None]-np.partition(a,-3,axis=0)[-3:].mean(0)[None,:]
        error=float(np.abs(.5*(cd(J)-.2*cd(I))-.2-score(dev_left,dev_right)).max())
        assert error<1e-5,error
        f=scratch/f'{stem}_epoch{epoch}_features.npz'
        tmp=f.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,joint=J,image=I);install_file(tmp,f)
        rows=[]
        for block in range(4):
            with workload(tag,block,'closed') as w:
                S=score(w['left'],w['right'])
                rows.extend(score_run(tag,seed,block,'closed',f'CDMEA {epoch}',S,w))
    write_json(raw/f'{stem}_epoch{epoch}_export.json',dict(dataset=ds,seed=seed,epoch=epoch,checkpoint_sha256=sha(checkpoint_file),features_sha256=sha(f),development_max_error=error,main=rows))
def train(ds,seed):
    tag=ds.replace('/','_');stem=f'{tag}_block{seed}'
    done=O/'raw/main'/f'new_cdmea_{tag}_{seed}.csv'
    if done.exists():return
    kgs,full,present,dev_left,dev_right,gold,U,G,meta=old.cross.prepare(ds,seed)
    man=json.loads((R/'confirmatory_v27'/f'{tag}_identities.json').read_text())
    assert meta['train_pairs']==man['train']
    assert meta['development_sources']==[p[0] for p in man['dev'][512*seed:512*(seed+1)]]
    assert hashlib.sha256(json.dumps(meta['sealed_pair_hashes']).encode()).hexdigest()==man['original_sealed_list_sha256']
    write_json(raw/(stem+'_manifest.json'),dict(dataset=ds,model_seed=seed,training_rng=meta['seed'],seal=man['original_sealed_list_sha256'],train=meta['train_pairs'],epochs=200,export_epochs=[50,200],tf32=False,source_script_sha256=sha(LIB/'cdmea_gpu_training.py'),feature_seed=meta['seed']))
    a=SimpleNamespace(cuda=True,attr_dim=300,img_dim=300,hidden_units='300,300,300',heads='2,2',tau=.1,dropout=0.,gph_no_proxy=True,fusion_id=10,inner_view_num=4,with_weight=1,use_multi_loss=False,structure_encoder='RRGAT-gphimg',dist=2,csls_k=3)
    if kgs['att_features'].shape[1]<1000:kgs['att_features']=np.pad(kgs['att_features'],((0,0),(0,1000-kgs['att_features'].shape[1])))
    random.seed(meta['seed']);np.random.seed(meta['seed']);torch.manual_seed(meta['seed']);torch.cuda.manual_seed_all(meta['seed'])
    graph=old.graph_arrays(old.data.BASE/ds,kgs['ent_num'])
    graph={k:(v.cuda() if isinstance(v,torch.Tensor) else v) for k,v in graph.items()}
    model=old.models.MultiModalEncoderDualNew(args=a,ent_num=kgs['ent_num'],img_feature_dim=full.shape[1],img_features=torch.nn.functional.normalize(torch.from_numpy(kgs['images_list']).cuda()),rel_features=torch.from_numpy(kgs['rel_features']).float().cuda(),att_features=torch.from_numpy(kgs['att_features']).float().cuda(),**graph).cuda()
    model.e_encoder.__class__=old.ChunkedRRGAT
    model.r_encoder.__class__=old.ChunkedRRGAT
    train_ill=kgs['train_ill'];del full,kgs,graph
    gc.collect()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=0.)
    resume=scratch/(stem+'_resume.pt');history=[]
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        history=saved['history'];random.setstate(saved['random']);np.random.set_state(saved['numpy'])
        torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state_all(saved['gpu_rng']);del saved
    for epoch in range(len(history)+1,201):
        tick=time.perf_counter();model.train();optimizer.zero_grad(set_to_none=True)
        loss,_=model(train_ill)
        assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();torch.cuda.synchronize()
        history.append(dict(epoch=epoch,compute_s=time.perf_counter()-tick,loss=float(loss.detach()),peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        if epoch in [50,200]:
            save_epoch(ds,tag,seed,epoch,model,dev_left,dev_right,stem)
        if epoch%5==0:
            checkpoint(resume,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),history=history,random=random.getstate(),numpy=np.random.get_state(),cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state_all()))
            write_json(raw/(stem+'_training.json'),history)
            print(ds,seed,'epoch',epoch,flush=True)
    result=[]
    for epoch in (50,200):result.extend(json.loads((raw/f'{stem}_epoch{epoch}_export.json').read_text())['main'])
    tmp=done.with_suffix('.tmp');write_csv(tmp,result);install_file(tmp,done)
    resume.unlink(missing_ok=True)
    print('COMPLETE',ds,seed,flush=True)
torch.cuda.set_per_process_memory_fraction(.25)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
start=time.perf_counter()
for ds in ([args.dataset] if args.dataset else ['FBYG15K/norm','DBP15K/zh_en','DBP15K/fr_en']):
    for seed in ([args.seed] if args.seed else [1,2]):
        train(ds,seed);gc.collect();torch.cuda.empty_cache()
print('CDMEA elapsed_s',time.perf_counter()-start)

if args.dataset is None and args.seed is None:
    expected=[O/'raw/main'/f'new_cdmea_{tag}_{s}.csv' for tag in ['FBYG15K_norm','DBP15K_zh_en','DBP15K_fr_en'] for s in [1,2]]
    assert all(p.exists() for p in expected)
    torch.cuda.synchronize()
    write_json(scratch/'mandatory_cdmea_done.json',dict(runs=6,wall_s=time.perf_counter()-start,main_files=[p.name for p in expected]))
