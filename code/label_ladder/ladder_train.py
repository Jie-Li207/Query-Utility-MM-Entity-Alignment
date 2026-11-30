"""Fixed label ladder. Uses the original prepared graphs, image masks, training and CPU export."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))
import paths as _project_paths

import sys
from pathlib import Path
import argparse, json, hashlib, inspect, random, time, gc, os, platform
from datetime import datetime,timezone

from paths import SOURCE as R, WORK, stage
import desalign_gpu_training as orig
import export_frozen as export
import confirmatory_data as data
import numpy as np
import torch
from transformers import get_cosine_schedule_with_warmup
from threadpoolctl import threadpool_limits
OUT=stage('label_ladder')
W=WORK/'ladder'
(OUT/'raw').mkdir(parents=True,exist_ok=True)
for sub in ('models','emb','prepare'):
    (W/sub).mkdir(parents=True, exist_ok=True)

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def put(path,value):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2),encoding='utf8')
    for attempt in range(12):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt==11:raise
            time.sleep(min(.025*2**attempt,1))

def tag(ds):
    return ds.replace('/','_')

def prefix(ds,n,seed):
    return f'{tag(ds)}_n{n}_seed{seed}'

def plan(ds):
    manfile=R/'confirmatory_v27'/(tag(ds)+'_identities.json')
    m=read(manfile)
    seal=next(r for r in read(stage('reproduction')/'raw/seals.json') if r['dataset']==ds)
    assert m['original_sealed_list_sha256']==seal['seal']
    test=m['test']
    excluded=set(range(2368))
    offset={'FBDB15K/norm':8192,'FBYG15K/norm':8192,'DBP15K/zh_en':4096}.get(ds)
    if offset:
        excluded.update(range(offset,offset+1024))
    eligible=m['train']+m['dev']+[p for i,p in enumerate(test) if i not in excluded]
    protected={v for i in excluded for v in test[i]}
    assert all(not (protected & set(p)) for p in eligible)
    nraw=len(np.loadtxt(orig.b.BASE/ds/'ill_ent_ids',dtype=np.int64))
    requests=[128,512,2048,round(.30*nraw)]
    info=dict(dataset=ds,original_pairs=nraw,requested=requests,available=len(eligible),
              actual=[min(n,len(eligible)) for n in requests],excluded_sealed_indices=sorted(excluded),
              parent_seal=seal['seal'],manifest_sha256=hashlib.sha256(manfile.read_bytes()).hexdigest(),
              ordered_eligible_pairs=eligible)
    put(OUT/'raw'/(tag(ds)+'_budget_plan.json'),info)
    return info

def prepare(ds,seed):
    # The historical seed ID also indexed its development block. New seed masks use
    # the same RNG and source ordering. Anchor development diagnostics to block 0
    # for indices 3/4; these diagnostics are never trained on or used to select.
    orig.b.OUT=W/'prepare'
    fb=ds=='FBDB15K/norm'
    f=orig.b.prepare if fb else orig.cross.prepare
    if seed>=3:
        source=inspect.getsource(f)
        if fb:
            before="m=manifests['blocks'][block]"
            assert before in source
            source=source.replace(before,"m=manifests['blocks'][0]")
            before=";assert np.array_equal(np.flatnonzero(~observed[left]),m['hidden'])"
            assert before in source
            source=source.replace(before,"")
        else:
            before="pairs[128+512*block:128+512*(block+1)]"
            assert before in source
            source=source.replace(before,"pairs[128:640]")
        ns=f.__globals__.copy()
        exec(compile(source,inspect.getfile(f),'exec'),ns)
        f=ns['prepare']
    return f(seed) if fb else f(ds,seed)

def cache_loss_constants(model):
    """Memoize exactly the original immutable one-hot grids shared by all losses."""
    import functools, textwrap, types
    F=torch.nn.functional
    @functools.lru_cache(maxsize=3)
    def labels(rows,cols):
        return F.one_hot(torch.arange(start=0,end=rows,dtype=torch.int64),num_classes=cols).float().cuda()
    for criterion in (model.criterion_cl,model.criterion_cl_joint):
        orig_forward=type(criterion).forward
        body=textwrap.dedent(inspect.getsource(orig_forward))
        for var,classes in (('labels','num_classes'),('masks','batch_size')):
            start=body.index(f"    {var} = F.one_hot(")
            end=body.index("\n",body.index(f"    {var} = {var}.",start))
            body=body[:start]+f"    {var} = cached_labels(batch_size, {classes})"+body[end:]
        ns={**orig_forward.__globals__,'cached_labels':labels}
        exec(compile(body,inspect.getfile(orig_forward),'exec'),ns)
        criterion.forward=types.MethodType(ns['forward'],criterion)

def train(ds,seed,actual,name_control=False):
    stem=prefix(ds,actual,seed); ck=W/'models'/(stem+'.pt')
    audit=OUT/'raw'/(stem+'_train.json')
    if audit.exists() and ck.is_file():
        info=read(audit)
        if info.get('complete'):
            assert hashlib.sha256(ck.read_bytes()).hexdigest()==info['checkpoint_sha256']
            return
    planinfo=plan(ds)
    tick=time.perf_counter()
    kgs,full,present,*_,meta=prepare(ds,seed)
    pairs=np.asarray(planinfo['ordered_eligible_pairs'][:actual],np.int64)
    assert np.array_equal(kgs['train_ill'],pairs[:128])
    kgs['train_ill']=pairs
    a=orig.b.configs();a.data_choice,a.data_split=ds.split('/');a.use_intermediate=int(a.data_choice=='DBP15K')
    a.w_img=True;a.inner_view_num=4;a.device='cuda'
    if name_control:
        assert ds.startswith('DBP15K/') and actual==128
        a.w_name=True;a.w_char=False;a.inner_view_num=5
    random.seed(meta['seed']);np.random.seed(meta['seed']);torch.manual_seed(meta['seed']);torch.cuda.manual_seed_all(meta['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=orig.DESAlign(kgs,a).cuda()
    memoize = actual>=1024 and os.environ.get('CANDIDATE_ORIGINAL_LOSS_GRIDS')!='1'
    if memoize:cache_loss_constants(model)
    info=dict(dataset=ds,seed_index=seed,rng_seed=meta['seed'],labels=actual,train_pair_sha256=hashlib.sha256(pairs.astype('<i8').tobytes()).hexdigest(),
              observed_ids_sha256=hashlib.sha256(kgs['ent_w_img'].astype('<i8').tobytes()).hexdigest(),config=vars(a),training_device='cuda',frozen_export_device='cpu',
              loss_grid_cache=memoize,epochs=[],complete=False,start_utc=datetime.now(timezone.utc).isoformat())
    groups=[{'params':[p for n,p in model.named_parameters() if not any(s in n for s in ['weight_raw','bias','multi_loss_layer'])],'lr':a.lr,'weight_decay':a.weight_decay},
            {'params':[p for n,p in model.named_parameters() if any(s in n for s in ['weight_raw','bias']) and 'multi_loss_layer' not in n],'lr':a.lr,'weight_decay':0.},
            {'params':[p for n,p in model.named_parameters() if 'multi_loss_layer' in n],'lr':5*a.lr,'weight_decay':0.}]
    optimizer=torch.optim.AdamW(groups,eps=a.adam_epsilon)
    schedule=get_cosine_schedule_with_warmup(optimizer,num_warmup_steps=7,num_training_steps=50)
    del full,present
    for epoch in range(1,51):
        start=time.perf_counter(); model.train();optimizer.zero_grad(set_to_none=True)
        loss,detail=model(pairs);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),a.clip);optimizer.step();schedule.step()
        torch.cuda.synchronize()
        info['epochs'].append(dict(epoch=epoch,loss=float(loss.detach()),time_s=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated()))
        del loss,detail
        if epoch%5==0:
            put(audit,info); print(stem,epoch,info['epochs'][-1],flush=True)
    tmp=ck.with_suffix('.tmp');torch.save({k:v.cpu() for k,v in model.state_dict().items()},tmp);tmp.replace(ck)
    del model,optimizer,groups,schedule;gc.collect();torch.cuda.empty_cache()
    # Official experiment used a CPU export for the adjudicated confirmatory scores.
    a.device='cpu'
    model=orig.b.DESAlign(kgs,a)
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));model.eval()
    with torch.no_grad():
        emb,_=model.joint_emb_generat();emb=torch.nn.functional.normalize(emb)
        for depth in range(3):
            if depth: emb=torch.nn.functional.normalize(torch.sparse.mm(model.adj,emb))
            file=W/'emb'/f'{stem}_d{depth}.npy'
            with file.with_suffix('.tmp').open('wb') as f:np.save(f,emb.numpy())
            file.with_suffix('.tmp').replace(file)
    info.update(checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),wall_s=time.perf_counter()-tick,complete=True)
    put(audit,info)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('seed',type=int);p.add_argument('budget',type=int);args=p.parse_args()
    with threadpool_limits(2):
        train(args.dataset,args.seed,args.budget)







