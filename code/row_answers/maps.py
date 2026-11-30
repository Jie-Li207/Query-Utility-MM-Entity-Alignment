"""Collect frozen main-test mappings, constructing missing Table II maps from frozen features."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))
import paths as _project_paths

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="2"
import numpy as np
from scipy.optimize import linear_sum_assignment

from paths import CODE, LIB, SOURCE, WORK, stage

OUT=stage("row_answers")
ORIG=SOURCE
OLD=ORIG/"confirmatory_v27"
E1=stage("label_ladder")
E5=stage("tables")
TAGS={"FBDB15K_norm":3,"FBYG15K_norm":2,"DBP15K_zh_en":3,"DBP15K_fr_en":2}
SCORERS=("Visual cosine","Anchor graph","Equal mixture","DES base","DES depth 2","DES + TFP","CDMEA 50","CDMEA 200")
REGIMES=("closed","expanded")
MAP=OUT/"raw/maps"
def read(p):return json.loads(p.read_text(encoding="utf8"))
def csvrows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(tag,name,seed,budget,actual,entries,source):
    slug=name.replace(" + ","_").replace(" ","_")
    path=MAP/f"{tag}__{slug}__{str(budget).replace('%','pct')}__s{seed}.npz"
    arrays={k:np.asarray(v,np.int32) for k,v in entries.items()}
    assert all(v.shape==(512,) and (v>=0).all() for v in arrays.values()) and len(arrays)==16
    np.savez_compressed(path,**arrays)
    meta=dict(graph=tag,scorer=name,seed=seed,budget=str(budget),actual_labels=actual,
              source=source,map_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf8")
def workload(tag,b,reg):
    return np.load(OLD/f"{tag}_block{b}_{reg}_workload.npz")
def histor(tag,seed,name,b,reg):
    folder="desalign_v21_gpu" if tag.startswith("FBDB") or (seed==1 and tag in ("FBYG15K_norm","DBP15K_fr_en")) else "desalign_v11"
    prefix=f"{folder}__{tag}_block{seed}"
    suffix=f"_initial_test{b}_{reg}"
    if name=="DES + TFP":stem="TFP__"+prefix+suffix
    elif name in ("DES depth 2","DES base"):
        stem=prefix+suffix+("_depth2" if name=="DES depth 2" else "_depth0")
    elif name.startswith("CDMEA"):
        prefix="cdmea_v14__block0" if tag.startswith("FBDB") and seed==0 else f"cdmea_v23_gpu__{tag}_block{seed}"
        stem=prefix+"_epoch"+name.split()[-1]+suffix+"_CDI_CSLS"
    else:stem=("visual_zero_shot","anchor128","visual_anchor_equal")[SCORERS.index(name)]+f"__{tag}_seed{seed}"+suffix
    return OLD/"results"/(stem+".npz")
def frozen():
    for tag,oldcount in TAGS.items():
        for name in SCORERS:
            if name=="DES depth 2":continue
            limit=(3 if tag.startswith("FBDB") else 1) if name.startswith("CDMEA") else oldcount
            for seed in range(limit):
                entries={}; files=[]
                for b in range(4):
                    for reg in REGIMES:
                        p=histor(tag,seed,name,b,reg);files.append(str(p))
                        with np.load(p) as z:
                            for dec in ("row","dense"):entries[f"{reg}_{b}_{dec}"]=z[dec]
                save(tag,name,seed,128,128,entries,files)
    for r in csvrows(E1/"summary.csv"):
        tag=r["graph"].replace("/","_"); s=int(r["seed"]);n=int(r["budget_feasible"])
        src=E1/"raw"/f"{tag}_n{n}_seed{s}_eval.json"; data=read(src)
        entries={}
        for c in data["main"]:
            b,reg,dec=c["block"],c["regime"],c["decoder"]
            if "mapping" in c:p=c["mapping"]
            else:
                with np.load(histor(tag,s,"DES depth 2",b,reg))as z:p=z[dec]
            entries[f"{reg}_{b}_{dec}"]=p
        save(tag,"DES depth 2",s,r["budget"],n,entries,[str(src)])
def record(entries,name,b,reg,scores):
    entries[name][f"{reg}_{b}_row"]=scores.argmax(1)
    entries[name][f"{reg}_{b}_dense"]=linear_sum_assignment(scores,maximize=True)[1]

def new_graph(tag,seed):
    scratch=WORK/"ladder"
    scratch.mkdir(parents=True, exist_ok=True)
    sys.path[:0]=[str(CODE/"label_ladder"),str(LIB)]
    from ladder_train import prepare
    from tfp_numpy import norm,propagate
    from scipy.sparse import csr_matrix
    ds=tag.replace("_","/",1)
    kgs,full,present,*rest=prepare(ds,seed)
    del full,present,rest
    f=norm(kgs["images_list"])
    loc=ORIG/"public_data/desalign/selected/desalign_datasets"/ds
    t=np.concatenate([np.loadtxt(loc/f"triples_{i}",dtype=np.int64) for i in (1,2)])
    edges=np.r_[t[:,[0,2]],t[:,[2,0]]];n=kgs["ent_num"]
    A=csr_matrix((np.ones(len(edges),np.float32),(edges[:,0],edges[:,1])),shape=(n,n))
    A.sum_duplicates();A.data[:]=1
    A=A.multiply(1/np.maximum(np.asarray(A.sum(1)),1)).tocsr()
    z0=np.zeros((n,128),np.float32)
    for j,(a,c) in enumerate(kgs["train_ill"]):z0[a,j]=z0[c,j]=1
    del kgs
    z=z0.copy()
    for _ in range(8):z=.15*z0+.85*(A@z)
    z=norm(z)
    path=WORK/"ladder/emb"/f"{tag}_n128_seed{seed}_d0.npy"
    feat=np.load(path,mmap_mode="r")
    man=read(OLD/f"{tag}_identities.json")
    selected=np.unique(np.r_[np.asarray(man["test"][:2048]).ravel(),np.asarray(man["gallery"])])
    tfp=norm(propagate(feat,np.asarray(man["train"]),t,selected,rel_dim=512,mini_dim=16,seed=24001+seed,project_first=True))
    names=[*SCORERS[:4], "DES + TFP"]
    entries={name:{} for name in names}
    for reg in REGIMES:
        for b in range(4):
            with workload(tag,b,reg) as w:
                l,r=w["left"],w["right"]
                visual=f[l]@f[r].T;anchor=z[l]@z[r].T
                record(entries,names[0],b,reg,visual)
                record(entries,names[1],b,reg,anchor)
                record(entries,names[2],b,reg,.5*(visual+anchor))
                record(entries,names[3],b,reg,feat[l]@feat[r].T)
                record(entries,names[4],b,reg,tfp[np.searchsorted(selected,l)]@tfp[np.searchsorted(selected,r)].T)
    for name in names:save(tag,name,seed,128,128,entries[name],[str(path),str(CODE/"tables/new_desalign.py"),str(loc)])
def new_cd(tag,seed):
    # Replay the released scorer from its exported, already normalized image/joint state.
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    from cdmea_cpu.utils import pairwise_distances,csls_sim
    def distance(E,l,r):return 1-csls_sim(1-pairwise_distances(E[l],E[r]),3)
    for epoch in (50,200):
        stem=f"{tag}_block{seed}_epoch{epoch}"
        p=WORK/"seed_balance/cdmea"/(stem+"_features.npz")
        audit=read(E5/"raw/cdmea_training"/(stem+"_export.json"))
        assert hashlib.file_digest(p.open("rb"),"sha256").hexdigest()==audit["features_sha256"]
        with np.load(p) as z:
            J=torch.as_tensor(z["joint"],device="cuda");I=torch.as_tensor(z["image"],device="cuda")
        entries={f"CDMEA {epoch}":{}}
        for reg in REGIMES:
            for b in range(4):
                with workload(tag,b,reg) as w:
                    l,r=w["left"],w["right"]
                    S=(-(distance(J,l,r)-.2*distance(I,l,r))/4).cpu().numpy()
                    record(entries,f"CDMEA {epoch}",b,reg,S)
                    if reg=="closed":
                        reference=next(x for x in audit["main"] if x["block"]==b)
                        assert hashlib.sha256(S.tobytes()).hexdigest()==reference["score_sha256"],(tag,seed,b,epoch)
        save(tag,f"CDMEA {epoch}",seed,128,128,entries[f"CDMEA {epoch}"],[str(p),str(CODE/"tables/train_cdmea.py")])
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("mode",choices=("frozen","controls","cdmea"));parser.add_argument("--graph",choices=TAGS);args=parser.parse_args()
    MAP.mkdir(parents=True,exist_ok=True)
    if args.mode=="frozen":frozen()
    else:
        for tag in [args.graph] if args.graph else TAGS:
            start=TAGS[tag] if args.mode=="controls" else (3 if tag.startswith("FBDB") else 1)
            for seed in range(start,5 if args.mode=="controls" else 3):
                tick=time.perf_counter()
                (new_graph if args.mode=="controls" else new_cd)(tag,seed)
                print("complete",args.mode,tag,seed,round(time.perf_counter()-tick,2),flush=True)
