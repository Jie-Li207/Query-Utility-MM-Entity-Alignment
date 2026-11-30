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
import subprocess
import sys

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="2"
import numpy as np

from paths import CODE, LIB, SOURCE, WORK, stage

HERE=stage("tables")
ROOT=SOURCE
sys.path.insert(0,str(LIB))
import query_scope as scope
import faiss
from cdmea_retrieval import density3
from threadpoolctl import threadpool_limits

ORIG=ROOT/"revision_v53"
RAW=HERE/"raw"/"scope"
NEW=RAW/"new"
CACHE=WORK/"e5_scope"
RAW.mkdir(parents=True,exist_ok=True)
CACHE.parent.mkdir(parents=True,exist_ok=True)
TAGS={"FBDB15K_norm":"FBDB15K/norm","FBYG15K_norm":"FBYG15K/norm","DBP15K_zh_en":"DBP15K/zh_en"}
METRICS=("Edge","Pool","Fixed","Closure")


def compact(src, label):
    data=json.loads(src.read_text())
    tag=data["dataset"].replace("/","_")
    if tag not in TAGS:
        return
    dest=RAW/(label+"__"+src.name)
    if dest.exists():
        return
    with np.load(src.with_suffix(".npz")) as z:
        U=z["U"]
        nonempty=U.any(1)
        changed={}
        for name,local,full in (("Edge","edge_local_pred","edge"),("Pool","pool_local_pred","pool"),("Fixed","pool_fixed_pred","pool")):
            pred,p=z[local],z[full]
            flips=[int(scope.answer(q[u])!=scope.answer(p[u])) for u,q in zip(U,pred)]
            assert sum(flips)==data["plans"][local[:-5]]["changed_queries"]
            changed[name]=flips
        labels=z["labels"]
        closure=[int(np.isin(labels,labels[u]).sum()) for u in U]
        assert closure==data["graph"]["closure_sizes"]
        metric={name:100*sum(vals)/nonempty.sum() for name,vals in changed.items()}
        metric["Closure"]=float(np.mean(np.array(closure)[nonempty])/len(labels)*100)
    rec=dict(graph=tag,seed=data["seed"],block=data["block"],generator=data["retriever"],
             phase=label,metrics=metric,changed=changed,closure_sizes=closure,n=len(labels),
             nonempty=nonempty.tolist(),input_npz_sha256=hashlib.sha256(src.with_suffix(".npz").read_bytes()).hexdigest(),
             protocol_sha256=data["protocol_sha256"],score_sha256=data["score_sha256"])
    dest.write_text(json.dumps(rec))


def make_new_states():
    NEW.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    scope.O=NEW
    for tag,ds in TAGS.items():
        fullleft=np.loadtxt(ROOT/"public_data"/"desalign"/"selected"/"desalign_datasets"/ds/"ent_ids_1",
                            usecols=(0,),dtype=np.int64,encoding="utf8")
        blocks=[json.loads((ORIG/f"{tag}_block{block}_manifest.json").read_text()) for block in range(4)]
        right=np.array(blocks[0]["targets"])
        for s in range(5):
            old=list((ROOT/"frozen_v27").glob(f"*__{tag}_block{s}_initial_node_embeddings.npy"))
            if old:
                base=str(old[0]).removesuffix("_node_embeddings.npy")
                files=[Path(base+d+"_node_embeddings.npy") for d in ("","_depth1","_depth2")]
            else:
                files=[WORK/"ladder"/"emb"/f"{tag}_n128_seed{s}_d{d}.npy" for d in range(3)]
            if not all(f.exists() for f in files):
                continue
            emb=[np.load(f,mmap_mode="r") for f in files]
            pending=[]
            for g in ("cosine","csls10","hnsw","CDMEA50_CDI","CDMEA200_CDI"):
                if g.startswith("CDMEA") and s>=3:
                    continue
                if any(json.loads(p.read_text())["retriever"]==g for p in ORIG.glob(f"{tag}*seed{s}*block0*_k16.json")):
                    continue
                if not all((NEW/f"{tag}_seed{s}_block{b}_{g}_k16.json").exists() for b in range(4)):
                    pending.append(g)
            if not pending:
                continue
            den=scope.density(emb[0],fullleft,right,CACHE/f"{tag}_seed{s}_density.npy") if "csls10" in pending else None
            if "hnsw" in pending:
                index=faiss.IndexHNSWFlat(emb[0].shape[1],16,faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction=100
                index.hnsw.efSearch=64
                index.add(np.ascontiguousarray(emb[0][right]))
            for gen in pending:
                if gen.startswith("CDMEA"):
                    epoch=int(gen.split("_")[0][5:])
                    stem=f"{tag}_block{s}_epoch{epoch}"
                    feature=WORK/"seed_balance"/"cdmea"/(stem+"_features.npz")
                    audit=HERE/"raw"/"cdmea_training"/(stem+"_export.json")
                    if not feature.exists() or not audit.exists():
                        continue
                    ver=json.loads(audit.read_text())
                    with feature.open("rb") as f:
                        assert hashlib.file_digest(f,"sha256").hexdigest()==ver["features_sha256"]
                    assert ver["development_max_error"]<1e-5
                    with np.load(feature) as z:
                        j,im=z["joint"],z["image"]
                    jd=density3(j,fullleft,right,CACHE/(stem+"_joint_density.npy"))
                    iden=density3(im,fullleft,right,CACHE/(stem+"_image_density.npy"))
                for b,m in enumerate(blocks):
                    stem=f"{tag}_seed{s}_block{b}_{gen}_k16"
                    if (NEW/(stem+".json")).exists():
                        continue
                    left=np.array(m["sources"])
                    with np.load(ORIG/f"{tag}_seed0_block{b}_csls10_k16.npz") as z:
                        U,gold=z["U"],z["gold"]
                    assert np.array_equal(gold,m["gold"])
                    base=emb[0][left]@emb[0][right].T
                    S=(base+emb[1][left]@emb[1][right].T+emb[2][left]@emb[2][right].T)/3
                    if gen=="cosine":
                        C=scope.top(base,64)
                    elif gen=="csls10":
                        C=scope.top(2*base-den,64)
                    elif gen=="hnsw":
                        C=index.search(np.ascontiguousarray(emb[0][left]),64)[1]
                    else:
                        C=scope.top(2*(j[left]@j[right].T)-jd-.2*(2*(im[left]@im[right].T)-iden),64)
                        prefix=f"{tag}_block{s}_epoch{epoch}"
                        for k in (1,4,16,64):
                            f=CACHE/f"{prefix}_block{b}_k{k}.npz"
                            np.savez_compressed(f,C=C[:,:k],U=U,gold=gold)
                    scope.evaluate_case(stem,S,C[:,:16],gold,U,m["query_keys"],
                                        dict(dataset=ds,seed=s,block=b,retriever=gen,k=16,scorer="DESAlign_depth2"))


def aggregate():
    for src in ORIG.glob("*_k16.json"):
        compact(src,"old")
    for src in NEW.glob("*_k16.json"):
        compact(src,"new")
    cases=[json.loads(p.read_text()) for p in RAW.glob("*__*.json")]
    summaries=[]
    for tag,gen in sorted({(r["graph"],r["generator"]) for r in cases}):
        rows=[r for r in cases if r["graph"]==tag and r["generator"]==gen]
        for cell in METRICS:
            line=dict(table=4,graph=tag,regime="scope",learner=gen,decoder=cell,
                      metric="context" if cell=="Closure" else "answer_disagreement",unit="percent")
            target=3 if gen.startswith("CDMEA") else 5
            for name,eligible in [("old",[r for r in rows if r["phase"]=="old"]),("available",rows)]:
                seeds=sorted({r["seed"] for r in eligible if {q["block"] for q in eligible if q["seed"]==r["seed"]}==set(range(4))})
                groups={(r["seed"],r["block"]):r for r in eligible}
                arr=np.array([[groups[s,b]["metrics"][cell] for b in range(4)] for s in seeds])
                rng=np.random.default_rng(0)
                s=rng.integers(len(seeds),size=(10000,len(seeds)))
                b=rng.integers(4,size=(10000,4))
                lo,hi=np.percentile(arr[s[:,:,None],b[:,None,:]].mean((1,2)),[2.5,97.5])
                if name=="old":
                    line["original_seeds"]=len(seeds)
                else:
                    line.update(available_seeds=",".join(map(str,seeds)),target_seeds=target,balanced_complete=len(seeds)==target)
                line.update({name+"_mean":arr.mean(), name+"_lo":lo,name+"_hi":hi})
            summaries.append(line)
    with (HERE/"scope_summary.csv").open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=summaries[0])
        w.writeheader()
        w.writerows(summaries)
    bs=chr(92)
    text=[bs+"begin{tabular}{lllrrrr}",bs+"hline","Graph & Generator & Seeds & Edge & Pool & Fixed & Closure "+bs*2]
    for (tag,g) in sorted({(r["graph"],r["learner"]) for r in summaries}):
        rows={r["decoder"]:r for r in summaries if r["graph"]==tag and r["learner"]==g}
        for phase in ("old","available"):
            count=rows["Edge"]["original_seeds"] if phase=="old" else len(rows["Edge"]["available_seeds"].split(","))
            values=[f"{rows[m][phase+'_mean']:.1f} [{rows[m][phase+'_lo']:.1f}, {rows[m][phase+'_hi']:.1f}]" for m in METRICS]
            text.append(" & ".join([{"FBDB15K_norm":"FB--DB","FBYG15K_norm":"FB--YG","DBP15K_zh_en":"ZH--EN"}[tag],g.replace("_"," "),f"{phase} ({count})"]+values)+" "+bs*2)
    (HERE/"scope_table.tex").write_text("\n".join(text+[bs+"hline",bs+"end{tabular}"])+"\n")


def downstream_cdmea():
    """Pass newly checked candidate lists to the independent same-source E6 scorer."""
    e6=stage("scope_cdmea")
    runner=CODE/"scope_cdmea/scope.py"
    new=False
    for tag,ds in TAGS.items():
        for s in (1,2):
            for epoch in (50,200):
                stem=f"{tag}_block{s}_epoch{epoch}"
                ver=HERE/"raw"/"cdmea_training"/(stem+"_export.json")
                if not ver.exists() or not (CACHE/f"{stem}_block3_k64.npz").exists():
                    continue
                if (e6/"raw"/f"{tag}_seed{s}_block3_CDMEA{epoch}_k64.json").exists():
                    continue
                feature=WORK/"seed_balance"/"cdmea"/(stem+"_features.npz")
                state=CACHE/(stem+"_E6.json")
                state.write_text(json.dumps(dict(dataset=ds,seed=s,epoch=epoch,features=str(feature),
                    verification=str(ver),candidate_template=str(CACHE/(stem+"_block{block}_k{k}.npz")))))
                subprocess.run([sys.executable,"-B","-u",str(runner),"same","--extra-state",str(state),
                                "--cache",str(WORK/"graph"/"cache")],check=True)
                new=True
    if new:
        subprocess.run([sys.executable,"-B",str(runner),"summarize","--cache",str(WORK/"graph"/"cache")],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--new",action="store_true")
    args=p.parse_args()
    with threadpool_limits(2):
        if args.new:
            make_new_states()
        aggregate()
        if args.new:
            downstream_cdmea()
