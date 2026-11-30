"""Exact FB-DB closed-gallery control, paired to pre-existing full-gallery cells."""
from __future__ import annotations
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "lib"))
import paths as _project_paths

import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="2"
import sys
sys.dont_write_bytecode=True
import argparse
import gc
import importlib.util
import json
import time
import traceback
from pathlib import Path

from paths import CODE, input_stage, stage

HERE=stage("closed")
HERE.mkdir(parents=True,exist_ok=True)
A_PATH=CODE/"round2/A/run_A.py"
spec=importlib.util.spec_from_file_location("closed_reference_A",A_PATH)
A=importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
np=A.np
GRAPH="FBDB15K/norm"
TAG="FBDB15K_norm"
N=11050
M=11178
CTX={"stage":"initialization"}
require=A.require

def sanitized(x):
    return json.loads(json.dumps(x,default=lambda a:a.tolist() if hasattr(a,"tolist") else str(a)))

def archive_check(path,obj):
    if path.exists():
        old=A.read(path)
        require(old==obj,"resume.receipt",obj,old)
    else:A.put(path,obj)

def preflight(args):
    raw=args.full_reference/"raw"
    full_inputs=raw/(TAG+"_inputs.npz")
    keys_path=raw/(TAG+"_keys.json")
    keys=A.read(keys_path)
    with np.load(full_inputs,allow_pickle=False) as z:
        left,right,gold,U=(z[k] for k in ("left","right","gold","U"))
    require((left.shape,right.shape,gold.shape)==((N,),(M,),(N,)),"cohort.shapes",[(N,),(M,),(N,)],[left.shape,right.shape,gold.shape])
    require(all(np.issubdtype(a.dtype,np.integer) for a in (left,right,gold)),"cohort.ids","integer IDs/indices",[str(a.dtype) for a in (left,right,gold)])
    require(len(np.unique(left))==N and np.all(np.diff(right)>0),"cohort.uniqueness","unique sources and original increasing gallery","duplicates or order error")
    require(np.all((gold>=0)&(gold<M)) and len(np.unique(gold))==N,"gold.bijection",f"{N} unique in [0,{M})","invalid gold indices")
    require(U.dtype==np.bool_ and U.shape==(len(keys["keys"]),N),"predicate.masks","original binary masks and 11050 source columns",[U.shape,str(U.dtype)])
    require(U.sum(axis=1).tolist()==keys["support_full"],"predicate.support",keys["support_full"],U.sum(axis=1).tolist())
    identity_path=args.source/"confirmatory_v27"/(TAG+"_identities.json")
    e14_path=input_stage(args.round2, "scale")/"raw"/(TAG+"_seed0_inputs.json")
    identities=A.read(identity_path);held=np.array(identities["test"],dtype=np.int64);e14=A.read(e14_path)
    require(keys["identity_sha256"]==A.file_hash(identity_path) and keys["e14_reference_sha256"]==A.file_hash(e14_path),
            "provenance.immutable","matching original identity and E14 hashes","mismatch")
    require(np.array_equal(left,held[:,0]) and np.array_equal(right,identities["gallery"]) and np.array_equal(right[gold],held[:,1]),
            "full.source_target_order","exact sealed identities","source, gallery or gold mismatch")
    require(keys["sealed_hash"]==identities["original_sealed_list_sha256"]==e14["sealed_identity_hash"] and
            e14["source_order_sha256"]==A.data_hash(left) and keys["keys"]==e14["keys"],"cohort.seal_keys","same frozen E14 keys/order/seal","mismatch")
    mask=np.zeros(M,dtype=bool);mask[gold]=True
    keep=np.flatnonzero(mask)
    closed_right=right[keep]
    closed_gold=np.searchsorted(keep,gold)
    require(len(keep)==N and np.all(np.diff(keep)>0) and M-len(keep)==128 and np.array_equal(closed_right[closed_gold],right[gold]),
            "closed.filter_order","retain 11050 unique true targets in original gallery order, exclude 128","filter failed")
    require(np.array_equal(np.sort(closed_gold),np.arange(N)),"closed.gold","permutation of [0,11050)","wrong mapping")
    form=dict(graph=GRAPH,source_count=N,full_target_count=M,closed_target_count=N,excluded_distractors=M-N,
              full_density=N/M,closed_density=1.,source_sha256=A.data_hash(left),full_target_sha256=A.data_hash(right),
              closed_target_sha256=A.data_hash(closed_right),closed_gold_sha256=A.data_hash(closed_gold),closed_to_full_sha256=A.data_hash(keep),
              predicate_sha256=A.data_hash(U),frozen_input_file_sha256=A.file_hash(full_inputs),predicate_keys_json_sha256=A.file_hash(keys_path),
              sealed_identity_hash=keys["sealed_hash"],predicate_count=len(U),empty_predicates=int((~U.any(1)).sum()),
              embedding_eligibility="same frozen 128-label initial depth 0/1/2 models as the matched full cells",
              contrast="(Assignment minus Row in closed) minus (Assignment minus Row in full), in percentage points")
    archive_check(HERE/"closed_cohort.json",form)
    bundle=HERE/"raw/closed_inputs.npz"
    arrays=dict(source_id=left,full_gallery_id=right,closed_gallery_id=closed_right,closed_to_full_col=keep,
                excluded_full_col=np.flatnonzero(~mask),gold_full_col=gold,gold_closed_col=closed_gold,U=U)
    if bundle.exists():
        with np.load(bundle,allow_pickle=False) as saved:
            for key,a in arrays.items():
                require(np.array_equal(saved[key],a),"saved_input."+key,A.data_hash(a),A.data_hash(saved[key]))
    else:A.put_npz(bundle,**arrays)
    return left,right,gold,U,keep,closed_right,closed_gold,form

def full_cell(args,seed,cohort,ops):
    left,right,gold,U,*_=cohort
    base=TAG+f"_s{seed}_n{N}"
    raw=args.full_reference/"raw"
    maps=raw/(base+"_maps.npz");metrics=raw/(base+"_metrics.json")
    oldrow,olda,meta=A.prior_maps(maps,N,M)
    require(meta["graph"]==GRAPH and meta["seed"]==seed and meta["n_sources"]==N and meta["n_targets"]==M and
            meta["solver"]=="scipy_exact","full.reference","same exact full cohort/seed",[meta.get(k) for k in ("graph","seed","n_sources","n_targets","solver")])
    r=A.read(metrics)
    require(r["status"]=="passed" and r["solver"]==meta,"full.receipt","passed, matches independently hashed maps",str(metrics))
    verify=A.summarize_cell(ops,GRAPH,seed,N,right,gold,U,oldrow,olda,meta)
    require(verify==r,"full.metric_check","archived per-predicate and macro counts reproduced",str(metrics))
    paths=A.available_embeddings(args,GRAPH,seed)
    emb_receipt=raw/(TAG+f"_s{seed}_embeddings.json")
    expected=A.read(emb_receipt)
    require(len(expected)==len(paths)==3,"embedding.count",3,len(expected))
    for p,info in zip(paths,expected):
        require(p.stat().st_size==info["bytes"] and A.file_hash(p)==info["sha256"],"embedding.digest",info["sha256"],p)
    provenance=dict(full_maps_file_sha256=A.file_hash(maps),full_metrics_file_sha256=A.file_hash(metrics),
                    full_score_sha256=meta["scores_sha256"],full_embedding_hashes=[v["sha256"] for v in expected],
                    full_hungarian_objective=meta["objective"],full_scoring_batch=meta["scoring_batch"],
                    closed_cohort_sha256=A.file_hash(HERE/"closed_cohort.json"),base_program_sha256=A.file_hash(A_PATH),
                    closed_program_sha256=A.file_hash(Path(__file__)))
    return paths,oldrow,olda,meta,r,provenance

def solve_and_save(seed,cohort,paths,oldrow,full_meta,proof,mappath):
    left,right,gold,U,keep,closed_right,closed_gold,_=cohort
    start=A.utc();batch=full_meta["scoring_batch"]
    with A.Memory() as memory:
        tic=time.perf_counter()
        source_scores=A.scores(paths,left,right,batch)
        reconstruct_s=time.perf_counter()-tic
        tic=time.perf_counter()
        fullsha=A.data_hash(source_scores)
        require(fullsha==full_meta["scores_sha256"],"full.score_bytes",full_meta["scores_sha256"],fullsha)
        verify_s=time.perf_counter()-tic
        tic=time.perf_counter()
        S=np.empty((N,N),dtype=np.float32)
        for begin in range(0,N,batch):
            end=min(N,begin+batch)
            S[begin:end]=source_scores[begin:end,keep]
        del source_scores
        restrict_s=time.perf_counter()-tic
        tic=time.perf_counter();closedsha=A.data_hash(S);hash_s=time.perf_counter()-tic
        tic=time.perf_counter();row=S.argmax(1);row_s=time.perf_counter()-tic
        tic=time.perf_counter();assign,solver_s=A.exact(S);solver_wall=time.perf_counter()-tic
        A.checked_map(row,N,N,False);A.checked_map(assign,N,N,True)
        selected=np.zeros(M,bool);selected[keep]=True
        dif=np.flatnonzero(selected[oldrow]&(keep[row]!=oldrow))
        require(not dif.size,"closed.argmax_retains_winner",0,len(dif),
                [dict(source_id=int(left[i]),full_target_id=int(right[oldrow[i]]),closed_target_id=int(closed_right[row[i]])) for i in dif[:20]])
        objective=float(S[np.arange(N),assign].sum(dtype=np.float64))
        require(np.isfinite(objective) and objective<=full_meta["objective"]+1e-7,
                "closed.feasible_full_objective","<= "+str(full_meta["objective"])+" + 1e-7",objective)
        del S
    meta=dict(graph=GRAPH,regime="closed",seed=seed,n_sources=N,n_targets=N,solver="scipy_exact",scoring_batch=batch,
              score_s=reconstruct_s+restrict_s,full_scores_reconstruction_s=reconstruct_s,closed_filter_s=restrict_s,
              full_score_sha_verify_s=verify_s,closed_score_sha_s=hash_s,row_s=row_s,solver_s=solver_s,
              solver_wall_s=solver_wall,elapsed_s=memory.elapsed,peak_rss_bytes=memory.peak,process_lifetime_peak_bytes=memory.lifetime_peak,
              objective=objective,scores_sha256=closedsha,row_sha256=A.data_hash(row),assignment_sha256=A.data_hash(assign),
              start_utc=start,end_utc=A.utc(),input_receipt=proof)
    A.put_npz(mappath,Row=row,Assignment=assign,source_id=left,gold_target_id=closed_right[closed_gold],
              row_target_id=closed_right[row],assignment_target_id=closed_right[assign],meta=np.frombuffer(json.dumps(meta).encode(),dtype=np.uint8))
    return row,assign,meta

def open_closed_maps(path,proof,cohort):
    left,_,_,_,_,right,gold,_=cohort
    row,assign,meta=A.prior_maps(path,N,N)
    require(meta["input_receipt"]==proof and meta["solver"]=="scipy_exact" and meta["regime"]=="closed",
            "resume.inputs","same verified full case, exact solver, code and closed gallery",str(path))
    with np.load(path,allow_pickle=False) as z:
        for key,a in dict(source_id=left,gold_target_id=right[gold],row_target_id=right[row],assignment_target_id=right[assign]).items():
            require(np.array_equal(z[key],a),"resume.map_entity_ids."+key,A.data_hash(a),A.data_hash(z[key]))
    return row,assign,meta

def pair(seed,closed,full):
    crow,cas=closed["metrics"]; frow,fas=full["metrics"]
    row=dict(graph=GRAPH,seed=seed,n_sources=N,full_targets=M,closed_targets=N,full_density=N/M,closed_density=1.)
    for field in ("id_f1","row_f1","link_acc"):
        fg=fas[field]-frow[field];cg=cas[field]-crow[field]
        row["full_gain_"+field]=fg;row["closed_gain_"+field]=cg;row["closed_minus_full_gain_"+field]=cg-fg
    return row

def run(args):
    require(args.full_reference.resolve()!=HERE.resolve(),"full_reference.location","separate read-only full result tree",args.full_reference)
    (HERE/"raw").mkdir(exist_ok=True)
    cohort=preflight(args)
    left,right,fullgold,U,keep,closed_right,closed_gold,manifest=cohort
    ops=A.load_functions(args.source)
    pairs=[];metrics=[];times=[];receipts=[]
    for seed in range(5):
        CTX.update(stage="validate full cohort and model",seed=seed)
        paths,oldr,olda,full_meta,full_result,proof=full_cell(args,seed,cohort,ops)
        base=HERE/"raw"/(TAG+f"_s{seed}_closed")
        maps=Path(str(base)+"_maps.npz");record=Path(str(base)+"_metrics.json")
        require(not record.exists() or maps.exists(),"resume.mapping_for_metrics",str(maps),"missing")
        CTX["stage"]="closed scores and exact assignment"
        if not maps.exists():solve_and_save(seed,cohort,paths,oldr,full_meta,proof,maps)
        row,assign,meta=open_closed_maps(maps,proof,cohort)
        CTX["stage"]="verify closed outcomes"
        d=A.summarize_cell(ops,GRAPH,seed,N,closed_right,closed_gold,U,row,assign,meta)
        require(all(r["ratio"]==1 and r["n_predicates"]==len(U) for r in d["metrics"]),
                "closed.density_and_predicates",[1,len(U)],[[r["ratio"],r["n_predicates"]] for r in d["metrics"]])
        archive_check(record,d)
        seedpair=pair(seed,d,full_result);pairs.append(seedpair)
        metrics.extend(dict(regime="closed",**r) for r in d["metrics"])
        timing={"seed":seed,"n_sources":N,"n_targets":N}
        timing.update({key:meta[key] for key in ("start_utc","end_utc","full_scores_reconstruction_s","full_score_sha_verify_s",
                          "closed_filter_s","closed_score_sha_s","score_s","row_s","solver_s","solver_wall_s","elapsed_s","peak_rss_bytes","process_lifetime_peak_bytes")})
        times.append(timing)
        receipts.append(dict(seed=seed,mapping_file=maps.relative_to(HERE).as_posix(),metrics_file=record.relative_to(HERE).as_posix(),
                             mapping_file_sha256=A.file_hash(maps),metrics_file_sha256=A.file_hash(record)))
        print(f"FB-DB closed seed={seed} exact assignment, metrics and provenance verified",flush=True)
        gc.collect()
    CTX.update(stage="paired inference")
    require([r["seed"] for r in pairs]==list(range(5)),"paired.seeds",list(range(5)),[r["seed"] for r in pairs])
    indices=np.random.default_rng(0).integers(5,size=(10000,5))
    ci=[]
    for field in ("id_f1","row_f1","link_acc"):
        for contrast in ("full_gain","closed_gain","closed_minus_full_gain"):
            v=np.array([r[contrast+"_"+field] for r in pairs])
            require(np.isfinite(v).all(),"paired.finite",True,v.tolist())
            lo,hi=np.quantile(v[indices].mean(1),[.025,.975])
            ci.append(dict(graph=GRAPH,metric=field,contrast=contrast,mean=float(v.mean()),lo=float(lo),hi=float(hi),seed_count=5,replicates=10000,bootstrap_seed=0,unit="percentage points"))
    A.table(HERE/"closed_metrics.csv",metrics);A.table(HERE/"closed_paired.csv",pairs)
    A.table(HERE/"closed_intervals.csv",ci);A.table(HERE/"closed_timing.csv",times)
    names=["closed_metrics.csv","closed_paired.csv","closed_intervals.csv","closed_timing.csv","closed_cohort.json"]
    A.put(HERE/"closed_complete.json",dict(status="passed",completed_utc=A.utc(),source_count=N,full_targets=M,closed_targets=N,
          full_density=N/M,closed_density=1.,seeds=list(range(5)),new_cells=5,solver="scipy exact float64 Hungarian on minus float32 scores",
          direction="observed paired estimates only",paired_gain_contrast="closed minus full",intervals=ci,receipts=receipts,
          score_method="bit-verify reconstructed full-gallery scores, retain true-target columns in prior order; no re-solving the full gallery",
          output_sha256={p:A.file_hash(HERE/p) for p in names}))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full-reference",type=Path,default=stage("A"))
    p.add_argument("--source",type=Path,default=Path(A.DEFAULT_SOURCE))
    p.add_argument("--round2",type=Path,default=Path(A.DEFAULT_R2))
    p.add_argument("--extension",type=Path,default=Path(A.DEFAULT_EXTENSION))
    args=p.parse_args()
    try:
        with A.threadpool_limits(2):run(args)
    except (Exception,KeyboardInterrupt) as exc:
        if isinstance(exc,A.Check):
            err,expected,actual,examples=exc.name,exc.expected,exc.actual,exc.examples[:20]
        else:
            err=type(exc).__name__;expected="successful completion of "+CTX["stage"];actual=str(exc)
            examples=traceback.format_exception(exc)[-20:]
        failure=sanitized(dict(status="blocked",utc=A.utc(),context=CTX,name=err,expected=expected,actual=actual,examples=examples))
        A.put(HERE/"failure.json",failure)
        A.write(HERE/"BLOCKED.md",lambda f:f.write("# Closed control stopped\n\n"+json.dumps(failure,ensure_ascii=False,indent=2)+"\n"))
        print(err,actual,file=sys.stderr)
        sys.exit(1)
