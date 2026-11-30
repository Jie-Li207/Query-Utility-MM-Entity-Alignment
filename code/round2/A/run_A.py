"""Experiment A. Write cell records and summaries in the configured A stage."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "lib"))
import paths as _project_paths

import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "2"
import sys
sys.dont_write_bytecode = True
import argparse
import ast
import collections
import csv
import gc
import hashlib
import inspect
import itertools
import json
import platform
import shutil
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import psutil
import scipy
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from paths import ARTIFACTS, LIB, SOURCE, WORK, input_stage, stage

OUT = stage("A")
OUT.mkdir(parents=True,exist_ok=True)
RAW = OUT / "raw"
GRAPHS = {"FBDB15K/norm":(11050,11178,5), "FBYG15K/norm":(9236,13740,5),
          "DBP15K/zh_en":(6973,17908,5), "DBP15K/fr_en":(2392,18329,3)}
DEFAULT_SOURCE = str(SOURCE)
DEFAULT_EXTENSION = str(WORK/'ladder'/'emb')
DEFAULT_R2 = str(ARTIFACTS)
EPSILON = 1e-9
TIME_BUDGET = 90 * 60
PROCESS = psutil.Process()
CTX = {"stage":"initialization"}


def utc():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def data_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, action, binary=False):
    tmp = path.with_name(path.name+".tmp")
    kwargs = {} if binary else {"encoding":"utf8","newline":""}
    with tmp.open("wb" if binary else "w",**kwargs) as f:
        action(f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def put(path, obj):
    write(path, lambda stream:json.dump(obj,stream,indent=2,allow_nan=False))


def put_npz(path, **arrays):
    write(path, lambda stream:np.savez_compressed(stream,**arrays),binary=True)


def table(path, rows):
    if rows:
        def save(stream):
            wr=csv.DictWriter(stream,list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        write(path, save)


class Check(Exception):
    def __init__(self,name,expected,actual,examples=()):
        super().__init__(name)
        self.name=name;self.expected=expected;self.actual=actual;self.examples=list(examples)[:20]


def require(ok, name, expected, actual, examples=()):
    if not ok:
        raise Check(name,expected,actual,examples)


def original(path, names, dependencies):
    # Reuse the source functions verbatim. Avoid original modules' top-level mkdir and GPU imports.
    tree=ast.parse(path.read_bytes(),filename=str(path))
    tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    require({n.name for n in tree.body}==set(names),"original.functions",names,[n.name for n in tree.body])
    scope=dict(globals(),**dependencies)
    exec(compile(tree,str(path),"exec"),scope)
    return SimpleNamespace(**{k:scope[k] for k in names})


def load_functions(root):
    project=SimpleNamespace(BASE=root/"public_data/desalign/selected/desalign_datasets")
    facts=original(LIB/"confirmatory_data.py",["facts"],dict(b=project)).facts
    shim=ModuleType("confirmatory_data")
    shim.facts=facts;shim.b=project
    sys.modules["confirmatory_data"]=shim
    return original(LIB/"query_scope.py",["sha","graph_queries","counts","answer","f1"],{})


class Memory:
    """Sample this process's resident working set; OS peak is separately identified."""
    def __enter__(self):
        self.start=time.perf_counter()
        self.peak=PROCESS.memory_info().rss
        self.stop=threading.Event()
        def poll():
            while not self.stop.wait(.02):
                self.peak=max(self.peak,PROCESS.memory_info().rss)
        self.thread=threading.Thread(target=poll,daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.stop.set();self.thread.join()
        info=PROCESS.memory_info()
        self.peak=max(self.peak,info.rss)
        self.lifetime_peak=getattr(info,"peak_wset",None)
        self.elapsed=time.perf_counter()-self.start


def available_embeddings(args,graph,seed):
    tag=graph.replace("/","_")
    matches=list((args.source/"frozen_v27").glob(f"*__{tag}_block{seed}_initial_node_embeddings.npy"))
    require(len(matches)<=1,"embedding.unique", "at most one original initial record",list(map(str,matches)))
    if matches:
        stem=str(matches[0]).removesuffix("_node_embeddings.npy")
        paths=[Path(stem+p+"_node_embeddings.npy") for p in ("","_depth1","_depth2")]
    else:
        paths=[args.extension/f"{tag}_n128_seed{seed}_d{d}.npy" for d in range(3)]
    for p in paths:
        require(p.is_file(),"embedding.available",str(p),"missing")
    return paths


def inputs(args,ops,graph):
    n,m,seeds=GRAPHS[graph];tag=graph.replace("/","_")
    identity=args.source/"confirmatory_v27"/f"{tag}_identities.json"
    sealed=read(identity)
    e14=input_stage(args.round2, "scale")/"raw"/f"{tag}_seed0_inputs.json"
    reference=read(e14)
    gate=next(z for z in read(input_stage(args.round2, "preflight")/"raw/seals.json") if z["graph"]==graph)
    pairs=np.asarray(sealed["test"],dtype=np.int64)
    left=pairs[:,0];right=np.asarray(sealed["gallery"],dtype=np.int64)
    require((len(left),len(right))==(n,m),"cohort.sizes",(n,m),(len(left),len(right)))
    require(data_hash(left)==reference["source_order_sha256"],"cohort.order",reference["source_order_sha256"],data_hash(left))
    require(sealed["original_sealed_list_sha256"]==gate["seal"]==reference["sealed_identity_hash"],
            "cohort.seal",gate["seal"],sealed["original_sealed_list_sha256"])
    require(len(np.unique(left))==n and len(np.unique(pairs[:,1]))==n and np.all(np.diff(right)>0),
            "cohort.unique_order","unique test identities and sorted unique gallery","duplicate source/target or unsorted gallery")
    excluded=np.vstack([sealed["train"],sealed["dev"]])
    require(not np.isin(right,excluded[:,1]).any() and not np.isin(left,excluded[:,0]).any(),
            "cohort.disjoint","no training/dev identities","training/dev overlap")
    gold=np.searchsorted(right,pairs[:,1])
    require(np.all(gold<m) and np.array_equal(right[np.minimum(gold,m-1)],pairs[:,1]),
            "cohort.gold","all gold targets present","target missing")
    U,keys=ops.graph_queries(graph,left,np.asarray(sealed["dev"])[:,0])
    require(json.loads(json.dumps(keys))==reference["keys"],"predicates.E14_keys",reference["keys"],keys)
    require(U.dtype==np.bool_ and U.shape==(len(keys),n),"predicates.shape",(len(keys),n),list(U.shape))
    bundle=RAW/f"{tag}_inputs.npz"
    if bundle.exists():
        with np.load(bundle) as data:
            for name,arr in dict(left=left,right=right,gold=gold,U=U).items():
                require(np.array_equal(arr,data[name]),"inputs.existing."+name,data_hash(arr),data_hash(data[name]))
    else: put_npz(bundle,left=left,right=right,gold=gold,U=U)
    put(RAW/f"{tag}_keys.json",dict(graph=graph,keys=keys,support_full=U.sum(axis=1).tolist(),identity_path=str(identity),
                                      identity_sha256=file_hash(identity),e14_reference_sha256=file_hash(e14),sealed_hash=gate["seal"]))
    return left,right,gold,U


def provenance(args,graph,seed):
    tag=graph.replace("/","_");paths=available_embeddings(args,graph,seed)
    path=RAW/f"{tag}_s{seed}_embeddings.json"
    info=[dict(path=str(p),sha256=file_hash(p),bytes=p.stat().st_size) for p in paths]
    if path.exists(): require(read(path)==info,"embedding.changed",read(path),info)
    else: put(path,info)
    return paths


def scores(paths,left,right,batch):
    emb=[np.load(p,mmap_mode="r",allow_pickle=False) for p in paths]
    need=int(max(left.max(),right.max()))
    for p,a in zip(paths,emb):
        require(a.dtype==np.float32 and a.ndim==2 and len(a)>need,"embedding.shape_dtype",
                "2D float32 with indices available",dict(path=str(p),shape=a.shape,dtype=str(a.dtype),max_id=need))
    # All dot products use the native (d,m) transpose of a contiguous float32 target slice.
    targets=[np.asarray(a[right]).T for a in emb]
    S=np.empty((len(left),len(right)),dtype=np.float32)
    for begin in range(0,len(left),batch):
        ls=left[begin:begin+batch]
        buf=emb[0][ls]@targets[0]
        np.add(buf,emb[1][ls]@targets[1],out=buf)
        np.add(buf,emb[2][ls]@targets[2],out=buf)
        np.divide(buf,np.float32(3),out=buf)
        if not np.isfinite(buf).all():
            bad=np.argwhere(~np.isfinite(buf))
            raise Check("score.finite","all scores finite",f"{len(bad)} invalid in batch starting {begin}",
                        [dict(source_id=int(ls[i]),target_id=int(right[j]),value=str(buf[i,j])) for i,j in bad[:20]])
        S[begin:begin+len(ls)]=buf
    return S


def exact(S):
    costs=np.empty(S.shape,dtype=np.float64)
    np.negative(S,out=costs)
    tic=time.perf_counter()
    rows,targets=linear_sum_assignment(costs)
    elapsed=time.perf_counter()-tic
    require(np.array_equal(rows,np.arange(len(S))),"assignment.rows",len(S),rows.tolist()[:20] if len(rows)==len(S) else len(rows))
    return targets,elapsed


def auction(S):
    """Forward rectangular auction, zero start, private target prices, deterministic tie order."""
    n,m=S.shape
    require(1<n<=m,"auction.shape","1 < sources <= targets",S.shape)
    price=np.zeros(m,np.float64);owner=np.full(m,-1,np.int64)
    pred=np.full(n,-1,np.int64);todo=list(range(n-1,-1,-1));buf=np.empty(m,np.float64)
    bids=0
    while todo:
        i=todo.pop()
        np.subtract(S[i],price,out=buf)
        j=int(np.argmax(buf));v=float(buf[j]);buf[j]=-np.inf
        step=v-float(buf.max())+EPSILON
        old=float(price[j]);price[j]+=step
        require(np.isfinite(price[j]) and price[j]>old,"auction.bid","finite positive price increment",[i,j,old,float(price[j]),step])
        prev=owner[j]
        if prev>=0:todo.append(int(prev))
        owner[j]=i;pred[i]=j;bids+=1
    # Rectangular epsilon-CS and the zero price of unused targets also bound objective suboptimality.
    mis=0.
    for i,j in enumerate(pred):
        np.subtract(S[i],price,out=buf)
        mis=max(mis,float(buf.max()-buf[j]))
    require(mis<=EPSILON+1.e-11 and np.all(price[owner<0]==0),"auction.epsilon_CS",
            "max row regret <= epsilon plus roundoff, unused prices zero",mis)
    return pred,dict(bids=bids,epsilon=EPSILON,max_row_regret=mis,objective_error_bound=n*mis)


def checked_map(p,n,m,one_to_one):
    require(p.ndim==1 and len(p)==n,"mapping.count",n,list(p.shape))
    bad=np.flatnonzero((p<0)|(p>=m))
    require(not len(bad),"mapping.targets",f"integers in [0,{m})",len(bad),
            [dict(row=int(i),target=int(p[i])) for i in bad[:20]])
    if one_to_one:
        _,counts=np.unique(p,return_counts=True)
        require(len(counts)==n,"assignment.one_to_one",n,len(counts))


def elapsed_prediction(pilot_seconds,target_n):
    # Rectangular dense LSAP bound O(n^2*m), with fixed m within each graph.
    return pilot_seconds*(target_n/2048)**2


def basename(graph,seed,n):
    return f"{graph.replace('/','_')}_s{seed}_n{n}"


def paths_for(graph,seed,n):
    pre=basename(graph,seed,n)
    return RAW/(pre+"_maps.npz"),RAW/(pre+"_metrics.json")


def prior_maps(path,n,m):
    with np.load(path,allow_pickle=False) as z:
        row=z["Row"];assign=z["Assignment"]
        info=json.loads(z["meta"].tobytes())
    checked_map(row,n,m,False);checked_map(assign,n,m,True)
    require(data_hash(row)==info["row_sha256"] and data_hash(assign)==info["assignment_sha256"],
            "maps.digests","both equal archived map digests",[data_hash(row),data_hash(assign)])
    return row,assign,info


def validate_auction(graph,seed,paths,left,right,batch):
    pilotpath,_=paths_for(graph,seed,2048);_,ref,info=prior_maps(pilotpath,2048,len(right))
    require(info["solver"]=="scipy_exact","auction.pilot_reference","scipy_exact",info["solver"])
    receipt=RAW/(basename(graph,seed,2048)+"_auction_gate.json")
    if receipt.exists():
        gate=read(receipt)
        require(gate["status"]=="passed" and gate["epsilon"]==EPSILON and gate["assignment_sha256"]==data_hash(ref) and
                gate["scores_sha256"]==info["scores_sha256"],"auction.cached_validation","matching exact pilot",gate)
        return
    S=scores(paths,left[:2048],right,batch)
    require(data_hash(S)==info["scores_sha256"],"auction.pilot_scores",info["scores_sha256"],data_hash(S))
    trial,cert=auction(S);checked_map(trial,2048,len(right),True)
    bad=np.flatnonzero(ref!=trial)
    require(not len(bad),"auction.exact_2048_row_equality",0,len(bad),
            [dict(row=int(i),source_id=int(left[i]),exact_target_id=int(right[ref[i]]),
                  auction_target_id=int(right[trial[i]]),exact_score=float(S[i,ref[i]]),auction_score=float(S[i,trial[i]])) for i in bad[:20]])
    put(receipt,dict(status="passed",rows=2048,epsilon=EPSILON,assignment_sha256=data_hash(trial),
                     scores_sha256=info["scores_sha256"],**{k:v for k,v in cert.items() if k!="epsilon"}))


def solve_cell(graph,seed,n,paths,left,right,batch,pilot):
    pmap,_=paths_for(graph,seed,n);m=len(right)
    if pmap.exists(): return prior_maps(pmap,n,m)
    eta=None if pilot is None else elapsed_prediction(pilot,n)
    fallback=n!=2048 and eta>TIME_BUDGET
    if fallback:validate_auction(graph,seed,paths,left,right,batch)
    start=utc();tic=time.perf_counter()
    with Memory() as mem:
        S=scores(paths,left[:n],right,batch)
        score_s=time.perf_counter()-tic;score_sha=data_hash(S)
        t=time.perf_counter();row=S.argmax(axis=1);row_s=time.perf_counter()-t
        t=time.perf_counter()
        if fallback:
            ass,certificate=auction(S)
            solve_s=time.perf_counter()-t
        else:
            ass,solve_s=exact(S);certificate=None
        solver_wall=time.perf_counter()-t
        checked_map(row,n,m,False);checked_map(ass,n,m,True)
        obj=float(S[np.arange(n),ass].sum(dtype=np.float64))
        del S
    solver="auction" if fallback else "scipy_exact"
    info=dict(graph=graph,seed=seed,n_sources=n,n_targets=m,scoring_batch=batch,solver=solver,score_s=score_s,
              row_s=row_s,solver_s=solve_s,solver_wall_s=solver_wall,elapsed_s=mem.elapsed,peak_rss_bytes=mem.peak,
              process_lifetime_peak_bytes=mem.lifetime_peak,eta_s_before=eta,objective=obj,auction_certificate=certificate,
              scores_sha256=score_sha,row_sha256=data_hash(row),assignment_sha256=data_hash(ass),start_utc=start,end_utc=utc())
    # The two mappings and their timing receipt commit together immediately after a solve.
    put_npz(pmap,Row=row,Assignment=ass,meta=np.frombuffer(json.dumps(info).encode(),dtype=np.uint8))
    return row,ass,info


def summarize_cell(ops,graph,seed,n,right,gold,U,row,assignment,meta):
    m=len(right);g=gold[:n];rows=np.arange(n,dtype=np.int64)
    degrees=np.bincount(row,minlength=m)
    contested=int((degrees>=2).sum());row_on_contested=int(degrees[degrees>=2].sum())
    correction=int(((row!=g)&(assignment==g)).sum())
    new_error=int(((row==g)&(assignment!=g)).sum())
    require(correction-new_error==int((assignment==g).sum()-(row==g).sum()),"link_accounting","net correct difference",correction-new_error)
    result=[];traces=[]
    for dec,p in [("Row",row),("Assignment",assignment)]:
        ic=[];rc=[]
        for idx,u in enumerate(U[:,:n]):
            idc=ops.counts(p[u],g[u])
            rowc=ops.counts(rows[u]*m+p[u],rows[u]*m+g[u])
            ic.append(idc);rc.append(rowc)
            traces.append(dict(predicate=idx,decoder=dec,support=int(u.sum()),id_counts=idc,row_counts=rowc))
        result.append(dict(graph=graph,seed=seed,n_sources=n,n_targets=m,ratio=n/m,decoder=dec,
            link_acc=100*float((p==g).mean()),id_f1=100*ops.f1(ic),row_f1=100*ops.f1(rc),
            collisions=100*row_on_contested/n,corrections=100*correction/n,new_errors=100*new_error/n,
            elapsed_s=meta["score_s"]+(meta["row_s"] if dec=="Row" else meta["solver_wall_s"]),
            collision_targets=contested,chosen_targets=int((degrees>0).sum()),sources_on_contested=row_on_contested,
            n_corrected=correction,n_new_error=new_error,n_predicates=len(ic),n_empty_predicates=int((U[:,:n].sum(1)==0).sum()),
            n_correct=int((p==g).sum()),solver=meta["solver"] if dec=="Assignment" else "argmax"))
    return dict(status="passed",metrics=result,predicates=traces,solver=meta)


def identify_scope(graph,n,m):
    full_n,full_m,_=GRAPHS[graph]
    require(m==full_m and n in {512,2048,min(5120,full_n),full_n},
            "summary.dimensions",[full_n,full_m],[n,m])
    return dict(n_sources=n,n_targets=m,density=n/m,scope="full" if n==full_n else "prefix",
                is_full=n==full_n)


def density_diagnostics(pairs,intervals):
    trends=[];steps=[]
    for graph,(full_n,m,seeds) in GRAPHS.items():
        sizes=sorted({512,2048,min(5120,full_n),full_n})
        for label in ["mean",*range(seeds)]:
            if label=="mean":
                vals={r["n_sources"]:r["mean"] for r in intervals
                      if r["graph"]==graph and r["metric"]=="delta_id_f1"}
            else:
                vals={r["n_sources"]:r["delta_id_f1"] for r in pairs if r["graph"]==graph and r["seed"]==label}
            if set(vals)!=set(sizes):continue
            diffs=[]
            for a,b in zip(sizes,sizes[1:]):
                diff=vals[b]-vals[a];diffs.append(diff)
                steps.append(dict(graph=graph,seed=label,from_n=a,to_n=b,from_density=a/m,to_density=b/m,
                                  from_delta_id_f1=vals[a],to_delta_id_f1=vals[b],difference_pp=diff,
                                  decrease=diff<0))
            trends.append(dict(graph=graph,seed=label,n_seeds=seeds if label=="mean" else 1,
                               n_sizes=len(sizes),min_density=sizes[0]/m,max_density=sizes[-1]/m,
                               monotone_nondecreasing=all(x>=0 for x in diffs),n_decreases=sum(x<0 for x in diffs),
                               largest_drop_pp=max(0.,-min(diffs))))
    table(OUT/"A_density_monotonicity.csv",trends)
    table(OUT/"A_density_steps.csv",steps)


def persist_outputs():
    cells=sorted(RAW.glob("*_metrics.json"));rows=[];pairs=[];times=[]
    for path in cells:
        obj=read(path)
        require(obj["status"]=="passed","metrics.status","passed",str(path))
        r,a=obj["metrics"];meta=obj["solver"]
        require((r["decoder"],a["decoder"])==("Row","Assignment"),"metrics.decoders","Row/Assignment",str(path))
        graph=r["graph"];seed=r["seed"];n=r["n_sources"];m=r["n_targets"]
        require(all(r[k]==a[k]==meta[k] for k in ("graph","seed","n_sources","n_targets")),
                "summary.paired_identity","same source and target cohorts",str(path))
        scope=identify_scope(graph,n,m)
        require(r["ratio"]==a["ratio"]==scope["density"],"summary.density",scope["density"],[r["ratio"],a["ratio"]])
        rows.extend([{**rec,**scope} for rec in (r,a)])
        pairs.append(dict(graph=graph,seed=seed,**scope,
                          delta_id_f1=a["id_f1"]-r["id_f1"],delta_row_f1=a["row_f1"]-r["row_f1"]))
        times.append(dict(graph=graph,seed=seed,**scope,solver=meta["solver"],
            score_s=meta["score_s"],row_s=meta["row_s"],assignment_solver_s=meta["solver_s"],
            assignment_wall_s=meta["solver_wall_s"],cell_elapsed_s=meta["elapsed_s"],peak_rss_bytes=meta["peak_rss_bytes"],
            process_lifetime_peak_bytes=meta["process_lifetime_peak_bytes"],
            full_exact_eta_from_2048_s=elapsed_prediction(meta["solver_s"],GRAPHS[r["graph"]][0]) if r["n_sources"]==2048 else ""))
    rows.sort(key=lambda x:(list(GRAPHS).index(x["graph"]),x["seed"],x["n_sources"],x["decoder"]!="Row"))
    table(OUT/"A_fullscale.csv",rows)
    pairs.sort(key=lambda x:(list(GRAPHS).index(x["graph"]),x["seed"],x["n_sources"]))
    table(OUT/"A_prefix_paired.csv",pairs)
    full=[x for x in pairs if x["is_full"]]
    table(OUT/"A_paired.csv",full)
    prefix_ci=[];full_ci=[]
    for graph,(n,m,ns) in GRAPHS.items():
        for size in sorted({512,2048,min(5120,n),n}):
            unit=[r for r in pairs if r["graph"]==graph and r["n_sources"]==size]
            if not unit:continue
            seeds=[r["seed"] for r in unit]
            require(len(seeds)==len(set(seeds)) and set(seeds)<=set(range(ns)),"summary.seeds",ns,seeds)
            if set(seeds)!=set(range(ns)):continue
            draws=np.random.default_rng(0).integers(ns,size=(10000,ns))
            for field in ("delta_id_f1","delta_row_f1"):
                v=np.array([r[field] for r in unit]);dist=v[draws].mean(1)
                lo,hi=np.quantile(dist,[.025,.975])
                item=dict(graph=graph,metric=field,mean=float(v.mean()),lo=float(lo),hi=float(hi),
                          **identify_scope(graph,size,m),n_seeds=ns)
                prefix_ci.append(item)
                if size==n:full_ci.append(item)
    table(OUT/"A_intervals.csv",full_ci);table(OUT/"A_prefix_intervals.csv",prefix_ci)
    table(OUT/"A_eta.txt",times)
    density_diagnostics(pairs,prefix_ci)
    return full_ci


def check_direction(intervals):
    records=[]
    for rec in intervals:
        d=rec["mean"]
        direction="gain" if d>0 else ("loss" if d<0 else "unchanged")
        row=dict(**rec,direction=direction,units="percentage points",stop=False)
        if rec["metric"]=="delta_id_f1" and rec["graph"]=="FBDB15K/norm":
            tag="loss" if d<0 else ("rewrite_above_1" if d>1 else ("small_gain_above_original_0.81" if d>.81 else "within_original_bound"))
            put(OUT/"A_FBDB_decision.json",dict(**row,status=tag,exceeded_previous_stop_threshold=d>3.,
                checkpoint="All five full-source FB-DB seed pairs. Direction is recorded under this continuation."))
        records.append(row)
    table(OUT/"A_directions.csv",records)


def csv_rows(path):
    with path.open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))


def main(args):
    RAW.mkdir(exist_ok=True)
    cfg=dict(protocol="Experiment A continuation",source=str(args.source),extension=str(args.extension),round2=str(args.round2),scoring_batch=args.batch,
        source_code={"query_scope.py":file_hash(LIB/"query_scope.py"),
                     "confirmatory_data.py":file_hash(LIB/"confirmatory_data.py")},
        score="(float32 depth 0 + depth 1 + depth 2)/3, native gallery order",threads=2,
        full_eta="measured pilot linear_sum_assignment call time * (n_full/2048)^2, fixed m",
        elapsed_s="each decoder includes common scoring and its own complete decoding wall time",
        collision_rates="percent of source rows; both decoder records repeat Row collision and paired correction/new-error diagnostics",
        f1_units="0 to 100; deltas in percentage points; ratio=n_sources/n_targets; empty predicate counts included",
        continuation="Reuse verified archived cells. Direction and density decreases are recorded. All data, map, solver and resource assertions remain active.",
        density="n_sources/n_targets, constant target gallery within each graph; ascending source prefixes followed by the full cohort",
        memory="20-ms process RSS sampling during score+solve, plus Windows lifetime peak working set; one CPU compute process",
        seed_bootstrap=0,epsilon=EPSILON,auction_cutoff_s=TIME_BUDGET,
        interpreter=sys.executable,python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__)
    meta_path=OUT/"continued_manifest.json"
    if meta_path.exists():require(read(meta_path)==cfg,"run_manifest.resume",read(meta_path),cfg)
    else:put(meta_path,cfg)
    with (OUT/"commands.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(dict(utc=utc(),command=[sys.executable,*sys.argv],cwd=os.getcwd(),script_sha256=file_hash(Path(__file__))))+"\n")
    ops=load_functions(args.source)
    graphs=[args.graph] if args.graph else list(GRAPHS)
    check_direction(persist_outputs())
    for graph in graphs:
        nfull,m,nseeds=GRAPHS[graph]
        CTX.update(graph=graph,stage="load cohort")
        left,right,gold,U=inputs(args,ops,graph)
        for seed in range(nseeds):
            CTX.update(seed=seed,n=2048,stage="embedding provenance")
            paths=provenance(args,graph,seed)
            sizes=[2048,512]+([5120] if 5120<nfull else [])+[nfull]
            pilot=None
            for n in sizes:
                CTX.update(n=n,stage="scoring or solving")
                pmap,metrics=paths_for(graph,seed,n)
                require(not metrics.exists() or pmap.exists(),"resume.mapping_for_metrics",str(pmap),"missing")
                row,assign,info=solve_cell(graph,seed,n,paths,left,right,args.batch,pilot)
                require((info["graph"],info["seed"],info["n_sources"],info["n_targets"],info["scoring_batch"])==
                    (graph,seed,n,m,args.batch),"resume.mapping_metadata",[graph,seed,n,m,args.batch],
                    [info[k] for k in ("graph","seed","n_sources","n_targets","scoring_batch")])
                if n==2048:
                    pilot=info["solver_s"]
                    print(f"{graph} seed={seed}: pilot Hungarian {pilot:.3f}s, predicted single full solve "
                          f"{elapsed_prediction(pilot,nfull):.1f}s, measured process peak "
                          f"{info['peak_rss_bytes']/2**20:.1f} MiB",flush=True)
                CTX["stage"]="metrics"
                if metrics.exists():
                    got=read(metrics)
                    require(got["status"]=="passed" and got["solver"]==info,"resume.metric_receipt","verified matching receipt",str(metrics))
                else:
                    record=summarize_cell(ops,graph,seed,n,right,gold,U,row,assign,info)
                    put(metrics,record)
                check_direction(persist_outputs())
                print(f"{graph} seed={seed} n={n} checked",flush=True)
                if args.pilot_only:
                    return 0
                gc.collect()
    return 0


def blocked(exc):
    if isinstance(exc, Check):
        name,expected,actual,examples=exc.name,exc.expected,exc.actual,exc.examples
    else:
        name=type(exc).__name__
        expected="Sufficient memory for current allocations" if isinstance(exc,MemoryError) else "Successful completion of "+CTX["stage"]
        actual=str(exc) or name
        examples=traceback.format_exception(exc)[-20:]
    body=dict(utc=utc(),name=name,expected=expected,actual=actual,cell=CTX,examples=examples)
    put(OUT/"failure.json",body)
    write(OUT/"BLOCKED.md",lambda f:f.write("# Experiment A stopped\n\n"+"".join(
        f"{k} = {json.dumps(v,ensure_ascii=False,default=str)}\n\n" for k,v in body.items())))
    print(f"{name}: {actual}",file=sys.stderr)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(DEFAULT_SOURCE))
    parser.add_argument("--extension",type=Path,default=Path(DEFAULT_EXTENSION))
    parser.add_argument("--round2",type=Path,default=Path(DEFAULT_R2))
    parser.add_argument("--batch",type=int,default=256)
    parser.add_argument("--graph",choices=list(GRAPHS))
    parser.add_argument("--pilot-only",action="store_true",help="Commit the first 2048 pilot, then return.")
    args=parser.parse_args()
    if (OUT/"BLOCKED.md").exists():
        sys.exit("Existing BLOCKED.md. Inspect the recorded failure before starting a corrected run.")
    try:
        require(args.batch>0,"batch.size","positive integer",args.batch)
        with threadpool_limits(2):
            main(args)
    except (Exception,KeyboardInterrupt) as exc:
        blocked(exc)
        raise SystemExit(1)
