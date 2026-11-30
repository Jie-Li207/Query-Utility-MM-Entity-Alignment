"""Read-only validation of archived score anchors. Run with Python -B."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "lib"))
import paths as _project_paths

import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"
import csv
import ctypes
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
from threadpoolctl import threadpool_limits

from paths import LIB, SOURCE, WORK as SCRATCH, stage

OUT = stage("anchors") / "initial"
RAW = OUT / "raw"
WORK = SOURCE
ARCH = WORK / "confirmatory_v27"
FROZEN = WORK / "frozen_v27"
ROW_ANSWERS = stage("row_answers")
LADDER = SCRATCH/"ladder"/"emb"
LADDER_RESULTS = stage("label_ladder")
GRAPHS = {"FBDB15K_norm":5, "FBYG15K_norm":5, "DBP15K_zh_en":5, "DBP15K_fr_en":3}
ACTIVE = "initialization"
started = datetime.now(timezone.utc)
cells = []

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def save(p, obj):
    tmp = p.with_suffix(p.suffix + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    tmp.replace(p)

def sha(s):
    return hashlib.sha256(s).hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

class Failed(Exception):
    def __init__(self, check, expect, actual, evidence):
        self.check, self.expect, self.actual = check, expect, actual
        self.evidence = list(evidence)[:20]

def require(ok, check, expect, actual, evidence=()):
    if not ok:
        raise Failed(check, expect, actual, evidence)

def cell(name, f):
    global ACTIVE
    ACTIVE = name
    path = RAW / (name + ".json")
    if path.exists():
        record = read(path)
        require(record["status"] == "passed", "completed_cell", "passed", record["status"])
    else:
        begin = time.perf_counter()
        first = now()
        try:
            value = f()
        except Exception as e:
            cells.append(dict(cell=name, status="failed", start=first, end=now(), elapsed_s=time.perf_counter()-begin))
            raise
        record = dict(cell=name, status="passed", start=first, end=now(), elapsed_s=time.perf_counter()-begin, result=value)
        save(path, record)
    cells.append({k:record[k] for k in ("cell","status","start","end","elapsed_s")})
    print(name, record["status"], flush=True)
    return record["result"]

def input_inventory():
    result = {}
    for graph, count in GRAPHS.items():
        for seed in range(count):
            key = f"{graph}_block{seed}_initial"
            arrays = [sorted(FROZEN.glob(f"*__{key}{depth}_node_embeddings.npy")) for depth in ("","_depth1","_depth2")]
            refs = sorted((ARCH/"results").glob(f"*__{key}_test0_closed_depth2.json"))
            result[graph, seed] = (arrays, refs)
    return result

def score_check(graph, seed, arrays, ref):
    zfile = ARCH / f"{graph}_block0_closed_workload.npz"
    original = read(ref)
    with np.load(zfile) as z:
        left, right = z["left"], z["right"]
    meta = original["rows"][0]
    require((meta["seed"], meta["block"], meta["mode"], meta["regime"], meta["dataset"].replace("/","_"),meta["score"]) ==
            (seed, 0, "initial", "closed", graph, "depth2"), "reference_identity", [graph,seed,0], meta["dataset"])
    embedded = [np.load(paths[0], mmap_mode="r") for paths in arrays]
    require(all(a.dtype == np.float32 for a in embedded), "embedding_dtype", "float32", [str(a.dtype) for a in embedded])
    for a in embedded:
        require(min(left.min(),right.min())>=0 and max(left.max(),right.max())<len(a),
                "embedding_index_bounds", f"[0,{len(a)})", [int(left.max()),int(right.max())])
    scores = sum(a[left] @ a[right].T for a in embedded) / 3
    require(scores.shape == (meta["source_n"],meta["target_n"]) and np.isfinite(scores).all(), "score_shape_finite",
            [meta["source_n"],meta["target_n"]],list(scores.shape))
    actual = sha(scores.tobytes())
    target = original["score_sha256"]
    if actual != target:
        # The reference JSON contains only the whole-matrix hash. Expose real
        # mapping comparisons as diagnostics without inferring differing float entries.
        with np.load(ref.with_suffix(".npz")) as archive:
            expected_rows = archive["row"].copy()
        observed_rows = scores.argmax(axis=1)
        order = sorted(range(len(left)), key=lambda i: expected_rows[i]==observed_rows[i])
        evidence = [dict(source_id=int(left[i]), archived_row=int(right[expected_rows[i]]),
                         recomputed_row=int(right[observed_rows[i]]),
                         recomputed_row_sha256=sha(scores[i].tobytes())) for i in order[:20]]
        raise Failed("anchor1.score_sha256."+graph+"."+str(seed),target,actual,evidence)
    return dict(graph=graph,seed=seed,shape=list(scores.shape),dtype=str(scores.dtype),
                reference=str(ref),reference_file_sha256=sha(ref.read_bytes()),expected=target,actual=actual,
                workload=str(zfile),workload_sha256=sha(zfile.read_bytes()),embeddings=[str(a[0]) for a in arrays])

def coverage(inv):
    missing, differences = [], []
    for (graph, seed), (arrays, refs) in inv.items():
        for typ, paths in zip(("score_sha256_reference","depth0","depth1","depth2"),(refs,*arrays)):
            if len(paths) == 1:
                continue
            pattern=(f"*__{graph}_block{seed}_initial_test0_closed_depth2.json" if typ=="score_sha256_reference"
                     else f"*__{graph}_block{seed}_initial"+("" if typ=="depth0" else "_"+typ)+"_node_embeddings.npy")
            expected_dir=ARCH/"results" if typ=="score_sha256_reference" else FROZEN
            alt=LADDER/f"{graph}_n128_seed{seed}_d{typ[-1]}.npy" if typ.startswith("depth") else LADDER_RESULTS/"raw"/f"{graph}_n128_seed{seed}_eval.json"
            extra = {"path":str(alt),"exists":alt.is_file()}
            if typ=="score_sha256_reference" and alt.is_file():
                alternate = read(alt)
                extra["score_sha256_field_present"] = '"score_sha256"' in json.dumps(alternate)
                extra["checkpoint_sha256"]=alternate.get("checkpoint_sha256")
            differences.append(dict(graph=graph,seed=seed,field=typ,expected_pattern=str(expected_dir/pattern),
                                    expected_file_count=1,actual_file_count=len(paths),alternate=extra))
        if len(refs)!=1 or any(len(p)!=1 for p in arrays):
            missing.append(f"{graph}/s{seed}")
    available = len(inv)-len(missing)
    save(RAW/"anchor1_inventory.json",dict(requested=len(inv),available=available,missing_graph_seeds=missing,
                                           missing_inputs=differences))
    require(not missing, "anchor1.all_seed_block0_reference_coverage",
            f"{len(inv)}/{len(inv)} graph-seeds with three frozen_v27 depth arrays and an independent block-0 closed score_sha256 in confirmatory_v27/results",
            f"{available}/{len(inv)} complete. Missing graph-seeds: {', '.join(missing)}",differences)
    return dict(covered=available)

def table_inputs():
    table=ROW_ANSWERS/"table.tex"
    return [[tuple(float(v.strip()) for v in field.split("/")) for field in line.split("&")[1:]]
            for raw in table.read_text().splitlines() if (line:=raw.strip().rstrip(chr(92)).strip()).startswith(("FB--DB &","FB--YG &","ZH--EN &","FR--EN &"))]

def replay(graph,seed,block):
    import query_scope as scope
    maps=ROW_ANSWERS/"raw/maps"/f"{graph}__DES_depth_2__128__s{seed}.npz"
    result={}
    with np.load(maps) as m:
        for reg in ("closed","expanded"):
            with np.load(ARCH/f"{graph}_block{block}_{reg}_workload.npz") as w:
                u,v,g=w["coarse_U"],w["coarse_V"],w["gold"]
                for decoder in ("row","dense"):
                    p=m[f"{reg}_{block}_{decoder}"]
                    require(len(p)==len(g) and p.min()>=0 and p.max()<v.shape[1] and
                            (decoder=="row" or len(np.unique(p))==len(g)), "map_valid", "one valid target per source",str(maps))
                    ids,rows,direct=[],[],[]
                    for sel,mask in zip(u,v):
                        pred,truth=sel & mask[p],sel & mask[g]
                        ids.append(scope.counts(p[pred],g[truth]))
                        i=np.arange(len(g),dtype=np.int64)
                        rows.append(scope.counts(i[pred]*v.shape[1]+p[pred],i[truth]*v.shape[1]+g[truth]))
                        # Independent E13 count identity, aggregated with the original scope.f1.
                        tp=int((pred & truth & (p==g)).sum())
                        direct.append([tp,int(pred.sum())-tp,int(truth.sum())-tp])
                    values=[100*float(np.mean(p==g)),100*scope.f1(ids),100*scope.f1(rows)]
                    require(np.isfinite(values).all(), "metrics_finite","all finite",values)
                    result[reg+"_"+decoder]=dict(values=values,counts_id=ids,counts_row=rows,independent=100*scope.f1(direct))
    return result

def gates():
    inv=input_inventory()
    for (graph,seed),(arr,refs) in inv.items():
        if len(refs)==1 and all(len(p)==1 for p in arr):
            cell(f"anchor1_{graph}_s{seed}",lambda:score_check(graph,seed,arr,refs[0]))
    cell("anchor1_coverage",lambda:coverage(inv))
    targets=table_inputs()
    order=["closed_row","closed_dense","expanded_row","expanded_dense"]
    for i,graph in enumerate(GRAPHS):
        data=[cell(f"anchor2_{graph}_s{s}_b{b}",lambda:replay(graph,s,b)) for s in range(5) for b in range(4)]
        def compare():
            values=[[float(x) for x in np.mean([r[key]["values"] for r in data],axis=0)] for key in order]
            diffs=[dict(column=key,metric=metric,expected=expected,actual=actual,difference=actual-expected)
                   for key,ref,obs in zip(order,targets[i],values) for metric,expected,actual in zip(("link","id","row"),ref,obs)
                   if abs(actual-expected)>0.01]
            require(not diffs,"anchor2.table_I."+graph,"absolute error <= 0.01 pp",diffs,diffs)
            return dict(values=values)
        cell(f"anchor2_compare_{graph}",compare)
    def anchor3():
        vals={}
        for key,expected in [("closed_dense",36.9),("expanded_dense",7.1)]:
            actual=float(np.mean([read(RAW/f"anchor2_FBDB15K_norm_s{s}_b{b}.json")["result"][key]["independent"]
                                   for s in range(5) for b in range(4)]))
            require(abs(actual-expected)<=0.01,"anchor3."+key,expected,actual)
            vals[key]=actual
        return vals
    cell("anchor3_independent_row_answer",anchor3)

def gpu_info():
    try:
        nvml=ctypes.WinDLL("nvml.dll")
        if nvml.nvmlInit_v2(): return "NVML initialization unavailable"
        dev=ctypes.c_void_p()
        name,driver=ctypes.create_string_buffer(96),ctypes.create_string_buffer(96)
        require(nvml.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(dev))==0,"gpu_device","0","NVML error")
        nvml.nvmlDeviceGetName(dev,name,len(name))
        nvml.nvmlSystemGetDriverVersion(driver,len(driver))
        nvml.nvmlShutdown()
        return dict(model=name.value.decode(),driver=driver.value.decode())
    except OSError as err:
        return str(err)

if __name__=="__main__":
    if (OUT/"BLOCKED.md").exists() or (OUT/"run_manifest.json").exists():
        sys.exit("Sealed run. See the existing run_manifest.json.")
    RAW.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(LIB))
    status="anchors_passed"
    error=None
    try:
        with threadpool_limits(2): gates()
    except Exception as exc:
        error=exc if isinstance(exc,Failed) else Failed(ACTIVE,"successful execution",repr(exc),[])
        status="blocked"
        record=dict(check=error.check,expected=error.expect,actual=error.actual,cell=ACTIVE,
                    samples=error.evidence,stopped_utc=now())
        save(RAW/"first_failure.json",record)
        desc=["# BLOCKED — anchor validation","","First failed check: "+error.check+".","","Expected: "+str(error.expect),
              "","Actual: "+str(error.actual),"","Raw-hash assertions passed: "+str(sum(c["status"]=="passed" and c["cell"].startswith("anchor1_") for c in cells))+
              ". After the first failure, the remaining anchors and experiments A and B stop.","",
              "## Difference samples","","Samples come from the actual file listing or measured values. The full record is in raw/.","","~~~jsonl"]
        desc += [json.dumps(d,ensure_ascii=False) for d in error.evidence]+["~~~",""]
        (OUT/"BLOCKED.md").write_text("\n".join(desc),encoding="utf-8")
    manifest=dict(status=status,start=started.isoformat(),end=now(),command=subprocess.list2cmdline([sys.executable,"-B",str(Path(__file__).resolve())]),
                  cwd=str(Path.cwd()),python=sys.version,platform=platform.platform(),gpu=gpu_info(),
                  threads={k:os.environ[k] for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")},
                  packages={k:metadata.version(k) for k in ("numpy","scipy","torch","threadpoolctl")},
                  prereg_sha256=sha((stage("anchors")/"PREREG.md").read_bytes()),script_sha256=sha(Path(__file__).read_bytes()),
                  cells=cells,first_failed_check=error.check if error else None)
    save(OUT/"run_manifest.json",manifest)
    if error: sys.exit("BLOCKED: "+error.check)
