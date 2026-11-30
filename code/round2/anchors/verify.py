"""Resume the table gates without rerunning any completed score cell."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "lib"))
import paths as _project_paths

import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

from paths import CODE, LIB, archived_source_path, directory, stage

OUT = stage("anchors")
OLD = directory("EA_PRIOR_ANCHORS", OUT/"initial")
ANCHOR_CODE = CODE/"round2/anchors"
sys.path.insert(0, str(ANCHOR_CODE))
import run_anchors as a
a.OUT, a.RAW = OUT, OUT / "raw"
sys.path.insert(0, str(LIB))
metrics = ("link_acc", "id_f1", "row_f1")
columns = ("closed_row", "closed_dense", "expanded_row", "expanded_dense")

def verify_original_anchors():
    result = []
    for f in sorted(a.FROZEN.glob("*_initial_node_embeddings.npy")):
        tag, seed = re.fullmatch(r".+?__(.+)_block(\d+)_initial_node_embeddings.npy", f.name).groups()
        if tag not in a.GRAPHS:
            continue
        p = OLD / "raw" / f"anchor1_{tag}_s{seed}.json"
        r = a.read(p)
        v = r["result"]
        a.require(r["status"]=="passed" and v["actual"]==v["expected"] and
                  a.sha(archived_source_path(v["reference"],a.ARCH/"results").read_bytes())==v["reference_file_sha256"] and
                  archived_source_path(v["embeddings"][0],a.FROZEN)==f and a.read(archived_source_path(v["reference"],a.ARCH/"results"))["score_sha256"]==v["actual"],
                  "anchor1.existing_record", "verified frozen score record", str(p))
        result.append(dict(graph=tag,seed=int(seed),cell=str(p),receipt_sha256=a.sha(p.read_bytes())))
    a.require({r["graph"] for r in result}==set(a.GRAPHS), "anchor1.four_graphs", list(a.GRAPHS), result)
    return result

def table_gate(graph, targets):
    refdir=stage("row_answers")
    with (refdir/"intervals.csv").open(encoding="utf-8-sig") as f:
        aggregate={(r["gallery"],r["decoder"],r["metric"]):float(r["mean"]) for r in csv.DictReader(f)
                   if r["graph"]==graph and r["family"]=="coarse" and r["budget"]=="128" and r["scorer"]=="DES depth 2"}
    with (refdir/"summary.csv").open(encoding="utf-8-sig") as f:
        historic={(r["gallery"],r["decoder"],int(r["seed"]),int(r["block"])):r for r in csv.DictReader(f)
                   if r["graph"]==graph and r["family"]=="coarse" and r["budget"]=="128" and r["scorer"]=="DES depth 2"}
    parts={}
    for s in range(5):
        for b in range(4):
            parts[s,b]=a.cell(f"anchor2_{graph}_s{s}_b{b}",lambda:a.replay(graph,s,b))
    details=[]
    for key,target in zip(columns,targets):
        gallery,dec=key.split("_")
        gallery="full" if gallery=="expanded" else "closed"
        dec="Assignment" if dec=="dense" else "Row"
        means=a.np.mean([p[key]["values"] for p in parts.values()],axis=0)
        for j,m in enumerate(metrics):
            val=float(means[j])
            details.append(dict(graph=graph,gallery=gallery,decoder=dec,metric=m,printed=target[j],
                                replay=val,archive=aggregate[gallery,dec,m],
                                abs_error_vs_print=abs(val-target[j]),abs_error_vs_archive=abs(val-aggregate[gallery,dec,m]),
                                same_display=f"{val:.1f}"==f"{target[j]:.1f}",passes_literal_tolerance=abs(val-target[j])<=0.01))
    a.save(a.RAW/f"anchor2_{graph}_comparison.json",details)
    failed=[r for r in details if not r["same_display"] or r["abs_error_vs_archive"] > 0.01]
    if failed:
        evidence=[]
        for (s,b), part in parts.items():
            key="closed_dense"
            item=historic["closed","Assignment",s,b]
            evidence.append(dict(seed=s,block=b,closed_assignment_replay=part[key]["values"],
                                 closed_assignment_archive=[float(item[m]) for m in metrics]))
        raise a.Failed("anchor2.table_I."+graph,"raw error <= 0.01 pp from archived mean and same rounded Table I value",
                       failed,evidence)
    return details

def main():
    a.cell("anchor1_original_receipts",verify_original_anchors)
    for graph, targets in zip(a.GRAPHS,a.table_inputs(),strict=True):
        table_gate(graph,targets)
    def check_row():
        result={}
        for k,v in (("closed_dense",36.9),("expanded_dense",7.1)):
            observed=float(a.np.mean([a.read(a.RAW/f"anchor2_FBDB15K_norm_s{s}_b{b}.json")["result"][k]["independent"]
                                      for s in range(5) for b in range(4)]))
            ref = next(x for x in a.read(a.RAW/"anchor2_FBDB15K_norm_comparison.json") if x["gallery"]==("closed" if k=="closed_dense" else "full") and x["decoder"]=="Assignment" and x["metric"]=="row_f1")
            a.require(abs(observed-ref["archive"])<=.01 and f"{observed:.1f}"==f"{v:.1f}","anchor3."+k,[v,ref["archive"]],observed)
            result[k]=observed
        return result
    a.cell("anchor3_independent_row_answer",check_row)

if __name__=="__main__":
    if (OUT/"run_manifest.json").exists():
        sys.exit("Sealed run. See run_manifest.json.")
    a.RAW.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    first=a.now()
    fail=None
    try:
        with a.threadpool_limits(2):
            main()
    except Exception as exc:
        fail=exc if isinstance(exc,a.Failed) else a.Failed(a.ACTIVE,"valid cell",repr(exc),[])
        record=dict(check=fail.check,expected=fail.expect,actual=fail.actual,samples=fail.evidence)
        a.save(a.RAW/"first_failure.json",record)
        human=["# BLOCKED","","Failed check: "+fail.check+".","","Expected: "+str(fail.expect)+".",""]
        if isinstance(fail.actual,list):
            human+=["| Gallery | Decoder | Metric | Printed value | Replayed value | Historical unrounded value | Absolute difference (vs printed) |",
                    "|---|---|---|---:|---:|---:|---:|"]
            human += [f"| {r['gallery']} | {r['decoder']} | {r['metric']} | {r['printed']:.1f} | {r['replay']:.8f} | {r['archive']:.8f} | {r['abs_error_vs_print']:.8f} |"
                      for r in fail.actual if isinstance(r,dict) and "printed" in r]
        else: human += [str(fail.actual)]
        human+=["","## Raw per-seed and per-block diagnostic samples","","Each triple is link accuracy, identifier F1 and row F1.","","~~~jsonl",
                *[json.dumps(x,ensure_ascii=False) for x in fail.evidence],"~~~",""]
        (OUT/"BLOCKED.md").write_text("\n".join(human),encoding="utf-8")
    a.save(OUT/"run_manifest.json",dict(start=first,end=a.now(),elapsed_s=time.perf_counter()-t,
        status="blocked" if fail else "anchors_passed",first_failed_check=fail.check if fail else None,
        command=subprocess.list2cmdline([sys.executable,"-B",str(Path(__file__).resolve())]),
        prior_script_sha256=a.sha((ANCHOR_CODE/"run_anchors.py").read_bytes()),script_sha256=a.sha(Path(__file__).read_bytes()),
        prereg_sha256=a.sha((OUT/"PREREG.md").read_bytes()),packages={k:a.metadata.version(k) for k in ("numpy","scipy","torch","threadpoolctl")},
        gpu=a.gpu_info(),threads={k:a.os.environ[k] for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")},
        cells=a.cells))
    if fail: sys.exit("BLOCKED: "+fail.check)
