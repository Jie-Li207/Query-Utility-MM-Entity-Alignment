"""Rebuild the two catalog scores via the supplied audit; verify frozen splits and record map checks."""
import argparse
from pathlib import Path
import json
import hashlib
import time
import numpy as np
from threadpoolctl import threadpool_limits
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import paths as layout
import catalog_audit as audit


def save_json(path, obj):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    temp.replace(path)


def prepare(name, data, evidence, cache, results):
    start = time.perf_counter()
    a, b, pairs = audit.load(name, data)
    tr, dev, test = pairs[:128], pairs[128:256], pairs[256:]
    original = json.loads((evidence / (name + "_results.json")).read_text())
    x, la, rb = audit.score(a, b, tr)
    checks = dict(catalog=name, archive_sha256=audit.digest((data/(name+".zip")).read_bytes()),
                  ordered_pairs_sha256=audit.digest(np.asarray(pairs,dtype="<i8").tobytes()),
                  settings={k:original[k] for k in ("tau","gamma","delta","cap")}, cases=[])
    for group, part in (("dev",dev),("block0",test[:256]),("block1",test[256:])):
        gallery = np.setdiff1d(np.arange(len(b)), tr[:,1] if group=="dev" else pairs[:256,1])
        U = audit.predicates(a, part[:,0])
        for percent in (0,20,40):
            count = round(len(part) * percent/100)
            right,gold,scores,edge,degrees = audit.inputs(x,la,rb,len(a),part[:,0],gallery,part[:,1],count)
            fname = f"{name}_{group}_removed{percent}"
            case = dict(group=group,percent=percent,removed=count,stem=fname)
            if group != "dev":
                suffix = "" if percent==0 else f"_removed{percent}"
                with np.load(evidence/f"{name}_{group}{suffix}.npz") as ref:
                    for key,v in dict(left=part[:,0],right=right,gold=gold,U=U).items():
                        if not np.array_equal(ref[key],v):
                            raise ValueError(f"Frozen split or predicate mismatch {group} {percent} {key}")
                    masks = dict(edge=edge,pool=np.broadcast_to(degrees>0,edge.shape),
                                 gated=audit.support(scores,edge,degrees,original["gamma"],original["delta"],original["cap"]))
                    mismatch = {}
                    variants = {}
                    for method,mask in masks.items():
                        p,_ = audit.decode(scores,mask,original["tau"])
                        mismatch[method] = int(np.sum(p!=ref[method]))
                        variants[method] = dict(current=audit.evaluate(p,gold,U),archived=audit.evaluate(ref[method],gold,U))
                    case.update(frozen_split_and_predicates_exact=True,map_diff_rows=mismatch,measures=variants)
            with (cache/(fname+".partial")).open("wb") as f:
                np.savez_compressed(f,left=part[:,0],right=right,gold=gold,scores=scores,edge=edge,degrees=degrees,U=U)
            (cache/(fname+".partial")).replace(cache/(fname+".npz"))
            checks["cases"].append(case)
    checks["elapsed_s"]=time.perf_counter()-start
    save_json(results/(name+"_preflight.json"),checks)
    print(name,[(c["stem"], c["map_diff_rows"]) for c in checks["cases"] if "map_diff_rows" in c],flush=True)


def main():
    parser=argparse.ArgumentParser()
    for key, default in (("data", layout.WORK / "catalog/data"),
                         ("evidence", layout.stage("catalog_reference")),
                         ("cache", layout.WORK / "catalog/cache"),
                         ("results", layout.stage("catalog_preparation"))):
        parser.add_argument("--"+key,type=Path,default=default)
    args=parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    args.results.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(2):
        for name in audit.ARCHIVES:
            prepare(name,**vars(args))


if __name__=="__main__":
    main()
