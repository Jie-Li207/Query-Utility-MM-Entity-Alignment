"""Check all quantized maps against the original floating-point Table 4 caches."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))

import csv
import json
import paths as layout
from pathlib import Path
import numpy as np

out=layout.stage("dp_local")
scope=layout.SOURCE/"revision_v53"
rows=[]
for path in sorted((out/"raw").glob("*.json")):
    stem,dec=path.stem.rsplit("_",1)
    obj=json.loads(path.read_text())
    with np.load(scope/(stem+".npz")) as z:
        p=z["edge" if dec=="Edge" else "pool"]
        U=z["U"]
    maps=np.asarray(obj["full_winners"])
    changed_locs=np.flatnonzero(p!=maps)
    def answer(m):
        return set(m[m>=0].tolist())
    rows.append(dict(case=stem,decoder=dec,source_count=len(p),original_map_different_rows=len(changed_locs),
                     original_map_different_predicate_answers=sum(answer(p[u])!=answer(maps[u]) for u in U),
                     different_row_ids=json.dumps(changed_locs.tolist())))
assert len(rows)==1088
with (out/"original_map_comparison.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
