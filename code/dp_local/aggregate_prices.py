"""Summarize complete E2 and graph E3 checkpoints with conditional crossed intervals."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))

import paths as layout
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

import numpy as np

RESULTS = layout.ARTIFACTS
GNAME = {"DBP15K_zh_en":"ZH--EN","FBDB15K_norm":"FB--DB","FBYG15K_norm":"FB--YG"}
GEN = {"csls10":"CSLS-10","hnsw":"HNSW","cosine":"Cosine","CDMEA-50":"CDMEA-50","CDMEA-200":"CDMEA-200"}


def write(path, records):
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def cross(records, keys):
    seeds = sorted({r["seed"] for r in records})
    x = np.empty((len(seeds),4,len(keys)))
    for i,s in enumerate(seeds):
        for b in range(4):
            cell = [r for r in records if r["seed"]==s and r["block"]==b]
            assert len(cell) in (1,5)
            x[i,b] = np.mean([[r[key] for key in keys] for r in cell],axis=0)
    rng = np.random.default_rng(0)
    s = rng.integers(len(seeds),size=(10000,len(seeds)))
    b = rng.integers(4,size=(10000,4))
    sampled = x[s[:,:,None],b[:,None,:]].mean(axis=(1,2))
    low,high = np.percentile(sampled,[2.5,97.5],axis=0)
    fields = {}
    for j,key in enumerate(keys):
        fields.update({key:float(x[:,:,j].mean()),key+"_lo":float(low[j]),key+"_hi":float(high[j])})
    return fields


def fmt(row, key, factor=1., digits=1):
    m,l,h = [row[key+k]*factor for k in ("","_lo","_hi")]
    return f"{m:.{digits}f} [{l:.{digits}f}, {h:.{digits}f}]"


def latex(path, caption, tab, head, body):
    slash = chr(92)
    lines = [slash+"begin{table*}[t]",slash+"centering"+slash+"scriptsize",
             slash+"caption{"+caption+"}",slash+"begin{tabular}{"+tab+"}",slash+"hline",
             " & ".join(head)+slash*2,slash+"hline"]
    lines.extend(" & ".join(map(str,row))+slash*2 for row in body)
    lines.extend([slash+"hline",slash+"end{tabular}",slash+"end{table*}"])
    with path.open("a",encoding="utf8") as out:
        out.write("\n".join(lines)+"\n")


def e2():
    base=layout.stage("dp_local")
    raw=[json.loads(p.read_text()) for p in sorted((base/"raw").glob("*.json"))]
    assert len(raw)==1088
    rows = [r["summary"] for r in raw]
    for r in raw:
        assert r["primal_scaled"] == r["dual_scaled"]
    write(base/"summary.csv",rows)
    grp=defaultdict(list)
    for r in rows:
        if r["k"]==16:
            grp[tuple(r[k] for k in ("graph","generator","decoder"))].append(r)
    cols=["dp_answer_disagree","dp_row_disagree","tied_rows","ctx_dp","ctx_closure",
          "t_price_ms","t_online_ms","t_closure_ms","price_bytes","map_bytes","t_map_ms",
          "map_answer_disagree","map_row_disagree","closure_row_disagree","predicates","row_decisions"]
    headline=[]
    b1,b2,b3=[],[],[]
    for (g,gen,d),runs in sorted(grp.items()):
        r=cross(runs,cols)
        headline.append(dict(graph=g,generator=gen,decoder=d,model_seeds=len(runs)//4,blocks=4,**r))
        pre=[GNAME[g],GEN[gen],d]
        b1.append(pre+[fmt(r,"dp_answer_disagree",digits=0),fmt(r,"dp_row_disagree",digits=0),
                       fmt(r,"tied_rows",digits=2),fmt(r,"ctx_dp",100.),fmt(r,"ctx_closure",100.)])
        b2.append(pre+[fmt(r,k,digits=3) for k in ("t_price_ms","t_online_ms","t_closure_ms","t_map_ms")])
        b3.append(pre+[fmt(r,k,digits=0) for k in ("price_bytes","map_bytes","map_answer_disagree")])
    write(base/"headline_k16.csv",headline)
    table=base/"table.tex"
    table.write_text("",encoding="utf8")
    latex(table,"Graph scope replay at $k=16$. Disagreements and tied rows are counts per block. Source context is the mean percentage over nonempty predicates. Brackets are graph-conditional 95"+chr(92)+"% crossed seed/block intervals.","lllrrrrr",["Graph","Retriever","Decoder","Answers","Rows","Tied","Local context","Closure context"],b1)
    latex(table,"Graph scope time in milliseconds per block at $k=16$. Online, closure and map times cover all predicates. Times were measured alongside other experiments.","lllrrrr",["Graph","Retriever","Decoder","Prices","Online","Closure","Map"],b2)
    latex(table,"Stored payloads (bytes) at $k=16$. Prices include compact target identifiers and tie exceptions. Cache disagreements count changed answers.","lllrrr",["Graph","Retriever","Decoder","Price state","Map","Cache disagreement"],b3)


def e3():
    base=layout.stage("heldout")
    raw=[json.loads(p.read_text()) for p in sorted((base/"raw"/"graph").glob("*.json"))]
    assert len(raw)==960
    rows = [r for case in raw for r in case["summary"]]
    write(base/"graph_summary.csv",[{k:v for k,v in r.items() if k not in ("query_tp","query_fp","query_fn")} for r in rows])
    grp=defaultdict(list)
    for r in rows:
        g,s,b=re.fullmatch(r"(.*)_seed(\d+)_block(\d+)",r["instance"]).groups()
        grp[g,r["decoder"],r["f"],r["method"]].append(dict(r,seed=int(s),block=int(b)))
    keys=["agree_ref","acc","link_f1","query_f1","collide_with_pL","collide_within"]
    headline=[]
    for (g,d,f,m),runs in sorted(grp.items()):
        headline.append(dict(graph=g,decoder=d,f=f,method=m,seeds=len(runs)//20,blocks=4,splits=5,**cross(runs,keys)))
    write(base/"graph_headline.csv",headline)
    table=base/"table_graph.tex"
    table.write_text("",encoding="utf8")
    for f in (.1,.25,.5):
        select=[r for r in headline if r["f"]==f]
        body=[[GNAME[r["graph"]],r["decoder"],r["method"].replace("_"," ")]
              +[fmt(r,k,100.) for k in keys[:4]]+[fmt(r,k) for k in keys[4:]] for r in select]
        latex(table,f"Graph holdouts, {round(f*100)}"+chr(92)+"%. Agreement, accuracy and F1 are percentages. Collision columns count occupied-target choices and excess duplicate assignments respectively. Five splits are averaged within seed and block.","lllrrrrrr",["Graph","Decoder","Method","Agreement","Accuracy","Link F1","Query F1","Occupied","Duplicates"],body)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("experiment",choices=["E2","E3"])
    args=parser.parse_args()
    (e2 if args.experiment=="E2" else e3)()
