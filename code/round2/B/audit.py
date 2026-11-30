"""Quantization audit using validated score anchors and density inputs. All inputs are read only."""
from __future__ import annotations
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "lib"))
import paths as _project_paths

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode=True
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="2"
import numpy as np
from threadpoolctl import threadpool_limits

from paths import ARTIFACTS, CODE, SOURCE, input_stage, load_frozen_scope, protocol, stage

HERE=stage("B")
OLD=SOURCE
ROUND1=ARTIFACTS
TAGS={"FBDB15K_norm":(3,3),"FBYG15K_norm":(2,1),"DBP15K_zh_en":(3,1),"DBP15K_fr_en":(2,1)}
EPS=(4,5,6,7)
CURRENT={}
VERSION="B-20261130-1"

class Invalid(RuntimeError):
    pass

def check(test,field,expected,actual):
    if not test:
        raise Invalid(f"{field}: expected {expected}; actual {actual}")

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def write(path,content):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    temp.write_text(content,encoding="utf8")
    temp.replace(path)

def save(path,value):
    write(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def csvrows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def save_csv(path,rows,cols=None):
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=cols or list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    write(path,buf.getvalue())

@dataclass(frozen=True)
class Condition:
    graph:str
    seed:int
    block:int
    gen:str
    k:int
    decoder:str
    stem:str
    @property
    def fr(self):return self.graph=="DBP15K_fr_en"
    @property
    def name(self):return self.stem+"_"+self.decoder
    def identity(self):
        return dict(graph=self.graph,seed=self.seed,block=self.block,gen=self.gen,k=self.k,decoder=self.decoder)

def inventory(r1):
    cases=[]
    for graph,(n_des,n_cd) in TAGS.items():
        for seed in range(n_des):
            for block in range(4):
                generators=["cosine","csls10","hnsw"]+(["CDMEA-50","CDMEA-200"] if seed<n_cd else [])
                for gen in generators:
                    for k in (1,4,16,64):
                        if gen.startswith("CDMEA") and graph!="DBP15K_fr_en":
                            stem=f"{graph}_cdmea_seed{seed}_epoch{gen.split('-')[1]}_block{block}_cdi_k{k}"
                        else:
                            stem=f"{graph}_seed{seed}_block{block}_{gen.replace('-','')}_k{k}"
                        cases.extend(Condition(graph,seed,block,gen,k,d,stem) for d in ("Edge","Fixed"))
    hist={c.name for c in cases if not c.fr}
    grouped=Counter(c.graph for c in cases)
    check(dict(grouped)==dict(zip(TAGS,(480,256,352,256))),"condition counts",[480,256,352,256],dict(grouped))
    e2=input_stage(r1,"dp_local")
    names={p.stem for p in (e2/"raw").glob("*.json")}
    check(hist==names,"E2 names",sorted(hist-names)[:20],sorted(names-hist)[:20])
    rows=csvrows(e2/"original_map_comparison.csv")
    refs={(r["case"]+"_"+r["decoder"]):r for r in rows}
    check(hist==set(refs) and len(rows)==1088,"historical comparison keys","1088 unique exact keys",len(refs))
    srows=csvrows(e2/"summary.csv")
    ids={(r["graph"],int(r["seed"]),int(r["block"]),r["generator"],int(r["k"]),r["decoder"]) for r in srows}
    expected={(c.graph,c.seed,c.block,c.gen,c.k,c.decoder) for c in cases if not c.fr}
    check(ids==expected and len(srows)==1088,"E2 summary identities","exact graph_prices identities",list(ids^expected)[:20])
    e7=input_stage(r1,"scope_fr")/"raw"
    for c in cases:
        if c.fr:
            for ext in (".json",".npz"):
                check((e7/(c.stem+ext)).is_file(),"FR original scope",c.stem+ext,"missing")
    return cases,refs

class FrozenScores:
    def __init__(self,old,r1):
        self.old,self.r1=old,r1
        self.model=None;self.block=None
    def get(self,c):
        if self.model!=(c.graph,c.seed):
            pat=f"*__{c.graph}_block{c.seed}_initial_node_embeddings.npy"
            found=list((self.old/"frozen_v27").glob(pat))
            check(len(found)==1,"frozen initial checkpoint",1,[p.name for p in found])
            stem=str(found[0]).removesuffix("_node_embeddings.npy")
            self.emb=[np.load(stem+d+"_node_embeddings.npy",mmap_mode="r",allow_pickle=False) for d in ("","_depth1","_depth2")]
            check(all(e.dtype==np.float32 for e in self.emb),"embedding dtypes","float32",[str(e.dtype) for e in self.emb])
            self.model=(c.graph,c.seed)
            self.block=None
        if self.block!=c.block:
            identity=read(self.old/"confirmatory_v27"/(c.graph+"_identities.json"))
            if c.fr:
                manifest=input_stage(self.r1,"scope_fr")/"raw"/f"block{c.block}_manifest.json"
            else:
                manifest=self.old/"revision_v53"/f"{c.graph}_block{c.block}_manifest.json"
            man=read(manifest)
            offset=0 if c.fr else (4096 if c.graph=="DBP15K_zh_en" else 8192)
            n=192 if c.fr else 256
            self.left=np.array(man["source_ids" if c.fr else "sources"],dtype=np.int64)
            self.right=np.array(identity["gallery"],dtype=np.int64)
            self.gold=np.array(man["gold"],dtype=np.int64)
            check(np.all((self.gold>=0)&(self.gold<len(self.right))),"gold target indices","inside gallery",self.gold[:20])
            pairs=identity["test"][offset+n*c.block:offset+n*(c.block+1)]
            check(pairs==np.column_stack((self.left,self.right[self.gold])).tolist(),"cohort seal","exact sealed rows","source/gold differ")
            if c.fr:
                check(man["seal"]==identity["original_sealed_list_sha256"],"FR seal",identity["original_sealed_list_sha256"],man["seal"])
            else:
                check(np.array_equal(self.right,man["targets"]),"target ordering","original full gallery","mismatch")
            self.S=sum(e[self.left]@e[self.right].T for e in self.emb)/3
            check(self.S.dtype==np.float32 and np.isfinite(self.S).all(),"depth-two scores","finite float32",self.S.dtype)
            self.score_sha=array_sha(self.S)
            self.manifest_sha=sha(manifest)
            self.block=c.block
        return self

def validate_mapping(a,C,cols,n,m,dec,role):
    check(a.shape==(n,) and np.issubdtype(a.dtype,np.integer),role+" row count/type",n,(a.shape,a.dtype))
    check(np.all((a>=-1)&(a<m)),role+" target bounds",[-1,m-1],a[(a< -1)|(a>=m)][:20].tolist())
    ok=a>=0;v=a[ok]
    check(np.unique(v).size==len(v),role+" assignment","one-to-one","duplicate")
    allowed=np.any(C[ok]==v[:,None],axis=1) if dec=="Edge" else np.isin(v,cols)
    check(allowed.all(),role+" support","allowed targets",v[~allowed][:20].tolist())

def nearest(values,q):
    if values.shape[1]<2:
        return None,len(values),0
    pair=np.partition(values,-2,axis=1)[:,-2:].astype(np.float64)
    gaps=pair[:,1]-pair[:,0]
    ties=np.sum(np.sum(q==q.max(axis=1,keepdims=True),axis=1)>1)
    return float(gaps.min()),0,int(ties)

def quantize(S,C,cols,cand,decoder,digits,scope,gp,need_solve):
    sub=S[:,cols]
    # Preserve R1 graph_prices.py's float32 multiplication and nearest-even rounding.
    q=np.rint(sub*(10**digits)).astype(np.int64)
    if decoder=="Edge":
        rows=np.arange(len(C))[:,None];valid=q[rows,cand]
        gap,single,ties=nearest(sub[rows,cand],valid)
    else:
        valid=q
        gap,single,ties=nearest(sub,q)
    smin=int(valid.min());bonus=len(C)*int(np.ptp(valid))+1
    pred=None
    if need_solve:
        w=q-smin+bonus
        p=gp.solve(w,cand,decoder,scope)
        check(np.all((p>=-1)&(p<len(cols))),"compact integer assignment","valid index",p[:20].tolist())
        pred=np.full(len(p),-1,dtype=np.int64);ok=p>=0;pred[ok]=cols[p[ok]]
    return pred,gap,single,ties,smin,bonus

def compare(scope,oldp,newp,gold,U):
    oldcounts=np.array([scope.counts(oldp[u],gold[u]) for u in U],np.int64)
    newcounts=np.array([scope.counts(newp[u],gold[u]) for u in U],np.int64)
    changed_q=[j for j,u in enumerate(U) if scope.answer(oldp[u])!=scope.answer(newp[u])]
    ff=float(scope.f1(oldcounts));qf=float(scope.f1(newcounts))
    return dict(rows_diff=int((oldp!=newp).sum()),answers_diff=len(changed_q),f1_diff=100*(qf-ff),float_identifier_f1=ff,
                quant_identifier_f1=qf,float_tp_fp_fn=oldcounts.sum(0).tolist(),quant_tp_fp_fn=newcounts.sum(0).tolist(),
                changed_query_indices=changed_q,changed_row_indices=np.flatnonzero(oldp!=newp).tolist())

class Audit:
    def __init__(self,args,scope,gp,refs):
        self.args,self.scope,self.gp,self.refs=args,scope,gp,refs
        self.scores=FrozenScores(args.original,args.round1)
        self.protocol=sha(protocol("protocol_query_scope.json"))
        self.code_hash=sha(Path(__file__))
        self.historical=[];self.fr=[];self.sensitivity=[]
    def load(self,c):
        archive=(input_stage(self.args.round1,"scope_fr")/"raw" if c.fr else self.args.original/"revision_v53")/(c.stem+".npz")
        info=read(archive.with_suffix(".json")); archive_sha=sha(archive)
        expected={"cosine":"cosine","csls10":"csls10","hnsw":"hnsw"}.get(c.gen)
        if expected is None:expected=c.gen.replace("-","")+("" if c.fr else "_CDI")
        check((info["dataset"].replace("/","_"),info["seed"],info["block"],info["k"],info["retriever"],info["scorer"])==
              (c.graph,c.seed,c.block,c.k,expected,"DESAlign_depth2"),"case role",c.identity(),info["retriever"])
        check(info["protocol_sha256"]==self.protocol,"scope protocol SHA",self.protocol,info["protocol_sha256"])
        score=self.scores.get(c)
        check(info["score_sha256"]==score.score_sha,"scope score SHA",info["score_sha256"],score.score_sha)
        with np.load(archive,allow_pickle=False) as z:
            C,U,gold,oldp=[z[key] for key in ("C","U","gold","edge" if c.decoder=="Edge" else "pool")]
        n,m=score.S.shape
        check(C.shape==(n,c.k) and np.issubdtype(C.dtype,np.integer),"candidate shape/type",(n,c.k),(C.shape,C.dtype))
        check(np.all((C>=0)&(C<m)),"candidate bounds",[0,m-1],C[(C<0)|(C>=m)][:20].tolist())
        check(np.all(np.diff(np.sort(C,axis=1),axis=1)>0),"candidate uniqueness","unique per row","duplicate")
        check(U.ndim==2 and U.shape[1]==n and U.dtype==np.bool_,"predicate masks","boolean predicates x n",(U.shape,U.dtype))
        check(np.array_equal(gold,score.gold),"workload gold","sealed gallery positions","mismatch")
        check((n,m)==(info["n"],info["m"]),"score shape",(n,m),(info["n"],info["m"]))
        cols=np.unique(C); cand=np.searchsorted(cols,C)
        validate_mapping(oldp,C,cols,n,m,c.decoder,"floating reference")
        baseline=None; provenance=dict(float_ref_npz=str(archive),float_array="edge" if c.decoder=="Edge" else "pool",
                float_ref_sha256=archive_sha,scope_json_sha256=sha(archive.with_suffix(".json")),score_sha256=score.score_sha,
                manifest_sha256=score.manifest_sha,quant_ref_json=None,quant_ref_sha256=None)
        if not c.fr:
            p=input_stage(self.args.round1,"dp_local")/"raw"/(c.name+".json")
            hist=read(p);meta=hist["summary"]
            check((meta["graph"],meta["seed"],meta["block"],meta["k"],meta["generator"],meta["decoder"],meta["n"])==
                  (c.graph,c.seed,c.block,c.k,c.gen,c.decoder,n),"E2 condition",c.identity(),str(meta)[:300])
            for key,val in (("candidate_file_sha256",archive_sha),("manifest_sha256",score.manifest_sha),("score_sha256",score.score_sha)):
                check(hist[key]==val,key,hist[key],val)
            baseline=np.array(hist["full_winners"],dtype=np.int64)
            validate_mapping(baseline,C,cols,n,m,c.decoder,"archived quantized ref")
            provenance.update(quant_ref_json=str(p),quant_ref_sha256=sha(p),archived_qmin=hist["quantized_min"],archived_bonus=hist["cardinality_bonus"])
        return score,C,U,gold,oldp,baseline,cols,cand,provenance

    def condition(self,c):
        want_sens=c.graph=="FBDB15K_norm" and c.gen=="csls10" and c.k==16
        digits_list=EPS if want_sens else (6,)
        # A checksum of the program and each parent input protects resumed cell identity.
        path=self.args.out/"raw"/("fr" if c.fr else "historical")/(c.name+".json")
        score,C,U,gold,oldp,baseline,cols,cand,provenance=self.load(c)
        fingerprint=dict(version=VERSION,code_sha256=self.code_hash,**provenance)
        if path.is_file():
            d=read(path)
            check(d.get("status")=="passed" and d["fingerprint"]==fingerprint and
                  list(sorted(int(s) for s in d["precisions"]))==list(sorted(digits_list)),
                  "resume receipt","passed, matching inputs and program","inconsistent cache "+str(path))
        else:
            d=dict(status="passed",condition=c.identity(),fingerprint=fingerprint,precisions={})
            for digits in digits_list:
                CURRENT["epsilon"]=f"1e-{digits}"
                cached=digits==6 and baseline is not None
                proposed,gap,single,ties,smin,bonus=quantize(score.S,C,cols,cand,c.decoder,digits,self.scope,self.gp,not cached)
                quant=baseline if cached else proposed
                validate_mapping(quant,C,cols,len(C),len(score.right),c.decoder,"integer reference")
                if cached:
                    check((provenance["archived_qmin"],provenance["archived_bonus"])==(smin,bonus),"int weights qmin/bonus",
                          (provenance["archived_qmin"],provenance["archived_bonus"]),(smin,bonus))
                result=compare(self.scope,oldp,quant,gold,U)
                check(np.isfinite(result["f1_diff"]),"identifier F1 difference","finite",result["f1_diff"])
                if cached:
                    h=self.refs[c.name]
                    obs=(result["rows_diff"],result["answers_diff"],result["changed_row_indices"])
                    known=(int(h["original_map_different_rows"]),int(h["original_map_different_predicate_answers"]),json.loads(h["different_row_ids"]))
                    check(obs==known and int(h["source_count"])==len(C),"historical differential certificate",known,obs)
                examples=[]
                for i in result["changed_row_indices"][:20]:
                    a=int(oldp[i]);b=int(quant[i])
                    examples.append(dict(**c.identity(),epsilon=f"1e-{digits}",source_row=i,source_id=int(score.left[i]),
                            float_target_col=a,int_target_col=b,float_target_id=int(score.right[a]) if a>=0 else None,
                            int_target_id=int(score.right[b]) if b>=0 else None,float_original_score=float(score.S[i,a]) if a>=0 else None,
                            int_original_score=float(score.S[i,b]) if b>=0 else None))
                result.update(epsilon=f"1e-{digits}",n_sources=len(C),n_predicates=len(U),n_nonempty=int(U.any(1).sum()),
                        min_gap=gap,rows_without_runner_up=single,ties_after_round=ties,cardinality_bonus=bonus,quantized_min=smin,
                        matched_float=int((oldp>=0).sum()),matched_quant=int((quant>=0).sum()),ref_float_sha256=array_sha(oldp),
                        ref_quant_sha256=array_sha(quant),ref_quant_source="archived E2 full_winners" if cached else "recomputed using graph_prices.solve",
                        different_examples=examples)
                check(result["matched_float"]==result["matched_quant"],"maximum cardinality",result["matched_float"],result["matched_quant"])
                if abs(result["f1_diff"])>2:
                    CURRENT["differences"]=examples[:20]
                    raise Invalid(f"pre-registered >2 percentage point divergence, expected |delta| <= 2, actual {result['f1_diff']} pp")
                d["precisions"][str(digits)]=result
            save(path,d)
        for digits in digits_list:
            r=d["precisions"][str(digits)]
            row=dict(**c.identity(),rows_diff=r["rows_diff"],answers_diff=r["answers_diff"],f1_diff=r["f1_diff"],min_gap=r["min_gap"],
                     ties_after_round=r["ties_after_round"],epsilon=r["epsilon"],n_sources=r["n_sources"],predicates=r["n_predicates"],
                     nonempty_predicates=r["n_nonempty"],rows_without_runner_up=r["rows_without_runner_up"],
                     f1_float_pct=100*r["float_identifier_f1"],f1_quant_pct=100*r["quant_identifier_f1"],
                     matched_float=r["matched_float"],matched_quant=r["matched_quant"],float_map_sha256=r["ref_float_sha256"],
                     quant_map_sha256=r["ref_quant_sha256"],quant_reference=r["ref_quant_source"],raw_cell=path.relative_to(self.args.out).as_posix())
            if digits==6:(self.fr if c.fr else self.historical).append(row)
            if want_sens:self.sensitivity.append((row,r["different_examples"]))
    def finish(self):
        out=self.args.out
        check((len(self.historical),len(self.fr),len(self.sensitivity))==(1088,256,96),"completed units",(1088,256,96),
              (len(self.historical),len(self.fr),len(self.sensitivity)))
        small=[];examples=[]
        for digits in EPS:
            batch=[(r,e) for r,e in self.sensitivity if r["epsilon"]==f"1e-{digits}"]
            check(len(batch)==24,"sensitivity cells per precision",24,len(batch))
            ex=[x for _,es in batch for x in es][:max(20-len(examples),0)]; examples.extend(ex)
            rows=[r for r,_ in batch]
            small.append(dict(epsilon=f"1e-{digits}",rows_diff=sum(r["rows_diff"] for r in rows),f1_diff=float(np.mean([r["f1_diff"] for r in rows])),
                        examples=json.dumps(ex,ensure_ascii=False,separators=(",",":")),cells=24,settings_with_row_diffs=sum(r["rows_diff"]>0 for r in rows),
                        answers_diff=sum(r["answers_diff"] for r in rows),max_abs_cell_f1_diff_pp=max(abs(r["f1_diff"]) for r in rows),
                        n_sources=sum(r["n_sources"] for r in rows),ties_after_round=sum(r["ties_after_round"] for r in rows)))
        save_csv(out/"B_quantization.csv",self.historical)
        save_csv(out/"B_FR_quantization.csv",self.fr)
        save_csv(out/"B_sensitivity.csv",small)
        save_csv(out/"B_sensitivity_cells.csv",[r for r,_ in self.sensitivity])
        cols=["graph","seed","block","gen","k","decoder","epsilon","source_row","source_id","float_target_col","int_target_col",
              "float_target_id","int_target_id","float_original_score","int_original_score"]
        save_csv(out/"B_sensitivity_examples.csv",examples,cols)
        def totals(rows):
            return dict(cells=len(rows),graphs=dict(Counter(r["graph"] for r in rows)),changed_settings=sum(r["rows_diff"]>0 for r in rows),
                        rows_diff=sum(r["rows_diff"] for r in rows),answers_diff=sum(r["answers_diff"] for r in rows),
                        max_abs_f1_diff_pp=max(abs(r["f1_diff"]) for r in rows),source_row_instances=sum(r["n_sources"] for r in rows))
        save(out/"B_audit.json",dict(status="passed",historical=totals(self.historical),FR_E7_extension=totals(self.fr),sensitivity_cells=96,
                    unique_sensitivity_examples_written=len(examples),source_program_sha256=self.code_hash,
                    historical_audit_sha256=sha(input_stage(self.args.round1,"dp_local")/"original_map_comparison.csv"),
                    historical_summary_sha256=sha(input_stage(self.args.round1,"dp_local")/"summary.csv")))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original",type=Path,default=OLD)
    parser.add_argument("--round1",type=Path,default=ROUND1)
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    tick=time.monotonic()
    try:
        e2=input_stage(args.round1,"dp_local")
        code=CODE/"dp_local"
        sys.path.insert(0,str(code))
        scope,reference=load_frozen_scope(args.original,e2)
        import graph_prices as gp
        check(Path(gp.__file__).resolve()==(code/"graph_prices.py").resolve(),"graph_prices entry point",code/"graph_prices.py",gp.__file__)
        check(sha(Path(scope.__file__))==sha(reference),"scope source","archived original","SHA differs")
        cases,refs=inventory(args.round1)
        audit=Audit(args,scope,gp,refs)
        with threadpool_limits(limits=2):
            for i,c in enumerate(cases):
                CURRENT.clear();CURRENT.update(c.identity(),stem=c.stem)
                audit.condition(c)
                if (i+1)%32==0:print(f"{i+1}/{len(cases)} verified, {time.monotonic()-tick:.1f} s",flush=True)
        CURRENT.clear();CURRENT["stage"]="write_results"
        audit.finish()
        print("B audit complete",round(time.monotonic()-tick,2),"s",flush=True)
    except (Exception,MemoryError) as exc:
        fail=dict(status="blocked",when=time.strftime("%Y-%m-%dT%H:%M:%S%z"),condition=CURRENT.copy(),
                  error_type=type(exc).__name__,failure=str(exc),traceback=traceback.format_exc())
        save(args.out/"B_first_failure.json",fail)
        write(args.out/"BLOCKED.md",f"# B audit stopped\n\nCondition: {json.dumps(CURRENT,ensure_ascii=False)}\n\n{exc}\n")
        print("BLOCKED:",str(exc),file=sys.stderr,flush=True)
        raise
if __name__=="__main__":main()
