"""Independent row/identifier answer replay. All reported F1 fields are percentage points."""
import csv
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import shutil
import numpy as np
from maps import OUT,OLD,MAP,TAGS,SCORERS,REGIMES

FAMILIES=("coarse","value","cross_filter")
def output_csv(p,rows):
    with p.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,rows[0].keys());writer.writeheader();writer.writerows(rows)
class Rows:
    def __init__(self,path):
        self.f=gzip.open(path,"wt",encoding="utf8",newline="");self.writer=None
    def add(self,row):
        if self.writer is None:
            self.writer=csv.DictWriter(self.f,row.keys());self.writer.writeheader()
        self.writer.writerow(row)
def f1(tp,n):return 2*tp/n if n else 1.

def draws(U,rng):
    """20 independent batches, 50 distinct-K subsets in each; one bit per replicate."""
    n=U.shape[1]
    bits=np.zeros((len(U),n,20),np.uint64)
    for q,mask in enumerate(U):
        k=int(mask.sum())
        if k==0:continue
        selected=np.argpartition(rng.random((1000,n)),k-1,axis=1)[:,:k]
        subs=np.zeros((1000,n),np.uint8)
        np.put_along_axis(subs,selected,1,axis=1)
        padded=np.zeros((n,20,64),np.uint8)
        padded[:,:,:50]=subs.T.reshape(n,20,50)
        bits[q]=np.packbits(padded,axis=2,bitorder="little").copy().view("<u8").reshape(n,20)
    return bits

def measure(target=OUT, selected=None):
    raw=target/"raw";raw.mkdir(parents=True,exist_ok=True)
    archived=OUT/"raw/workloads";archived.mkdir(parents=True,exist_ok=True)
    maps=defaultdict(list)
    for src in sorted(MAP.glob("*.json")):
        md=json.loads(src.read_text());p=src.with_suffix(".npz")
        assert hashlib.sha256(p.read_bytes()).hexdigest()==md["map_sha256"],p
        maps[md["graph"]].append((md,p))
    summaries=[];checks=[];theory=[];pred_rows=Rows(raw/"predicates.csv.gz")
    random_rows=Rows(raw/"random_control_batches.csv.gz")
    for tag,stream in zip(TAGS,np.random.SeedSequence(0).spawn(len(TAGS))):
        if selected is not None and tag != selected:continue
        rng=np.random.default_rng(stream)
        loaded=[]
        for md,path in maps[tag]:
            with np.load(path)as z:loaded.append((md,{k:z[k] for k in z.files}))
        assert len(loaded)==51,(tag,len(loaded))
        for b in range(4):
            controls={}
            for reg in REGIMES:
                fname=f"{tag}_block{b}_{reg}_workload.npz"
                if not (archived/fname).exists():shutil.copyfile(OLD/fname,archived/fname)
                with np.load(archived/fname) as w:
                    g=w["gold"];n=len(g);m=len(w["right"])
                    assert len(set(g))==n
                    owner=np.full(m,-1,int);owner[g]=np.arange(n)
                    predicates=[]
                    for family in FAMILIES:
                        U,V=w[family+"_U"].astype(bool),w[family+"_V"].astype(bool)
                        for i,(u,v) in enumerate(zip(U,V)):
                            predicates.append((family,i,u,v))
                    elig=[(q,u) for q,(fam,i,u,v) in enumerate(predicates) if fam!="cross_filter" and v.all() and u.any()]
                    signature=tuple((q,u.tobytes()) for q,u in elig)
                    if signature not in controls:
                        controls[signature]=draws(np.array([u for _,u in elig]),rng)
                    bits=controls[signature]; equal=[q for q,_ in elig]
                    K=np.array([u.sum() for _,u in elig])
                    for md,loaded_maps in loaded:
                        key=dict(graph=tag,scorer=md["scorer"],budget=md["budget"],budget_feasible=md["actual_labels"],
                                 seed=md["seed"],block=b,gallery="closed" if reg=="closed" else "full")
                        for dec in ("row","dense"):
                            p=loaded_maps[f"{reg}_{b}_{dec}"];assert p.min()>=0 and p.max()<m
                            j=owner[p]; inject=len(np.unique(p))==n
                            if dec=="dense":assert inject
                            common=dict(**key,decoder="Assignment" if dec=="dense" else "Row")
                            family_rec=defaultdict(list);gaps=[];residuals=[]
                            for fam,q,u,v in predicates:
                                pg=u & v[p]; gg=u & v[g]
                                # Deduplicate identifiers for the legacy metric only.
                                pa,ga=np.unique(p[pg]),g[gg]
                                itp=len(np.intersect1d(pa,ga,assume_unique=True))
                                rtp=int((pg & gg & (p==g)).sum())
                                idden=len(pa)+len(ga);rowden=int(pg.sum()+gg.sum())
                                fi,fr=f1(itp,idden),f1(rtp,rowden)
                                gap=fi-fr;gaps.append(gap)
                                swapped=(j>=0)&(j!=np.arange(n))&pg&gg[np.maximum(j,0)]
                                wcount=int(swapped.sum())
                                err=abs(gap-(2*wcount/idden if idden else 0.)) if dec=="dense" else None
                                if err is not None:residuals.append(err)
                                family_rec[fam].append((itp,idden,rtp,rowden))
                                pred_rows.add(dict(**common,family=fam,query=q,K=len(ga),M=len(pa),row_M=int(pg.sum()),
                                    id_tp=itp,row_tp=rtp,swap_count=wcount,id_f1=100*fi,row_f1=100*fr,gap=100*gap,
                                    thm2_1_abs_error_fraction=err if err is not None else ""))
                            for fam,items in family_rec.items():
                                it,iden,rt,rden=map(int,np.sum(items,axis=0))
                                fi,fr=f1(it,iden),f1(rt,rden)
                                summaries.append(dict(**common,family=fam,predicates=len(items),id_tp=it,
                                    id_den=iden,row_tp=rt,row_den=rden,id_f1=100*fi,row_f1=100*fr,gap=100*(fi-fr),
                                    link_acc=100*float(np.mean(p==g))))
                            checks.append(dict(**common,predicates=len(gaps),injective=inject,
                                max_abs_error_fraction=max(residuals) if residuals else "",
                                empirical_mean_gap_pp=100*np.mean(gaps),empirical_max_gap_pp=100*max(gaps)))
                            if dec!="dense":continue
                            assert max(residuals)<=1e-12,(common,max(residuals))
                            a=int(np.count_nonzero(p==g));inside=np.flatnonzero((p!=g)&(j>=0))
                            real=100*np.array(gaps)[equal]
                            predicted=100*(len(inside)/n)*(K-1)/(n-1)
                            both=bits[:,inside,:]&bits[:,j[inside],:]
                            batches=100*np.bitwise_count(both).sum(axis=1)/(K[:,None]*50)
                            for t,q in enumerate(equal):
                                fam,i,_,_=predicates[q]
                                random_rows.add(dict(**common,family=fam,query=i,K=int(K[t]),a=a,b=len(inside),n=n,
                                    predicted=predicted[t],observed=real[t],
                                    **{f"random_batch_{h}":value for h,value in enumerate(batches[t])}))
                            bm=batches.mean(axis=0)
                            theory.append(dict(**common,predicates=len(equal),n=n,a=a,b=len(inside),
                                predicted=np.mean(predicted),random_control=np.mean(bm),real=np.mean(real),
                                **{f"random_batch_{h}":value for h,value in enumerate(bm)}))
            print("replayed",tag,b,flush=True)
    pred_rows.f.close();random_rows.f.close()
    output_csv(target/"summary.csv",summaries);output_csv(target/"thm2_check.csv",checks)
    output_csv(raw/"thm2_block_cells.csv",theory)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--graph",choices=TAGS)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    measure(a.out,a.graph)
