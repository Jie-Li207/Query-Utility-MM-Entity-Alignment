"""Aggregate the completed 4-block cells and form graph-conditional intervals."""
import csv
from collections import defaultdict
import numpy as np
from maps import OUT,TAGS,SCORERS,csvrows
from measure import output_csv

SHORT=dict(zip(TAGS,("FB--DB","FB--YG","ZH--EN","FR--EN")))
RNG={}
def interval(a):
    s,b=a.shape
    if (s,b) not in RNG:
        rng=np.random.default_rng(0)
        RNG[s,b]=(rng.integers(s,size=(10000,s)),rng.integers(b,size=(10000,b)))
    i,j=RNG[s,b];sim=a[i[:,:,None],j[:,None,:]].mean((1,2))
    return list(map(float,[a.mean(),*np.quantile(sim,[.025,.975])]))
def array(group,field):
    cells={(int(r["seed"]),int(r["block"])):float(r[field]) for r in group}
    seeds=sorted(set(s for s,b in cells))
    assert seeds==list(range(len(seeds))) and len(group)==len(cells)==len(seeds)*4
    return np.array([[cells[s,b] for b in range(4)] for s in seeds])
def grouping(rows,keys):
    groups=defaultdict(list)
    for row in rows:groups[tuple(row[k] for k in keys)].append(row)
    return groups
def table(filename,caption,headers,rows):
    bs=chr(92)
    text=[bs+"begin{table*}[t]",bs+"centering"+bs+"small",bs+"caption{"+caption+"}",bs+"begin{tabular}{l"+"r"*(len(headers)-1)+"}",
          bs+"toprule"," & ".join(headers)+" "+bs*2,bs+"midrule"]
    text+=[" & ".join(row)+" "+bs*2 for row in rows]
    text += [bs+"bottomrule",bs+"end{tabular}",bs+"end{table*}"]
    (OUT/filename).write_text("\n".join(text)+"\n",encoding="utf8")
def main():
    summary=csvrows(OUT/"summary.csv")
    keys=["graph","scorer","budget","budget_feasible","gallery","decoder","family"]
    intervals=[]
    for grp,rows in grouping(summary,keys).items():
        for metric in ("id_f1","row_f1","gap","link_acc"):
            x=array(rows,metric);mean,lo,hi=interval(x)
            intervals.append(dict(**dict(zip(keys,grp)),metric=metric,mean=mean,lo95=lo,hi95=hi,
                                  seeds=len(x),blocks=4,unit="percentage points" if metric=="gap" else "percent"))
    thm=csvrows(OUT/"raw/thm2_block_cells.csv");aggregates=[]
    for grp,rows in grouping(thm,keys[:5]).items():
        key=dict(zip(keys[:5],grp))
        data={field:array(rows,field) for field in ("predicted","random_control","real")}
        means={k:v.mean() for k,v in data.items()}
        bb=np.array([array(rows,f"random_batch_{h}").mean() for h in range(20)])
        mc_se=bb.std(ddof=1)/np.sqrt(20)
        a=dict(**key,seeds=len(data["real"]),blocks=4,**means,
               real_to_predicted=means["real"]/means["predicted"] if means["predicted"] else "",
               random_to_predicted=means["random_control"]/means["predicted"] if means["predicted"] else "",
               random_mc_se=mc_se,random_minus_predicted=means["random_control"]-means["predicted"],
               real_minus_predicted=means["real"]-means["predicted"],mc_batch_count=20,
               mc_95_compatible=abs(means["random_control"]-means["predicted"])<=2.093024*mc_se)
        for field,mat in {**data,"real_minus_predicted":data["real"]-data["predicted"],
                          "random_minus_predicted":data["random_control"]-data["predicted"]}.items():
            mean,lo,hi=interval(mat);a[field+"_lo95"]=lo;a[field+"_hi95"]=hi
            intervals.append(dict(**key,decoder="Assignment",family="nonempty_all_targets",metric=field,
                                  mean=mean,lo95=lo,hi95=hi,seeds=len(mat),blocks=4,unit="percentage points"))
        i,j=RNG[data["predicted"].shape]
        expected=data["predicted"][i[:,:,None],j[:,None,:]].mean((1,2))
        for metric,num in (("real_to_predicted","real"),("random_to_predicted","random_control")):
            numerator=data[num][i[:,:,None],j[:,None,:]].mean((1,2))
            valid=expected>0
            a[metric+"_undefined_resamples"]=int((~valid).sum())
            lo,hi=np.quantile(numerator[valid]/expected[valid],[.025,.975]) if valid.any() else ("","")
            a[metric+"_lo95"]=lo;a[metric+"_hi95"]=hi
            intervals.append(dict(**key,decoder="Assignment",family="nonempty_all_targets",metric=metric,
                                  mean=a[metric],lo95=lo,hi95=hi,seeds=len(mat),blocks=4,unit="ratio"))
        aggregates.append(a)
    output_csv(OUT/"thm2_predicted_vs_observed.csv",aggregates)
    output_csv(OUT/"intervals.csv",intervals)
    lut={(r["graph"],r["scorer"],r["budget"],r["gallery"],r["decoder"],r["metric"]):r
         for r in intervals if r["family"]=="coarse"}
    def v(tag,scorer,budget,gal,dec,metric):
        return lut[tag,scorer,budget,gal,dec,metric]["mean"]
    def line(tag,scorer,budget,gal,dec):
        return " / ".join(f"{v(tag,scorer,budget,gal,dec,m):.1f}" for m in ("link_acc","id_f1","row_f1"))
    table("table.tex","Main-test DESAlign depth two, 128 labels. Each cell gives link accuracy / identifier-answer F1 / row-answer F1 in percent. Coarse predicates, five seeds and four blocks.",
          ["Graph","Closed Row","Closed assignment","Full Row","Full assignment"],
          [[SHORT[tag]]+[line(tag,"DES depth 2","128",gal,dec) for gal in ("closed","full") for dec in ("Row","Assignment")] for tag in TAGS])
    table("table_II_row.tex","Closed assignment with 128 labels. Link accuracy / identifier F1 / row F1 in percent; five DESAlign or control seeds and three CDMEA seeds.",
          ["Scorer",*SHORT.values()],[[name]+[line(t,name,"128","closed","Assignment") for t in TAGS] for name in SCORERS])
    table("table_label_budgets.tex","Assignment across the label ladder. Each cell gives coarse identifier F1 / row F1 / gap in points. FR--EN uses 1,688 feasible labels for both larger requests.",
          ["Graph","Requested labels","Closed","Full"],
          [[SHORT[tag],budget.replace("%",r"\%")]+[" / ".join(f"{v(tag,'DES depth 2',budget,gal,'Assignment',m):.1f}" for m in ("id_f1","row_f1","gap")) for gal in ("closed","full")] for tag in TAGS for budget in ("128","512","2048","30%")])
    headline=[r for r in aggregates if r["scorer"]=="DES depth 2" and r["budget"]=="128"]
    table("table_theorem.tex","Excess identifier credit for complete DESAlign assignments at 128 labels. Means are percentage points across nonempty predicates with unrestricted target sets, four blocks and five seeds.",
          ["Graph","Gallery","Predicted","Random","Real","Real / pred.","Random / pred."],
          [[SHORT[r["graph"]],r["gallery"],*[f"{r[m]:.3f}" for m in ("predicted","random_control","real","real_to_predicted","random_to_predicted")]] for r in headline])
    output_csv(OUT/"headline_theorem.csv",headline)
    checks=csvrows(OUT/"thm2_check.csv")
    dense=[r for r in checks if r["decoder"]=="Assignment"]
    row=[r for r in checks if r["decoder"]=="Row"]
    print("summary cells",len(summary),"assignments",len(dense),"row maps",len(row),"per-predicate identity checks",sum(int(r["predicates"]) for r in dense),
          "max residual",max(float(r["max_abs_error_fraction"]) for r in dense))
    for r in headline:print(r["graph"],r["gallery"],*[round(r[k],6) for k in ("predicted","random_control","real","random_mc_se")])
if __name__=="__main__":main()
