"""Build matched-seed ladder estimates. For continuation, bootstrap the ratio of mean advantages."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))
import paths as _project_paths

from pathlib import Path
import csv,json,sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from paths import stage
OUT=stage('label_ladder')
NAMES={'FBDB15K/norm':'FB–DB','FBYG15K/norm':'FB–YG','DBP15K/zh_en':'ZH–EN','DBP15K/fr_en':'FR–EN'}
COLORS=['#006b77','#b65126','#5a4a94','#546722']
SHAPES=['o','s','^','D']

def save_csv(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def raw_arrays(r):
    main={(v['block'],v['regime'],v['decoder']):v for v in r['main']}
    cont={(v['targets'],v['decoder']):v for v in r['continuation']}
    out={}
    for reg in ('closed','expanded'):
        for dec in ('row','dense'):
            for key in ('acc','query_f1'):
                out[f'{reg}_{dec}_{key}']=np.array([main[b,reg,dec][key] for b in range(4)])
        out[reg+'_acc']=out[reg+'_dense_acc']
        out[reg+'_adv']=out[reg+'_dense_query_f1']-out[reg+'_row_query_f1']
    for k in (256,1024):out['cont_adv_'+str(k)]=np.asarray([cont[k,'dense']['query_f1']-cont[k,'row']['query_f1']])
    for key in ('scope_edge','scope_pool','scope_fixed','pool_f1_delta','pool_edge_f1_diff'):
        if r['scope']:out[key]=np.asarray([b[key] for b in r['scope']])
    return out


def aggregate(out=OUT, nseeds=3, suffix=''):
    rows=[];cells=[]
    for ds in NAMES:
        tag=ds.replace('/','_')
        plan=json.loads((out/'raw'/(tag+'_budget_plan.json')).read_text())
        for idx,(requested,n) in enumerate(zip(plan['requested'],plan['actual'])):
            budget='30%' if idx==3 else str(requested)
            arr=[]; ids=[]
            for s in range(nseeds):
                f=out/'raw'/f'{tag}_n{n}_seed{s}_eval.json'
                if not f.exists():continue
                arr.append(raw_arrays(json.loads(f.read_text())));ids.append(s)
            if not arr:continue
            for s,data in zip(ids,arr):
                summary=dict(graph=ds,budget=budget,budget_feasible=n,seed=s)
                means={k:float(v.mean()) for k,v in data.items()}
                means['rel_reduction']=1-means['cont_adv_1024']/means['cont_adv_256'] if means['cont_adv_256'] else None
                order='closed_acc expanded_acc closed_adv expanded_adv cont_adv_256 cont_adv_1024 rel_reduction scope_edge scope_pool scope_fixed pool_f1_delta'.split()
                for k in order:summary[k]=means.get(k)
                for r in ('closed','expanded'):
                    for dec in ('row','dense'):
                        for k in ('acc','query_f1'):summary[f'{r}_{dec}_{k}']=means[f'{r}_{dec}_{k}']
                rows.append(summary)
            if len(arr)!=nseeds:continue
            rng=np.random.default_rng(0);I=rng.integers(0,nseeds,size=(10000,nseeds));J=rng.integers(0,4,size=(10000,4))
            boot={};means={}
            for k in arr[0]:
                a=np.array([v[k] for v in arr])
                means[k]=float(a.mean())
                boot[k]=a[I[:,:,None],J[:,None,:]].mean((1,2)) if a.shape[1]==4 else a[:,0][I].mean(1)
            means['rel_reduction']=1-means['cont_adv_1024']/means['cont_adv_256'] if means['cont_adv_256'] else np.nan
            with np.errstate(divide='ignore',invalid='ignore'):
                boot['rel_reduction']=1-boot['cont_adv_1024']/boot['cont_adv_256']
            for k,mean in means.items():
                finite=boot[k][np.isfinite(boot[k])]
                if len(finite):lo,hi=np.quantile(finite,[.025,.975])
                else:lo,hi=np.nan,np.nan
                cells.append(dict(graph=ds,budget=budget,requested_pairs=requested,actual_pairs=n,feasible=n==requested,seeds='/'.join(map(str,ids)),
                                  blocks=1 if k.startswith('cont_') or k=='rel_reduction' else 4,metric=k,
                                  mean=mean,lo95=lo,hi95=hi,undefined_bootstrap=int(10000-len(finite))))
    save_csv(out/f'summary{suffix}.csv',rows);save_csv(out/f'intervals{suffix}.csv',cells)
    return rows,cells


def figure(cells,suffix=''):
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.9),sharex=True)
    for j,(ds,graph) in enumerate(NAMES.items()):
        color=COLORS[j]
        d={(v['actual_pairs'],v['metric']):v for v in cells if v['graph']==ds}
        for ax,key in zip(axes,('rel_reduction','scope_pool')):
            for i,n in enumerate(sorted({v[0] for v in d})):
                if (n,key) not in d:continue
                x=d[n,'expanded_acc'];y=d[n,key]
                for loc,row,vert in ((x['mean'],y,True),(y['mean'],x,False)):
                    if vert:ax.vlines(100*loc,100*row['lo95'],100*row['hi95'],color=color,alpha=.43,lw=.9)
                    else:ax.hlines(100*loc,100*row['lo95'],100*row['hi95'],color=color,alpha=.43,lw=.9)
                ax.plot(100*x['mean'],100*y['mean'],marker=SHAPES[i],ms=5,lw=0,color=color,markeredgecolor='white',markeredgewidth=.45)
    for ax,title in zip(axes,('Continuation advantage reduction (%)','Pool scope disagreement (%)')):
        ax.set_xlabel('Expanded identity accuracy (%)')
        ax.set_ylabel(title)
        ax.grid(axis='both',color='#ebebeb',lw=.6);ax.set_axisbelow(True);ax.spines[['right','top']].set_visible(False)
    fig.legend([Line2D([0],[0],lw=2,color=c) for c in COLORS],NAMES.values(),ncol=4,loc='upper center',bbox_to_anchor=(.50,1.01),frameon=False)
    fig.legend([Line2D([0],[0],marker=m,ls='none',color='#343434',ms=5) for m in SHAPES],['128 labels','512 labels','2,048 or maximum','30% of pairs'],ncol=4,loc='lower center',bbox_to_anchor=(.50,-.005),frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,.07,1,.91));fig.savefig(OUT/f'ladder{suffix}.pdf',bbox_inches='tight');plt.close(fig)


def table(cells,suffix=''):
    index={(v['graph'],v['budget'],v['metric']):v for v in cells}
    lines=[r'\begingroup\footnotesize\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{llrrrrr}',r'Graph & Budget & Actual pairs & Expanded acc. & Adv. reduction & Pool disagree. & Pool $\Delta$F1 \\']
    for ds,name in NAMES.items():
        for budget in ('128','512','2048','30%'):
            if (ds,budget,'expanded_acc') not in index:continue
            keys=['expanded_acc','rel_reduction','scope_pool','pool_f1_delta']
            vals=[]
            for k in keys:
                if (ds,budget,k) not in index:vals.append('--');continue
                r=index[ds,budget,k];vals.append(f"{100*r['mean']:.2f} [{100*r['lo95']:.2f}, {100*r['hi95']:.2f}]")
            n=index[ds,budget,'expanded_acc']['actual_pairs']
            lines.append(' & '.join([name.replace('–','--'),budget.replace('%',r'\%'),str(n)]+vals)+r' \\')
    lines.extend([r'\end{tabular}',r'\endgroup'])
    (OUT/f'table{suffix}.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':
    _,cells=aggregate();figure(cells);table(cells)
    if '--five' in sys.argv:
        for n,suffix in ((3,'_3seed'),(5,'')):
            _,cells=aggregate(nseeds=n,suffix=suffix);figure(cells,suffix);table(cells,suffix)


