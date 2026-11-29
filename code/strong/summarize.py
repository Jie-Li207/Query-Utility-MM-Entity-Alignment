"""Build E11 graph summaries and intervals from the retained block-level evidence."""
from cases import *
import sys

SCOPE_METRICS='scope_edge scope_pool scope_fixed edge_f1_delta pool_f1_delta fixed_f1_delta closure_frac lcc_frac indeg_skew hub1_share'.split()
def extract(mode):
    scopes=[]; main=[];parents=[]
    for ds in BUDGET:
        settings=(DES,CDI,OWN) if mode=='baseline' else (config(ds),)
        for label in settings:
            nseed=3 if label in (CDI,OWN) else 5
            for s in range(nseed):
                for b in range(4):
                    for k in ((16,) if nseed==3 else (1,4,16,64)):
                        scopes.append(scopecell(ds,label,s,b,k))
                if nseed==3:continue
                p=R1/'E1_label_ladder/raw'/f'{tag(ds)}_n128_seed{s}_eval.json' if label==DES else OUT/'raw'/f'{stage(ds,s)}_eval.json'
                a=read(p)
                assert len(a['main'])==16 and len(a['continuation'])==4
                parents.append(dict(graph=ds,config=label,seed=s,input_name=p.name,sha256=sha(p),checkpoint_sha256=a['checkpoint_sha256']))
                for orig in a['main']+a['continuation']:
                    main.append(dict(graph=ds,config=label,seed=s,cohort='main' if 'regime' in orig else 'continuation',block=orig.get('block',0),
                                     regime=orig.get('regime',orig.get('targets')),decoder=orig['decoder'],acc=orig['acc'],query_f1=orig['query_f1'],tp=orig['TP_FP_FN'][0],fp=orig['TP_FP_FN'][1],fn=orig['TP_FP_FN'][2]))
    rowcsv(OUT/'raw'/f'{mode}_scope_cells.csv',scopes);rowcsv(OUT/'raw'/f'{mode}_main_cells.csv',main);rowcsv(OUT/'raw'/f'{mode}_main_sources.csv',parents)
    if mode=='baseline':
        base=[r for r in csv.DictReader((R1/'E1_label_ladder/summary.csv').open()) if r['budget']=='128']
        assert len(base)==20
        rowcsv(OUT/'raw'/'baseline_e1_unchanged.csv',base)
def merge():
    def rows(name):return list(csv.DictReader((OUT/'raw'/name).open(encoding='utf8')))
    scopes=rows('baseline_scope_cells.csv')+rows('strong_scope_cells.csv');main=rows('baseline_main_cells.csv')+rows('strong_main_cells.csv')
    baseline={(r['graph'],int(r['seed'])):r for r in rows('baseline_e1_unchanged.csv')}
    nav={(r['graph'],r['config'],int(r['seed']),r['regime'],int(r['block']),r['decoder']):r for r in main}
    snav={(r['graph'],r['config'],int(r['seed']),int(r['block']),int(r['k'])):r for r in scopes}
    summary=[];intervals=[];grid={}
    for ds in BUDGET:
        for label,nseeds in [(DES,5),(CDI,3),(OWN,3),(config(ds),5)]:
            val={}
            if nseeds==5:
                for reg in ('closed','expanded','256','1024'):
                    nb=4 if reg in ('closed','expanded') else 1
                    for dec in ('row','dense'):
                        for metric in ('acc','query_f1'):
                            a=np.array([[float(nav[ds,label,s,reg,b,dec][metric]) for b in range(nb)] for s in range(5)])
                            val[reg+'_'+dec+'_'+metric,0]=a
                    q=val[reg+'_dense_query_f1',0]-val[reg+'_row_query_f1',0]
                    if nb==4:val[reg+'_acc',0]=val[reg+'_dense_acc',0];val[reg+'_adv',0]=q
                    else:val['cont_adv_'+reg,0]=q
            for k in ((1,4,16,64) if nseeds==5 else (16,)):
                for metric in SCOPE_METRICS:
                    val[metric,k]=np.array([[float(snav[ds,label,s,b,k][metric]) for b in range(4)] for s in range(nseeds)])
            for (metric,k),a in val.items():
                intervals.append(interval(ds,label,nseeds,k,metric,a.mean(),boot_array(a),a.shape[1]))
            if nseeds==5:
                x=val['cont_adv_256',0];y=val['cont_adv_1024',0]
                with np.errstate(divide='ignore',invalid='ignore'):
                    reduce=1-y.mean()/x.mean();draw=1-boot_array(y)/boot_array(x)
                intervals.append(interval(ds,label,5,0,'rel_reduction',reduce,draw,1))
                for s in range(5):
                    if label==DES:r=baseline[ds,s].copy()
                    else:
                        r={k:'' for k in baseline[ds,s]};r.update(graph=ds,budget='30%',budget_feasible=BUDGET[ds],seed=s)
                        for field in list(r)[4:]:
                            if field=='rel_reduction':r[field]=1-y[s,0]/x[s,0] if x[s,0] else ''
                            else:r[field]=float(val[field,16 if field in SCOPE_METRICS else 0][s].mean())
                    r.update(config=label,lcc_frac=val['lcc_frac',16][s].mean(),indeg_skew=val['indeg_skew',16][s].mean(),hub1_share=val['hub1_share',16][s].mean(),closure_frac=val['closure_frac',16][s].mean())
                    summary.append(r)
            grid[ds,label]=val
        for m,k in (('scope_pool',16),('expanded_adv',0)):
            strong=grid[ds,config(ds)][m,k];base=grid[ds,DES][m,k]
            intervals.append(interval(ds,'paired_strong_minus_DES128',5,k,m,float((strong-base).mean()),boot_array(strong-base),4))
    rowcsv(OUT/'summary.csv',summary);rowcsv(OUT/'intervals.csv',intervals)
    ix={(r['graph'],r['config'],r['metric'],r['k']):r for r in intervals}
    tab=[r'\begin{tabular}{llrrrr}',r'\hline',r'Graph & Candidates / scorer & Edge & Pool [95\% CI] & Fixed & Closure \\',r'\hline']
    def append(ds,label,description):
        stats=[ix[ds,label,m,16] for m in ('scope_edge','scope_pool','scope_fixed','closure_frac')]
        vals=[f"{100*r['mean']:.1f}" if i!=1 else f"{100*r['mean']:.1f} [{100*r['lo95']:.1f}, {100*r['hi95']:.1f}]" for i,r in enumerate(stats)]
        tab.append(' & '.join([SHORT[ds],description]+vals)+r' \\')
    for ds in BUDGET:
        for label,n in [(DES,'CSLS / DES'),(CDI,'CDMEA / DES'),(OWN,'CDMEA / own')]:append(ds,label,n)
    tab.append(r'\hline')
    for ds in BUDGET:append(ds,config(ds),'CSLS / strong DES')
    tab.extend([r'\hline',r'\end{tabular}'])
    (OUT/'table.tex').write_text('\n'.join(tab)+'\n',encoding='utf8')

def interval(ds,label,nseed,k,m,estimate,draw,nb):
    lo,hi,bad=quant(draw)
    return dict(graph=ds,config=label,k=k or '',metric=m,mean=estimate,lo95=lo,hi95=hi,seeds=nseed,blocks=nb,undefined_bootstrap=bad)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        if mode=='merge':merge()
        else:extract(mode)
