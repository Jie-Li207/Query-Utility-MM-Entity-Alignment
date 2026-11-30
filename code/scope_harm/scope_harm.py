import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))

import paths as layout
from pathlib import Path
import sys,json,csv,gzip,io
from fractions import Fraction
CODE=layout.CODE/'strong'
from cases import *
from collections import defaultdict

def extract(ds,setting,s,b,rows,provenance):
    p=findscope(ds,setting,s,b,16); rec=read(p);validate(rec,ds,setting,s,b,16)
    compact=dict()
    with np.load(p.with_suffix('.npz')) as z:
        U=z['U'];gold=z['gold']
        _,g,keys,reference=blockdata(ds,b)
        np.testing.assert_array_equal(g,gold); assert keys==rec['queries']
        with np.load(reference) as ref:np.testing.assert_array_equal(U,ref['U'])
        assert len(np.unique(gold))==len(gold)
        for dec in ('edge','pool'):
            full=z[dec];local=z[dec+'_local_pred'];changed=z[dec+'_local_changed']
            assert (local[~U]==-2).all()
            for qi,u in enumerate(U):
                f=full[u];l=local[qi,u];g=gold[u]
                fvalid=f>=0;lvalid=l>=0
                assert np.unique(f[fvalid]).size==fvalid.sum() and np.unique(l[lvalid]).size==lvalid.sum()
                changed_q=set(f[fvalid])!=set(l[lvalid]);assert changed[qi]==changed_q
                if not len(g):assert not changed_q;continue
                ft=int(np.sum(f==g)); lt=int(np.sum(l==g)); fn=int(fvalid.sum());ln=int(lvalid.sum())
                fden=fn+len(g); lden=ln+len(g);sign=int(lt*fden>ft*lden)-int(lt*fden<ft*lden)
                key=keys[qi]
                rows.append(dict(corpus=ds,setting=setting,k=16,seed=s,block=b,decoder=dec,predicate=qi,family=key['family'],key_json=json.dumps(key['key'],ensure_ascii=False,separators=(',',':')),gold_rows=len(g),full_rows=fn,local_rows=ln,full_correct=ft,local_correct=lt,changed=int(changed_q),full_f1=2*ft/fden,local_f1=2*lt/lden,f1_change_sign=sign))
        provenance.append(dict(corpus=ds,setting=setting,seed=s,block=b,source_json=p.name,json_sha256=sha(p),npz_sha256=sha(p.with_suffix('.npz')),nonempty=int(U.any(1).sum()),empty=int((~U.any(1)).sum())))
def tables(preds):
    cells=defaultdict(list)
    for r in preds:cells[r['corpus'],r['setting'],r['seed'],r['block'],r['decoder']].append(r)
    sm=[];groups=defaultdict(dict)
    def avg(xs):return np.mean(xs) if len(xs) else None
    for (ds,setting,s,b,dec),rs in cells.items():
        changed=[r for r in rs if r['changed']]
        n=len(rs);c=len(changed)
        nw=sum(r['f1_change_sign']<0 for r in changed);ne=sum(r['f1_change_sign']==0 for r in changed);nb=c-nw-ne
        data=dict(nonempty=n,changed=c,worse=nw,equal=ne,better=nb)
        for order in ('full','local'):
            allf=[r[order+'_f1'] for r in rs];cf=[r[order+'_f1'] for r in changed]
            data[order]=float(np.mean(allf));data[order+'_changed_mass']=sum(cf)/n
            sm.append(dict(corpus=ds,setting=setting,seed=s,block=b,decoder=dec,order=order,row_f1_all=data[order],row_f1_changed=avg(cf),
                           frac_worse=nw/c if c else None,frac_equal=ne/c if c else None,frac_better=nb/c if c else None,
                           count_err=None,sum_err=None,mean_err=None,k=16,n_nonempty=n,n_changed=c,n_worse=nw,n_equal=ne,n_better=nb))
        exact=[Fraction(2*int(r['local_correct']),int(r['local_rows'])+int(r['gold_rows']))-
               Fraction(2*int(r['full_correct']),int(r['full_rows'])+int(r['gold_rows'])) for r in rs]
        data['paired_delta']=sum(exact,Fraction())/n
        groups[ds,setting,dec][s,b]=data
    intervals=[];table=[]
    for (ds,setting,dec),d in groups.items():
        S=len(d)//4
        def grid(f):return np.array([[f(d[s,b]) for b in range(4)] for s in range(S)])
        P=grid(lambda v:v['changed']/v['nonempty']); p=P.mean(); pb=boot_array(P)
        vals={}
        with np.errstate(invalid='ignore',divide='ignore'):
            for m in ('all','changed_only','pooled_changed_only','frac_worse','frac_equal','frac_better','balanced_frac_worse','balanced_frac_equal','balanced_frac_better'):
                if m=='pooled_changed_only':
                    A=grid(lambda v:v['changed'])
                    F=grid(lambda v:v['full_changed_mass']*v['nonempty']); L=grid(lambda v:v['local_changed_mass']*v['nonempty'])
                    fv=F.mean()/A.mean();lv=L.mean()/A.mean();mean=lv-fv;dist=boot_array(L-F)/boot_array(A)
                elif m.startswith('frac_'):
                    A=grid(lambda v:v[m[5:]]);D=grid(lambda v:v['changed']);mean=A.sum()/D.sum();dist=boot_array(A)/boot_array(D);fv=lv=None
                elif m in ('all','changed_only'):
                    suffix='' if m=='all' else '_changed_mass'
                    F=grid(lambda v:v['full'+suffix]);L=grid(lambda v:v['local'+suffix])
                    denom=1 if m=='all' else p;bootden=1 if m=='all' else pb
                    fv=F.mean()/denom;lv=L.mean()/denom;mean=(L-F).mean()/denom;dist=boot_array(L-F)/bootden
                    if m=='all':
                        mean=float(sum((v['paired_delta'] for v in d.values()),Fraction())/len(d))
                        dist=boot_array(grid(lambda v:float(v['paired_delta'])))
                else:
                    A=grid(lambda v:v[m.removeprefix('balanced_frac_')]/v['nonempty']);mean=A.mean()/p;dist=boot_array(A)/pb;fv=lv=None
                lo,hi,undefined=quant(dist)
                rec=dict(corpus=ds,setting=setting,decoder=dec,k=16,metric=m,mean=mean,lo95=lo,hi95=hi,full=fv,local=lv,seeds=S,blocks=4,nonempty=sum(v['nonempty'] for v in d.values()),changed=sum(v['changed'] for v in d.values()),undefined_draws=undefined,n_worse=sum(v['worse'] for v in d.values()),n_equal=sum(v['equal'] for v in d.values()),n_better=sum(v['better'] for v in d.values()))
                vals[m]=rec;intervals.append(rec)
        a=vals['all']; label={'DES128_CSLS10':'DES-128','CDMEA200_CDI_DES128':'CDMEA/DES'}.get(setting,'Strong')
        worse=vals['frac_worse']['mean'];worse_display=f"{100*worse:.1f}" if np.isfinite(worse) else '--'
        table.append([SHORT[ds],label,dec.title(),f"{100*a['full']:.2f}",f"{100*a['local']:.2f}",f"{100*a['mean']:+.2f} [{100*a['lo95']:+.2f}, {100*a['hi95']:+.2f}]",worse_display])
    for r in intervals:
        for key in ('mean','lo95','hi95','full','local'):
            if r[key] is not None and not np.isfinite(r[key]):r[key]=None
    rowcsv(E12/'summary.csv',sm);rowcsv(E12/'intervals.csv',intervals)
    tab=[r'\begin{tabular}{lllrrrr}',r'\hline',r'Graph & Scorer & Decoder & Full & Local & $\Delta$ [95\% CI] & Worse (\%) \\',r'\hline']
    tab.extend(' & '.join(x)+r' \\' for x in table);tab.extend([r'\hline',r'\end{tabular}'])
    (E12/'table.tex').write_text('\n'.join(tab)+'\n',encoding='utf8')

def process(mode):
    dest=E12/'raw';preds=[];sources=[]
    for ds in BUDGET:
        for setting in ((DES,CDI) if mode=='baseline' else (config(ds),)):
            for s in range(3 if setting==CDI else 5):
                for b in range(4):extract(ds,setting,s,b,preds,sources)
    with gzip.open(dest/(mode+'_predicates.csv.gz'),'wt',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(preds[0]));w.writeheader();w.writerows(preds)
    rowcsv(dest/(mode+'_sources.csv'),sources)
def merge():
    preds=[]
    for name in ('baseline','strong'):
        with gzip.open(E12/f'raw/{name}_predicates.csv.gz','rt',encoding='utf8') as f:
            for r in csv.DictReader(f):
                for k in ('seed','block','changed','f1_change_sign'):r[k]=int(r[k])
                for k in ('full_f1','local_f1'):r[k]=float(r[k])
                preds.append(r)
    tables(preds)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        if mode=='merge':merge()
        else:process(mode)
