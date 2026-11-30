"""Replay sealed workloads or evaluate newly trained scorers with the original decoding operators."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))
import paths as _project_paths

from paths import directory
from ladder_train import R,W,OUT,read,put,tag,prefix,plan
import argparse,time,json,hashlib,gc
import numpy as np
import query_scope as scope
from confirmatory_eval import assignment,metrics
from export_frozen import jobs
from threadpoolctl import threadpool_limits


def basic(p,g,U):
    return dict(acc=float(np.mean(p==g)),query_f1=scope.f1([scope.counts(p[u],g[u]) for u in U]),
                TP_FP_FN=np.sum([scope.counts(p[u],g[u]) for u in U],axis=0).tolist())


def original(ds,seed,folder):
    stem=f'{folder}__{tag(ds)}_block{seed}'
    ck=read(R/'frozen_v27'/(stem+'_audit.json'))
    assert hashlib.sha256((R/folder/(f'{tag(ds)}_block{seed}_epoch50.pt')).read_bytes()).hexdigest()==ck['checkpoint_sha256']
    results=dict(dataset=ds,labels=128,seed=seed,checkpoint_sha256=ck['checkpoint_sha256'],origin='sealed original per-run outputs',main=[],continuation=[],scope=[])
    for blk in range(4):
        for regime in ('closed','expanded'):
            f=R/'confirmatory_v27/results'/f'{stem}_initial_test{blk}_{regime}_depth2.json'
            for row in read(f)['rows']:
                if row['decoder'] in ('row','dense') and row['query_set']=='coarse':
                    results['main'].append(dict(block=blk,regime=regime,decoder=row['decoder'],acc=row['entity_accuracy'],query_f1=row['micro_f1'],
                                                TP_FP_FN=[row[k] for k in ('TP','FP','FN')],source=f.name))
        if ds!='DBP15K/fr_en':
            f=R/'revision_v53'/f'{tag(ds)}_seed{seed}_block{blk}_csls10_k16.json'
            rec=read(f)
            s={k:rec['plans'][v]['changed_fraction'] for k,v in [('scope_edge','edge_local'),('scope_pool','pool_local'),('scope_fixed','pool_fixed')]}
            results['scope'].append(dict(block=blk,**s,pool_f1_delta=rec['plans']['pool_local']['delta_f1'],
                                          pool_edge_f1_diff=rec['global_metrics']['pool']['query_f1']-rec['global_metrics']['edge']['query_f1'],source=f.name))
    f=R/'candidate_v29'/(stem+'_initial_results.json')
    for row in read(f):
        if row['targets'] in (256,1024) and row['score']=='depth2' and row['query_set']=='coarse' and row['decoder'] in ('row','dense'):
            results['continuation'].append(dict(targets=row['targets'],decoder=row['decoder'],acc=row['entity_accuracy'],query_f1=row['micro_f1'],
                                                TP_FP_FN=[row[k] for k in ('TP','FP','FN')],source=f.name))
    return results


def score(e,L,G):
    return sum(x[L]@x[G].T for x in e)/3


def new(ds,seed,n):
    stem=prefix(ds,n,seed);tick=time.perf_counter()
    paths=[W/'emb'/f'{stem}_d{i}.npy' for i in range(3)]
    e=[np.load(p,mmap_mode='r') for p in paths]
    audit=read(OUT/'raw'/(stem+'_train.json'));assert audit['complete']
    m=read(R/'confirmatory_v27'/(tag(ds)+'_identities.json'))
    results=dict(dataset=ds,labels=n,seed=seed,checkpoint_sha256=audit['checkpoint_sha256'],origin='new epoch-50 scorer',main=[],continuation=[],scope=[])
    for blk in range(4):
        for regime in ('closed','expanded'):
            with np.load(R/'confirmatory_v27'/f'{tag(ds)}_block{blk}_{regime}_workload.npz') as w:
                s=score(e,w['left'],w['right'])
                for decoder,p in [('row',s.argmax(1)),('dense',assignment(s))]:
                    results['main'].append(dict(block=blk,regime=regime,decoder=decoder,**basic(p,w['gold'],w['coarse_U']),mapping=p.tolist()))
    cont=read(R/'candidate_v29'/(tag(ds)+'_manifest.json'))
    assert cont['parent_seal_sha256']==m['original_sealed_list_sha256']
    with np.load(R/'candidate_v29'/(tag(ds)+'_workload.npz')) as w:
        for size in (256,1024):
            right=np.asarray(cont['nested_target_order'][:size])
            order=np.random.default_rng(29002+size).permutation(size);g=np.argsort(order)[:256]
            s=score(e,cont['sources'],right)[:,order]
            for decoder,p in [('row',s.argmax(1)),('dense',assignment(s))]:
                results['continuation'].append(dict(targets=size,decoder=decoder,**basic(p,g,w['coarse_U']),mapping=p.tolist()))
    if ds!='DBP15K/fr_en':
        from desalign_baseline import BASE
        fullleft=np.asarray([int(z.split(b'\t',1)[0]) for z in (BASE/ds/'ent_ids_1').read_bytes().splitlines() if z])
        gallery=np.asarray(m['gallery'])
        den=scope.density(e[0],fullleft,gallery,W/'prepare'/(stem+'_density.npy'))
        for blk in range(4):
            sm=read(R/'revision_v53'/f'{tag(ds)}_block{blk}_manifest.json')
            assert sm['targets']==m['gallery']
            left=sm['sources'];g=np.asarray(sm['gold'])
            with np.load(R/'revision_v53'/f'{tag(ds)}_seed0_block{blk}_csls10_k16.npz') as w:
                U=w['U'];np.testing.assert_array_equal(w['gold'],g)
            b=e[0][left]@e[0][gallery].T;s=(b+e[1][left]@e[1][gallery].T+e[2][left]@e[2][gallery].T)/3
            C=scope.top(2*b-den,16);union=np.unique(C);pe,_=scope.edge(s,C);pp=scope.pool(s,union)
            case=dict(block=blk,candidate_sha256=hashlib.sha256(C.tobytes()).hexdigest(),
                      edge=pe.tolist(),pool=pp.tolist(),predicates=int(len(U)),nonempty=int(U.any(1).sum()),query_counts=[])
            for u in U:
                ix=np.flatnonzero(u)
                if not len(ix):continue
                el=scope.edge(s[ix],C[ix])[0];pl=scope.pool(s[ix],np.unique(C[ix]));fixed=scope.pool(s[ix],union)
                curr=dict(edge_changed=scope.answer(el)!=scope.answer(pe[ix]),pool_changed=scope.answer(pl)!=scope.answer(pp[ix]),
                          fixed_changed=scope.answer(fixed)!=scope.answer(pp[ix]),edge_full=scope.counts(pe[ix],g[ix]),
                          pool_local=scope.counts(pl,g[ix]),pool_full=scope.counts(pp[ix],g[ix]))
                case['query_counts'].append(curr)
            rows=case['query_counts']
            for name in ('edge','pool','fixed'):
                case['scope_'+name]=float(np.mean([r[name+'_changed'] for r in rows]))
            Q=lambda key:scope.f1([r[key] for r in rows])
            case['pool_f1_delta']=Q('pool_local')-Q('pool_full')
            case['pool_edge_f1_diff']=Q('pool_full')-Q('edge_full')
            results['scope'].append(case)
    results['wall_s']=time.perf_counter()-tick
    return results


def evaluate(ds,s,n):
    dest=OUT/'raw'/(prefix(ds,n,s)+'_eval.json')
    if dest.exists():return
    old=next((folder for d,i,folder in jobs() if (d,i,n)==(ds,s,128)),None)
    results=original(ds,s,old) if old else new(ds,s,n)
    assert len(results['main'])==16 and len(results['continuation'])==4
    assert len(results['scope'])==(0 if ds=='DBP15K/fr_en' else 4)
    put(dest,results)
    # Keep E5 seeds, model states and all durable outcomes. Remove recomputable
    # embeddings only for a newly trained >128 model after its evaluation committed.
    if n>128:
        gc.collect()
        for i in range(3):
            path=(W/'emb'/f'{prefix(ds,n,s)}_d{i}.npy').resolve()
            assert path.parent==(W/'emb').resolve() and path.name.startswith(prefix(ds,n,s)+'_d')
            path.unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    with threadpool_limits(2):
        work=[(d,s,128) for d,s,_ in jobs()]
        for d,s,n in work:evaluate(d,s,n)
        while True:
            for file in sorted((OUT/'raw').glob('*_train.json')):
                info=read(file)
                if info.get('complete'):
                    evaluate(info['dataset'],info['seed_index'],info['labels'])
            if not args.watch:break
            if directory('EA_LADDER_DONE',W/'required_finished').exists():break
            time.sleep(5)

