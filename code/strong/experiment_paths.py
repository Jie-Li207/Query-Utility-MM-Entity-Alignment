from pathlib import Path
import os,json,hashlib
R=Path(os.environ.get("CANDIDATE_ORIGINAL",str(Path(__file__).resolve().parents[1]/'lib')))
R1=Path(os.environ.get("CANDIDATE_ROUND1",str(Path(__file__).resolve().parents[1]/'work'/'round1'/'outputs'/'results')))
W=Path(os.environ.get("CANDIDATE_R2_SCRATCH",str(Path(__file__).resolve().parents[1]/'work'/'round2'/'strong')))
OUT=Path(__file__).resolve().parents[1]
E12=OUT.parents[1]/"E12_scope_harm/graph"
NAMES=Path(os.environ.get("CANDIDATE_NAME_INPUTS",str(Path(__file__).resolve().parents[1]/'work'/'name_inputs')))
BUDGET={"FBDB15K/norm":3854,"FBYG15K/norm":3360,"DBP15K/zh_en":4500,"DBP15K/fr_en":1688}
def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def put(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2),encoding="utf-8")
    tmp.replace(p)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def tag(ds):return ds.replace("/","_")
def config(ds):return "names_unmasked_30pct" if ds.startswith("DBP") else "unmasked_30pct"
def stage(ds,seed):return f"{tag(ds)}_n{BUDGET[ds]}_seed{seed}"
def blockdata(ds,b):
    if ds.endswith("fr_en"):
        raw=R1/"E7_fr_scope/raw";m=read(raw/f"block{b}_manifest.json")
        return m["source_ids"],m["gold"],m["queries"],raw/f"{tag(ds)}_seed0_block{b}_csls10_k16.npz"
    raw=R/"revision_v53"; m=read(raw/f"{tag(ds)}_block{b}_manifest.json")
    return m["sources"],m["gold"],m["query_keys"],raw/f"{tag(ds)}_seed0_block{b}_csls10_k16.npz"
def seal(ds):
    import numpy as np
    manifest=R/"confirmatory_v27"/(tag(ds)+"_identities.json")
    m=read(manifest)
    p=R1/"E1_label_ladder/raw"/(tag(ds)+"_budget_plan.json")
    plan=read(p)
    assert m['sealed_hash_verified'] and sha(manifest)==plan['manifest_sha256']
    assert plan['parent_seal']==m['original_sealed_list_sha256'] and plan['actual'][-1]==BUDGET[ds]
    excluded=set(range(2368))
    offset={"FBDB15K/norm":8192,"FBYG15K/norm":8192,"DBP15K/zh_en":4096}.get(ds)
    if offset: excluded.update(range(offset,offset+1024))
    assert m['train']+m['dev']+[row for i,row in enumerate(m['test']) if i not in excluded]==plan['ordered_eligible_pairs']
    selected=plan['ordered_eligible_pairs'][:BUDGET[ds]]
    forbidden={i for j in excluded for i in m['test'][j]}
    assert not set(np.asarray(selected).ravel()) & forbidden
    for b in range(4):
        L,g,_,npz=blockdata(ds,b)
        assert L==[r[0] for r in m['test'][(offset or 0)+(256 if offset else 192)*b:(offset or 0)+(256 if offset else 192)*(b+1)]]
        assert list(np.asarray(m['gallery'])[g])==[r[1] for r in m['test'][(offset or 0)+(256 if offset else 192)*b:(offset or 0)+(256 if offset else 192)*(b+1)]]
        with np.load(npz) as z:assert np.array_equal(z['gold'],g) and z['U'].shape[1]==len(L)
    for b in range(4):
        for regime in ('closed','expanded'):
            with np.load(R/'confirmatory_v27'/f'{tag(ds)}_block{b}_{regime}_workload.npz') as z:
                pairs=m['test'][b*512:(b+1)*512]
                assert z['left'].tolist()==[r[0] for r in pairs]
                assert z['right'][z['gold']].tolist()==[r[1] for r in pairs]
                assert z['coarse_V'].all()
                if regime=='expanded': assert z['right'].tolist()==m['gallery']
                else:assert len(z['right'])==512
    cont=read(R/'candidate_v29'/(tag(ds)+'_manifest.json'))
    assert cont['parent_seal_sha256']==m['original_sealed_list_sha256']
    assert cont['disjoint_v27'] and cont['sources']==[r[0] for r in m['test'][2048:2304]]
    assert cont['gold_targets']==[r[1] for r in m['test'][2048:2304]]==cont['nested_target_order'][:256]
    assert sorted(cont['nested_target_order'])==sorted(m['gallery'])
    with np.load(R/'candidate_v29'/(tag(ds)+'_workload.npz')) as z:
        assert z['left'].tolist()==cont['sources'] and z['right'].tolist()==cont['nested_target_order'] and z['coarse_V'].all()
    return dict(graph=ds,budget=BUDGET[ds],manifest_sha256=sha(manifest),budget_plan_sha256=sha(p),parent_seal=plan['parent_seal'],
                train_pair_sha256=hashlib.sha256(np.array(selected,dtype='<i8').tobytes()).hexdigest(),excluded_positions=len(excluded),sources_checked=True,main_gold_checked=True,continuation_gold_and_nesting_checked=True)
if __name__=="__main__":put(OUT/"raw/graph_seals.json",[seal(ds) for ds in BUDGET])
