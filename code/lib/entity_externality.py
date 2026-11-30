"""Development-only premise test. Oracle outcomes are diagnostic, never selectors."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import sys,json,hashlib,time,collections
from pathlib import Path
from paths import SOURCE, protocol as protocol_path
R=SOURCE
import h5py,numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
threadpool_limits(2)
D=R/'public_data/mmkb';O=R/'entity_v5';O.mkdir(parents=True,exist_ok=True)
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def digest(x):return hashlib.sha256(x).hexdigest()
def load():
 idx={};data={};hashes={};hc=collections.Counter()
 for side in ['FB15K','DB15K']:
  idx[side]={a:b.decode('ascii') for a,b in (s.split(b'\t') for s in (D/f'{side}_ImageIndex.txt').read_bytes().splitlines() if s)}
  with h5py.File(D/f'{side}_visual.h5','r') as f:data[side]={k:np.asarray(f[k]).ravel() for k in f}
  hashes[side]={k:digest(v.tobytes()) for k,v in data[side].items()};hc.update(hashes[side].values())
 pairs=[(p[0],p[2]) for p in (s.split() for s in (D/'sameAs.txt').read_bytes().splitlines()) if len(p)>=4]
 fc=collections.Counter(a for a,b in pairs);dc=collections.Counter(b for a,b in pairs)
 pairs=[(a,b) for a,b in pairs if fc[a]==dc[b]==1 and a in idx['FB15K'] and b in idx['DB15K'] and hc[hashes['FB15K'][idx['FB15K'][a]]]==1 and hc[hashes['DB15K'][idx['DB15K'][b]]]==1]
 pairs.sort(key=lambda p:digest(b' '.join(p)))
 return idx,data,pairs
def assign(s):return linear_sum_assignment(s,maximize=True)[1]
def answers(p,U):
 # Correct set semantics even for non-injective diagnostic mappings.
 out=np.zeros((len(U),len(p)),dtype=bool)
 for q,u in enumerate(U):out[q,np.unique(p[u])]=True
 return out
def loss(p,U,G):return float(np.count_nonzero(answers(p,U)!=G)/(2*G.sum()))
def main():
 start=time.perf_counter();idx,data,pairs=load()
 triples=[tuple(s.split()[:3]) for s in (D/'FB15K_EntityTriples.txt').read_bytes().splitlines() if len(s.split())>=3]
 nodes=sorted(set(idx['FB15K'])|{a for a,r,b in triples}|{b for a,r,b in triples});ni={v:i for i,v in enumerate(nodes)}
 rows=[];cols=[];pred=collections.defaultdict(set)
 for a,r,b in triples:rows.extend([ni[a],ni[b]]);cols.extend([ni[b],ni[a]]);pred[r].add(a)
 A=csr_matrix((np.ones(len(rows),np.float32),(rows,cols)),shape=(len(nodes),len(nodes)));A.sum_duplicates();A.data[:]=1
 X=np.zeros((len(nodes),4096),np.float32)
 for a,k in idx['FB15K'].items():X[ni[a]]=norm(data['FB15K'][k][None])[0]
 present=np.linalg.norm(X,axis=1)>0
 manifests=[];summaries=[]
 for block,seed in enumerate([26101,26102,26103]):
  rng=np.random.default_rng(seed);pp=pairs[128+512*block:128+512*(block+1)];n=len(pp);assert n==512
  source=[a for a,b in pp];target=[b for a,b in pp];order=rng.permutation(n);target=[target[j] for j in order];gold=np.argsort(order)
  si=np.array([ni[a] for a in source]);Y=norm(np.stack([data['DB15K'][idx['DB15K'][b]] for b in target]))
  observed=present & (rng.random(len(nodes))>=.5)
  XV=X*observed[:,None];den=np.asarray(A@observed.astype(np.float32)).ravel()
  propagated=A@XV;propagated/=np.maximum(den[:,None],1)
  fallback=den==0;twoden=np.asarray(A@(den>0).astype(np.float32)).ravel();two=A@propagated;two/=np.maximum(twoden[:,None],1)
  propagated[fallback]=two[fallback];imputed=norm(propagated)
  baseline=np.where(observed[si,None],X[si],imputed[si]);S=baseline@Y.T;trueS=X[si]@Y.T
  U=[];queryids=[]
  for r,ent in sorted(pred.items(),key=lambda x:(-sum(a in x[1] for a in source),x[0])):
   u=np.array([a in ent for a in source]);
   if .05*n<=u.sum()<=.5*n:U.append(u);queryids.append(r.decode('ascii')); 
   if len(U)==8:break
  U=np.stack(U);G=answers(gold,U);p=assign(S);base_loss=loss(p,U,G);full=assign(trueS)
  hidden=np.flatnonzero(~observed[si]);records=[]
  for i in hidden:
   t=time.perf_counter();ss=S.copy();ss[i]=trueS[i];pnew=assign(ss);dt=time.perf_counter()-t
   hybrid=p.copy();hybrid[i]=pnew[i]
   newloss=loss(pnew,U,G);direct=loss(hybrid,U,G)
   changed=np.flatnonzero(pnew!=p)
   records.append(dict(row=int(i),gain=base_loss-newloss,direct_gain=base_loss-direct,indirect_gain=direct-newloss,changed=int(len(changed)),other_changed=int(np.count_nonzero(changed!=i)),query_active=bool(U[:,i].any()),assignment_s=dt,acquired_correct_before=bool(p[i]==gold[i]),acquired_correct_after=bool(pnew[i]==gold[i])))
  positive=sum(max(0,r['gain']) for r in records);indirect=sum(max(0,r['indirect_gain']) for r in records if r['gain']>0)
  out=dict(block=block,seed=seed,n=n,hidden=len(hidden),query_answers=int(G.sum()),base_query_loss=base_loss,full_visual_query_loss=loss(full,U,G),base_hits=float(np.mean(p==gold)),full_visual_hits=float(np.mean(full==gold)),row_independent_hits=float(np.mean(S.argmax(1)==gold)),externality_fraction=float(np.mean([r['other_changed']>0 for r in records])),positive_reveals=sum(r['gain']>1e-10 for r in records),harmful_reveals=sum(r['gain'] < -1e-10 for r in records),positive_gain_mass=positive,positive_indirect_mass=indirect,indirect_positive_ratio=indirect/max(positive,1e-12),best_single_gain=max(r['gain'] for r in records),assignment_median_s=float(np.median([r['assignment_s'] for r in records])))
  summaries.append(out);(O/f'block{block}_reveals.json').write_text(json.dumps(records,indent=2));print(json.dumps(out),flush=True)
  manifests.append(dict(block=block,seed=seed,sources=[a.decode('latin1') for a in source],targets=[b.decode('latin1') for b in target],gold=gold.tolist(),hidden=hidden.tolist(),queries=queryids,observed_node_mask_sha256=digest(observed.tobytes())))
 (O/'manifest.json').write_text(json.dumps(dict(protocol_sha256=digest(protocol_path('protocol_entity_development.json').read_bytes()),script_sha256=digest(Path(__file__).read_bytes()),eligible_pairs=len(pairs),blocks=manifests,sealed_identity_hashes=[digest(a+b) for a,b in pairs[1664:]],elapsed_s=time.perf_counter()-start),indent=2))
 (O/'summary.json').write_text(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
