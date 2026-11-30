"""Recompute the product-catalog scope and support audit from the Leipzig archives.

Place the two ZIPs in --data or allow the program to download them. All files in
--out are derived from the two verified source archives. No checkpoints required.
"""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))

import paths as layout
import argparse
import collections
import csv
import hashlib
import io
import itertools
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

ARCHIVES = {
    'Abt-Buy': ('Abt.csv', 'Buy.csv', layout.reference('abt_archive')),
    'Amazon-GoogleProducts': ('Amazon.csv', 'GoogleProducts.csv', layout.reference('amazon_archive'))
}
BINS = [0, .01, .025, .05, .1, .25, .5, 1.]
SCALE = 10**6


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(archive, name):
    data = archive.read(name)
    try:
        text = data.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = data.decode('latin1')
    return list(csv.DictReader(io.StringIO(text)))


def load(name, folder):
    af, bf, checksum = ARCHIVES[name]
    path = folder / (name + '.zip')
    if not path.exists():
        urllib.request.urlretrieve('https://dbs.uni-leipzig.de/files/datasets/' + name + '.zip', path)
    assert digest(path.read_bytes()) == checksum
    with zipfile.ZipFile(path) as z:
        a, b = rows(z, af), rows(z, bf)
        matches = rows(z, next(p for p in z.namelist() if p.endswith('perfectMapping.csv')))
    l, r = [{v['id']: i for i, v in enumerate(t)} for t in (a, b)]
    ka, kb = list(matches[0])[:2]
    pairs = [(l[m[ka]], r[m[kb]]) for m in matches]
    left_counts, right_counts = map(collections.Counter, zip(*pairs))
    eligible = [(i, j) for i, j in pairs if left_counts[i] == right_counts[j] == 1]
    eligible.sort(key=lambda p: digest((name+'|'+a[p[0]]['id']+'|'+b[p[1]]['id']).encode()))
    return a, b, np.array(eligible[:768])


def score(a, b, train):
    texts = [' '.join(z.get(k, '') for k in ('name', 'title', 'description', 'manufacturer')) for z in a + b]
    x = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2, max_features=50000,
                        dtype=np.float32).fit_transform(texts)
    rep = normalize(TruncatedSVD(n_components=128, random_state=35001).fit_transform(x))
    left, right = rep[:len(a)], rep[len(a):]
    aa, bb = left[train[:, 0]], right[train[:, 1]]
    w = np.linalg.solve(aa.T @ aa + np.eye(128), aa.T @ bb)
    return x, normalize(left @ w), right


def predicates(a, left):
    pred = collections.defaultdict(set)
    prices = []
    for i, row in enumerate(a):
        title = row.get('name', '') + ' ' + row.get('title', '')
        for token in set(re.findall('[a-z]{3,}', title.lower())):
            pred['token', token].add(i)
        maker = row.get('manufacturer', '').strip().lower()
        if maker:
            pred['manufacturer', maker].add(i)
        try:
            price = float(re.sub('[,$]', '', row.get('price', '')))
            if np.isfinite(price) and price > 0:
                prices.append((i, price))
        except ValueError:
            pass
    if prices:
        for q in np.arange(.1, 1., .1):
            threshold = float(np.quantile([x[1] for x in prices], q))
            pred['price_le', threshold] = {i for i, val in prices if val <= threshold}
    masks, seen, counts = [], collections.defaultdict(set), collections.Counter()
    for key in sorted(pred, key=lambda k: digest(json.dumps(k).encode())):
        u = np.array([int(i) in pred[key] for i in left])
        if not u.any() or u.tobytes() in seen[key[0]]:
            continue
        seen[key[0]].add(u.tobytes())
        group = key[0], int(np.searchsorted(BINS, u.mean(), side='left') - 1)
        if counts[group] < 8:
            counts[group] += 1
            masks.append(u)
    return np.array(masks)


def inputs(x, la, rb, nleft, left, gallery, truth, withheld):
    # The split is SHA-256 ordered. Prefix removal makes the three levels nested.
    valid = np.ones(len(gallery), bool)
    valid[np.searchsorted(gallery, truth[:withheld])] = False
    rid = gallery[valid]
    gold = np.searchsorted(rid, truth)
    gold[:withheld] = -1
    lexical = (x[left] @ x[nleft + rid].T).toarray()
    cand = np.argsort(-lexical, axis=1, kind='stable')[:, :16]
    scores = la[left] @ rb[rid].T
    edge = np.zeros(scores.shape, bool)
    np.put_along_axis(edge, cand, True, axis=1)
    degrees = edge.sum(axis=0)
    return rid, gold, scores, edge, degrees


def support(scores, edge, degrees, gamma, delta, cap):
    best = np.where(edge, scores, -np.inf).max(axis=1)
    return edge | ((degrees > 0) & (degrees <= cap) & (scores >= gamma) & (scores >= best[:, None] + delta))


def decode(scores, mask, tau):
    n, m = scores.shape
    quantized = np.rint((scores - tau) * SCALE).astype(np.int64)
    # Only strictly positive edges enter the matching; each row owns a zero-valued dummy.
    candidate = np.where(mask & (quantized > 0), quantized, -10**12)
    dummies = np.full((n, n), -10**12, dtype=np.int64)
    np.fill_diagonal(dummies, 0)
    _, p = linear_sum_assignment(np.column_stack([candidate, dummies]), maximize=True)
    return np.where(p < m, p, -1), quantized


def evaluate(p, gold, u):
    correct = (p >= 0) & (p == gold)
    tp = fns = fps = 0
    for mask in u:
        a, b = set(p[mask]) - {-1}, set(gold[mask]) - {-1}
        tp += len(a & b)
        fps += len(a - b)
        fns += len(b - a)
    return dict(link_f1=2*int(correct.sum())/int((gold>=0).sum()+(p>=0).sum()),
                set_f1=2*tp/(2*tp+fns+fps), linked=int((p>=0).sum()),
                dangling_rejected=int(((p < 0) & (gold < 0)).sum()),
                correct_links=int(correct.sum()))


def local_certificate(weights, mask, p):
    """Find prices in the relative interior of the optimal dual face.

    A directed arc (a,b,c) encodes v[b] >= v[a]+c. First compute feasible
    integer potentials. Then use ranks in the DAG of tight components to
    make each inequality strict whenever this optimal dual face permits it.
    """
    n, m = weights.shape
    root = m
    i, j = np.where(mask & (weights > 0))
    alt = j != p[i]
    i, j = i[alt], j[alt]
    matched = p >= 0
    used = np.zeros(m, bool)
    used[p[matched]] = True
    base = np.zeros(n, dtype=np.int64)
    base[matched] = weights[np.flatnonzero(matched), p[matched]]
    # root->column enforces nonnegativity; unused->root enforces zero.
    # A matched column->root enforces nonnegative assigned row utility.
    src = np.r_[np.where(matched[i], p[i], root), np.full(m,root),
                np.flatnonzero(~used), p[matched]]
    dest = np.r_[j, np.arange(m), np.full((~used).sum(),root), np.full(matched.sum(),root)]
    delta = np.r_[weights[i,j]-base[i], np.zeros(m+(~used).sum(),int), -base[matched]]
    val = np.zeros(m+1,dtype=np.int64)
    for _ in range(m+2):
        old = val.copy()
        np.maximum.at(val, dest, old[src]+delta)
        if np.array_equal(val,old):
            break
    else:
        raise RuntimeError('a strictly positive cycle contradicts optimality')
    val -= val[root]
    tight = val[dest] == val[src]+delta
    graph = csr_matrix((np.ones(int(tight.sum())),(src[tight],dest[tight])),shape=(m+1,m+1))
    count, labels = connected_components(graph, directed=True, connection='strong')
    dag = [set() for _ in range(count)]
    indegree = np.zeros(count,int)
    for a,b in zip(labels[src[tight]],labels[dest[tight]]):
        if a != b and b not in dag[a]:
            dag[a].add(b)
            indegree[b] += 1
    queue = collections.deque(np.flatnonzero(indegree==0))
    rank = np.zeros(count,int)
    while queue:
        a = queue.popleft()
        for b in dag[a]:
            rank[b] = max(rank[b],rank[a]+1)
            indegree[b] -= 1
            if indegree[b] == 0:
                queue.append(b)
    assert not indegree.any()
    scale = m+2
    potentials = val*scale+rank[labels]-rank[labels[root]]
    v = potentials[:m]
    u = np.where(matched, base*scale-v[p], 0)
    assert potentials[root] == 0 and (potentials[dest]>=potentials[src]+scale*delta).all()
    assert (u>=0).all() and (v>=0).all() and (v[~used]==0).all()
    assert u.sum()+v.sum() == base.sum()*scale
    near = np.zeros(n, int)
    np.add.at(near, i, (u[i]+v[j] == weights[i,j]*scale).astype(int))
    tied = (near > 0) | (matched & (u==0))
    return v, tied, not tied.any()


def online_query(weights, cand, prices, tie_winner, subset):
    output = []
    for i in subset:
        if int(i) in tie_winner:
            output.append(tie_winner[int(i)])
            continue
        ids = cand[i]
        ids = ids[weights[i, ids] > 0]
        net = weights[i, ids] * (weights.shape[1]+2) - prices[ids]
        output.append(int(ids[np.argmax(net)]) if len(net) and net.max() > 0 else -1)
    return np.array(output, dtype=int)


def experiment(name, data, out):
    a, b, pairs = load(name, data)
    train, dev, test = pairs[:128], pairs[128:256], pairs[256:768]
    assert len(test) == 512
    x, la, rb = score(a, b, train)
    def make_inputs(part, gallery, alpha):
        return inputs(x, la, rb, len(a), part[:,0], gallery, part[:,1], round(len(part)*alpha))
    levels = (0., .2, .4)
    dev_targets = np.setdiff1d(np.arange(len(b)), train[:,1])
    dev_sets = [make_inputs(dev, dev_targets, alpha) for alpha in levels]
    dev_u = predicates(a, dev[:, 0])
    # Calibrate rejection on Edge first so every decoder shares the same threshold.
    tau_scores = []
    for tau in (0., .15, .30, .45, .60, .75):
        fs = [evaluate(decode(s,e,tau)[0], g, dev_u)['link_f1'] for _, g,s,e,_ in dev_sets]
        tau_scores.append(np.mean(fs))
    tau = (0., .15, .30, .45, .60, .75)[int(np.argmax(tau_scores))]
    # Equal dev F1 prefers fewer new edges, then the first grid entry.
    gate_trials = []
    for gamma, delta, cap in itertools.product((.25,.50,.75), (0.,.05,.15), (2,8,32)):
        fs, added = [], 0
        for _, g, s, e, deg in dev_sets:
            mask = support(s, e, deg, gamma, delta, cap)
            added += int(mask.sum()-e.sum())
            fs.append(evaluate(decode(s,mask,tau)[0],g,dev_u)['link_f1'])
        gate_trials.append((np.mean(fs), -added, gamma, delta, cap))
    _, _, gamma, delta, cap = max(gate_trials, key=lambda z: z[:2])
    log = dict(tau=tau, gamma=gamma, delta=delta, cap=cap, conditions=[])
    gallery = np.setdiff1d(np.arange(len(b)), pairs[:256,1])
    for block, part in enumerate(np.array_split(test, 2)):
        left = part[:, 0]
        u = predicates(a, left)
        for alpha in levels:
            right,g,s,e,d = make_inputs(part,gallery,alpha)
            gated = support(s,e,d,gamma,delta,cap)
            maps = {}
            for label, mask in [('edge',e), ('pool',np.broadcast_to(d>0,e.shape)), ('gated',gated)]:
                p,w = decode(s,mask,tau)
                maps[label] = p
                record = dict(block=block, alpha=alpha, method=label, queries=len(u),
                              admitted=int(mask.sum()-e.sum()), graph_edges=int(e.sum()),
                              dangling=int((g<0).sum()), **evaluate(p,g,u))
                if label == 'edge':
                    prices,tied,margin = local_certificate(w,mask,p)
                    tie_winner = {int(i): int(p[i]) for i in np.flatnonzero(tied)}
                    cand = [np.flatnonzero(m) for m in mask]
                    pairs_checked = 0
                    assert np.array_equal(online_query(w,cand,prices,tie_winner,np.arange(len(p))),p)
                    for subset in u:
                        rows_to_check = np.flatnonzero(subset)
                        actual = online_query(w,cand,prices,tie_winner,rows_to_check)
                        assert np.array_equal(actual,p[rows_to_check])
                        pairs_checked += len(actual)
                    record.update(strict=bool(margin), exceptions=int(tied.sum()),
                                  query_row_checks=int(pairs_checked))
                log['conditions'].append(record)
            suffix = '' if alpha == 0. else '_removed'+str(round(100*alpha))
            np.savez_compressed(out/(name+f'_block{block}'+suffix+'.npz'),left=left,right=right,
                                gold=g,U=u,**maps)
            print(name, block, alpha, {k: round(evaluate(v,g,u)['set_f1'],4) for k,v in maps.items()}, flush=True)
    (out/(name+'_results.json')).write_text(json.dumps(log, indent=2), encoding='utf8')
    return log


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=layout.WORK/'catalog/data')
    parser.add_argument('--out', type=Path, default=layout.stage('catalog_reference'))
    args=parser.parse_args()
    args.data.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    print('numpy',np.__version__,'scipy',scipy.__version__,'sklearn',sklearn.__version__,flush=True)
    with threadpool_limits(2):
        for name in ARCHIVES:
            experiment(name,args.data,args.out)
