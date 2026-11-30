"""Compute the graph price certificate and held-out price runs from frozen inputs."""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))

import paths as layout
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
from threadpoolctl import threadpool_limits
from catalog_audit import local_certificate, online_query

RESULTS = layout.ARTIFACTS
E2 = layout.stage("dp_local")
E3 = layout.stage("heldout")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=True, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def solve(weights, candidates, decoder, original):
    if decoder == "Edge":
        return original.edge(weights, candidates)[0]
    return original.pool(weights, np.arange(weights.shape[1]))


def e2_case(weights, mask, candidates, cols, U, info, decoder, reference, source_ids, original, saved_labels):
    n = len(weights)
    allowed = [np.flatnonzero(v) for v in mask]
    start = time.perf_counter()
    prices, tied, _ = local_certificate(weights, mask, reference)
    price_ms = (time.perf_counter() - start) * 1000
    tie_rows = np.flatnonzero(tied)
    tie_winner = {int(i): int(reference[i]) for i in tie_rows}
    matched = np.flatnonzero(reference >= 0)
    primal = int(weights[matched, reference[matched]].sum()) * (len(cols) + 2)
    dual = int(prices.sum()) + int((weights[matched, reference[matched]] * (len(cols) + 2) - prices[reference[matched]]).sum())
    assert primal == dual
    selected = [np.flatnonzero(mask) for mask in U]
    start = time.perf_counter()
    replay = [online_query(weights, allowed, prices, tie_winner, ix) for ix in selected]
    online_ms = (time.perf_counter() - start) * 1000
    cached_map = reference.copy()
    start = time.perf_counter()
    cached = [cached_map[ix] for ix in selected]
    map_ms = (time.perf_counter() - start) * 1000
    labels = saved_labels if decoder == "Edge" else np.zeros(n, int)
    closure_sizes, closure_flips = [], []
    start = time.perf_counter()
    for ix, ref in zip(selected, cached):
        if not len(ix):
            closure_sizes.append(0)
            closure_flips.append(0)
            continue
        closure = np.flatnonzero(np.isin(labels, labels[ix]))
        pred = solve(weights[closure], candidates[closure], decoder, original)
        closure_sizes.append(len(closure))
        closure_flips.append(int((pred[np.searchsorted(closure, ix)] != ref).sum()))
    closure_ms = (time.perf_counter() - start) * 1000
    row_flips = [int((a != b).sum()) for a, b in zip(replay, cached)]
    ans_flips = [original.answer(a) != original.answer(b) for a, b in zip(replay, cached)]
    selectivity = np.array([len(ix) for ix in selected])
    nonempty = selectivity > 0
    map_global = np.full(n, -1, dtype=np.int64)
    map_global[matched] = cols[reference[matched]]
    tie_bytes = int(tie_rows.nbytes + reference[tied].nbytes)
    row = dict(**info, decoder=decoder, n=n, tied_rows=len(tie_rows), predicates=len(U),
               row_decisions=int(selectivity.sum()), dp_answer_disagree=sum(ans_flips),
               dp_row_disagree=sum(row_flips), ctx_dp=float(selectivity[nonempty].mean()/n),
               ctx_closure=float(np.mean(np.array(closure_sizes)[nonempty])/n),
               t_price_ms=price_ms, t_online_ms=online_ms, t_closure_ms=closure_ms,
               price_bytes=int(cols.astype(np.int64).nbytes + prices.nbytes) + tie_bytes,
               map_bytes=map_global.nbytes, t_map_ms=map_ms, map_answer_disagree=0,
               map_row_disagree=0, closure_row_disagree=sum(closure_flips))
    detail = dict(summary=row, primal_scaled=primal, dual_scaled=dual,
                  price_vector_bytes=prices.nbytes, tie_cache_bytes=tie_bytes,
                  target_id_bytes=cols.astype(np.int64).nbytes,
                  tied_rows=tie_rows.tolist(), tied_source_ids=source_ids[tied].tolist(),
                  tied_winners=map_global[tied].tolist(), full_winners=map_global.tolist(),
                  predicate_rows=selectivity.tolist(), closure_rows=closure_sizes,
                  predicate_answer_disagreements=ans_flips, predicate_row_disagreements=row_flips,
                  closure_row_disagreements=closure_flips, price_sha256=hashlib.sha256(prices.tobytes()).hexdigest())
    return detail


def e3_case(weights, mask, candidates, cols, gold, U, info, decoder, reference, original, dest, source_ids):
    n = len(weights)
    rows = np.arange(n)
    for f in (.1, .25, .5):
        for split in range(5):
            path = dest / (f"{info['graph']}_s{info['seed']}_b{info['block']}_{decoder}_f{f}_split{split}.json")
            if path.exists():
                continue
            held = np.sort(np.random.default_rng(split).choice(n, round(n*f), replace=False))
            kept = np.setdiff1d(rows, held)
            train = solve(weights[kept], candidates[kept], decoder, original)
            prices, ties, _ = local_certificate(weights[kept], mask[kept], train)
            allowed = [np.flatnonzero(mask[i]) for i in held]
            priced = np.array([c[np.argmax(weights[i, c]*(len(cols)+2) - prices[c])] for i,c in zip(held,allowed)])
            plain = np.array([c[np.argmax(weights[i, c])] for i,c in zip(held,allowed)])
            enlarged = reference[held]
            alone = solve(weights[held], candidates[held], decoder, original)
            methods = {"priced": priced, "row_max": plain, "full_reference": enlarged, "heldout_only": alone}
            predictions = {}
            summaries = []
            for method, p in methods.items():
                links = p >= 0
                mapped = np.full(len(p), -1, dtype=int)
                mapped[links] = cols[p[links]]
                truth = gold[held]
                tp = int((mapped == truth).sum())
                c = [original.counts(mapped[u[held]], truth[u[held]]) for u in U]
                predictions[method] = mapped.tolist()
                summaries.append(dict(instance=f"{info['graph']}_seed{info['seed']}_block{info['block']}",
                                      decoder=decoder, f=f, split=split, method=method,
                                      agree_ref=float((p == enlarged).mean()), acc=tp/len(p),
                                      link_f1=2*tp/(len(p)+int(links.sum())), query_f1=original.f1(c),
                                      collide_with_pL=int(np.isin(p[links], train[train >= 0]).sum()),
                                      collide_within=int(links.sum())-len(np.unique(p[links])),
                                      query_tp=int(np.sum(c,axis=0)[0]),query_fp=int(np.sum(c,axis=0)[1]),
                                      query_fn=int(np.sum(c,axis=0)[2])))
            save(path, dict(summary=summaries, held_rows=held.tolist(), held_source_ids=source_ids[held].tolist(),
                            gold=gold[held].tolist(), predictions=predictions, train_ties=int(ties.sum()),
                            price_sha256=hashlib.sha256(prices.tobytes()).hexdigest()))


def run(args, original):
    root = args.original
    scope = root / "revision_v53"
    protocol_hash = hashlib.sha256(layout.protocol("protocol_query_scope.json").read_bytes()).hexdigest()
    for desc in sorted(scope.glob("*_block?_manifest.json")):
        tag = desc.name.split("_block")[0]
        if tag not in ("FBDB15K_norm", "FBYG15K_norm", "DBP15K_zh_en"):
            continue
        block = int(desc.stem.split("_block")[1][0])
        man = read_json(desc)
        assert man["protocol_sha256"] == protocol_hash
        left = np.array(man["sources"])
        right = np.array(man["targets"])
        for seed in range(2 if tag == "FBYG15K_norm" else 3):
            files = sorted(scope.glob(f"{tag}_seed{seed}_block{block}_*_k*.npz"))
            files.extend(sorted(scope.glob(f"{tag}_cdmea_seed{seed}_epoch*_block{block}_cdi_k*.npz")))
            scores = None
            for file in files:
                info = read_json(file.with_suffix(".json"))
                assert info["protocol_sha256"] == protocol_hash
                gen = {"CDMEA200_CDI":"CDMEA-200","CDMEA50_CDI":"CDMEA-50"}.get(info["retriever"], info["retriever"])
                k = info["k"]
                if args.only == "E3" and (k != 16 or gen != "csls10"):
                    continue
                e2_paths = [E2/"raw"/f"{file.stem}_{d}.json" for d in ("Edge","Fixed")]
                if args.only == "E2" and all(p.exists() for p in e2_paths):
                    continue
                if scores is None:
                    matches = list((root/"frozen_v27").glob(f"*__{tag}_block{seed}_initial_node_embeddings.npy"))
                    assert len(matches) == 1, matches
                    base = str(matches[0]).removesuffix("_node_embeddings.npy")
                    emb = [np.load(base+suffix+"_node_embeddings.npy", mmap_mode="r") for suffix in ("","_depth1","_depth2")]
                    scores = sum(e[left] @ e[right].T for e in emb)/3
                    score_sha = hashlib.sha256(scores.tobytes()).hexdigest()
                assert info["score_sha256"] == score_sha, (file.name, info["score_sha256"], score_sha)
                case = dict(graph=tag,generator=gen,k=k,seed=seed,block=block)
                with np.load(file) as data:
                    C, U, gold, labels = [data[key] for key in ("C","U","gold","labels")]
                assert C.shape == (len(left),k) and np.array_equal(gold,man["gold"])
                cols = np.unique(C)
                cand = np.searchsorted(cols, C)
                q = np.rint(scores[:, cols] * 1_000_000).astype(np.int64)
                edge = np.zeros(q.shape, dtype=bool)
                np.put_along_axis(edge,cand,True,axis=1)
                for decoder, mask, path in zip(("Edge","Fixed"), (edge,np.broadcast_to(True,q.shape)),e2_paths):
                    if args.only == "E2" and path.exists():
                        continue
                    vals = q[mask]
                    smin = int(vals.min())
                    B = len(left)*int(np.ptp(vals))+1
                    w = q - smin + B
                    ref = solve(w,cand,decoder,original)
                    if args.only == "E2":
                        detail = e2_case(w,mask,cand,cols,U,case,decoder,ref,left,original,labels)
                        detail.update(score_sha256=score_sha, candidate_file_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                                      manifest_sha256=hashlib.sha256(desc.read_bytes()).hexdigest(),
                                      cardinality_bonus=B, quantized_min=smin)
                        save(path,detail)
                        if detail["summary"]["dp_row_disagree"] or detail["summary"]["dp_answer_disagree"]:
                            raise RuntimeError(f"DP replay disagrees with full map in {path}")
                    else:
                        e3_case(w,mask,cand,cols,gold,U,case,decoder,ref,original,E3/"raw"/"graph",left)
                print(args.only, file.stem, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--only", choices=["E2","E3"], required=True)
    cli.add_argument("--original",type=Path, default=layout.SOURCE)
    args = cli.parse_args()
    (E2/"raw" if args.only == "E2" else E3/"raw"/"graph").mkdir(parents=True, exist_ok=True)
    import query_scope
    with threadpool_limits(2):
        run(args,query_scope)
