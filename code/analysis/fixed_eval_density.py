"""Density sweep with a FIXED evaluation set.

Usage: python fixed_eval_density.py <A_dir> <out_dir>

The stored maps of the density experiment (A/raw/*_maps.npz) hold, for every
seed and every prefix size n, the best match (Row) and the one-to-one
assignment of the first n held-out sources against the full gallery.  Row does
not depend on the other sources, so Row[:e] is the same at every n.  Assignment
of the first n sources, restricted to its first e rows, is what an evaluation
set of e sources receives when n - e further sources compete for the same
targets.  We therefore fix the evaluation sources (the first e) and the queries
(U[:, :e], 48 predicates), and let only the number of competing sources vary.

Reports, per graph, evaluation size e and competing size n >= e: density n/m,
identifier-answer and row-answer F1 of Row and Assignment on the fixed set, and
the seed-paired gain with a 10,000-resample percentile bootstrap (RNG seed 0).
"""
import csv
import glob
import json
import os
import sys

import numpy as np

GRAPHS = {"FBDB15K_norm": "FB--DB", "FBYG15K_norm": "FB--YG",
          "DBP15K_zh_en": "ZH--EN", "DBP15K_fr_en": "FR--EN"}
EVAL_SIZES = (512, 2048, 5120, "full")


def counts(pred, gold):
    a = set(map(int, pred))
    b = set(map(int, gold))
    t = len(a & b)
    return [t, len(a) - t, len(b) - t]


def f1(cs):
    t, p, n = np.asarray(cs).sum(axis=0)
    return float(2 * t / (2 * t + p + n)) if 2 * t + p + n else 1.0


def evaluate(pred, gold, U, e, m):
    rows = np.arange(e, dtype=np.int64)
    ic, rc = [], []
    for u in U[:, :e]:
        ic.append(counts(pred[:e][u], gold[:e][u]))
        rc.append(counts(rows[u] * m + pred[:e][u], rows[u] * m + gold[:e][u]))
    return 100 * f1(ic), 100 * f1(rc)


def ci(delta):
    d = np.asarray(delta, float)
    rng = np.random.default_rng(0)
    idx = rng.integers(len(d), size=(10000, len(d)))
    vals = d[idx].mean(1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    raw = os.path.join(root, "raw")
    rows, checks = [], []
    for tag, label in GRAPHS.items():
        with np.load(os.path.join(raw, tag + "_inputs.npz")) as z:
            gold, U, right = z["gold"], z["U"], z["right"]
        m = len(right)
        files = {}
        for path in glob.glob(os.path.join(raw, tag + "_s*_n*_maps.npz")):
            base = os.path.basename(path)[len(tag) + 2:-len("_maps.npz")]
            seed, n = base.split("_n")
            files[(int(seed), int(n))] = path
        seeds = sorted({s for s, _ in files})
        sizes = sorted({n for _, n in files})
        eval_sizes = sorted({sizes[-1] if x == "full" else x for x in EVAL_SIZES} & set(sizes))
        for e in eval_sizes:
            for n in [n for n in sizes if n >= e]:
                di, dr, vals = [], [], []
                for s in seeds:
                    if (s, n) not in files or (s, e) not in files:
                        continue
                    with np.load(files[(s, n)]) as zn, np.load(files[(s, e)]) as ze:
                        row_n, asg_n = zn["Row"], zn["Assignment"]
                        row_e = ze["Row"]
                        same = bool(np.array_equal(row_n[:e], row_e))
                        checks.append(dict(graph=label, seed=s, e=e, n=n, row_identical=same))
                        g = gold[:n]
                        ri, rr = evaluate(row_e, gold[:e], U, e, m)
                        ai, ar = evaluate(asg_n, g, U, e, m)
                    di.append(ai - ri)
                    dr.append(ar - rr)
                    vals.append((ri, ai, rr, ar))
                if not di:
                    continue
                v = np.mean(vals, axis=0)
                a, b = ci(di), ci(dr)
                c = ci(np.asarray(di) - np.asarray(dr))
                rows.append(dict(graph=label, eval_sources=e, competing_sources=n, density=n / m,
                                 eval_share=e / m,
                                 seeds=len(di), id_row=v[0], id_asg=v[1], row_row=v[2], row_asg=v[3],
                                 d_id=a[0], d_id_lo=a[1], d_id_hi=a[2],
                                 d_row=b[0], d_row_lo=b[1], d_row_hi=b[2],
                                 credit=c[0], credit_lo=c[1], credit_hi=c[2]))
    with open(os.path.join(out, "fixed_eval.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    def f(x):
        return "$%+.1f$" % x

    def br(lo, hi):
        return "[%s,%s]" % (("%.1f" % lo).replace("-", "$-$"), ("%.1f" % hi).replace("-", "$-$"))

    order = ["FB--DB", "FB--YG", "ZH--EN", "FR--EN"]
    lines = []
    for r in sorted(rows, key=lambda r: (order.index(r["graph"]), r["eval_sources"], r["competing_sources"])):
        lines.append("%s & %s & %s & %.3f & %.3f & %s %s & %s %s & %s %s \\\\" % (
            r["graph"], format(r["eval_sources"], ","), format(r["competing_sources"], ","),
            r["eval_share"], r["density"],
            f(r["d_id"]), br(r["d_id_lo"], r["d_id_hi"]),
            f(r["d_row"]), br(r["d_row_lo"], r["d_row_hi"]),
            f(r["credit"]), br(r["credit_lo"], r["credit_hi"])))
    with open(os.path.join(out, "fixed_eval_rows.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "row_identity_check.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(checks=len(checks), all_identical=all(c["row_identical"] for c in checks),
                       failures=[c for c in checks if not c["row_identical"]][:20]), fh, indent=2)
    for r in rows:
        print("%-6s e=%-5d n=%-6d dens=%.3f  id %+6.2f [%+6.2f,%+6.2f]  row %+6.2f [%+6.2f,%+6.2f]  (Row id %.1f)"
              % (r["graph"], r["eval_sources"], r["competing_sources"], r["density"],
                 r["d_id"], r["d_id_lo"], r["d_id_hi"], r["d_row"], r["d_row_lo"], r["d_row_hi"], r["id_row"]))
    print("row identical in all", len(checks), "checks:", all(c["row_identical"] for c in checks))


if __name__ == "__main__":
    main()
