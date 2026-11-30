"""Build the gallery-density table (Section VI-A) from the density experiment outputs.

Usage: python make_density_table.py <results_dir> <out.tex> [out_csv]

Reads every CSV under <results_dir> that carries a `graph` column and the
Row/Assignment metrics, keeps one record per (graph, seed, n_sources, decoder),
and reports, per cell, means over seeds plus the seed-paired difference
Assignment - Row with a percentile bootstrap interval (10,000 resamples,
RNG seed 0), following the convention of the paper.
"""
import csv
import glob
import os
import sys

import numpy as np

ABBR = {"FBDB15K/norm": "FB--DB", "FBYG15K/norm": "FB--YG",
        "DBP15K/zh_en": "ZH--EN", "DBP15K/fr_en": "FR--EN"}
ORDER = ["FB--DB", "FB--YG", "ZH--EN", "FR--EN"]


def load(root):
    cells = {}
    for path in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            names = reader.fieldnames or []
            if "graph" not in names or "id_f1" not in names or "decoder" not in names:
                continue
            for r in reader:
                try:
                    key = (r["graph"], int(float(r["seed"])),
                           int(float(r["n_sources"])), r["decoder"])
                except (KeyError, ValueError):
                    continue
                cells[key] = r
    return cells


def ci(delta):
    d = np.asarray(delta, float)
    rng = np.random.default_rng(0)
    idx = rng.integers(len(d), size=(10000, len(d)))
    vals = d[idx].mean(1)
    return d.mean(), *np.percentile(vals, [2.5, 97.5])


def main():
    root, out = sys.argv[1], sys.argv[2]
    cells = load(root)
    graphs = sorted({k[0] for k in cells})
    sizes = sorted({k[2] for k in cells})
    lines, csv_rows = [], []
    for g in graphs:
        for n in sizes:
            row, delta_id, delta_row = {}, [], []
            for decoder in ("Row", "Assignment"):
                recs = [cells[k] for k in cells if k[0] == g and k[2] == n and k[3] == decoder]
                if recs:
                    row[decoder] = recs
            if "Row" not in row or "Assignment" not in row:
                continue
            by_seed = {int(float(r["seed"])): r for r in row["Row"]}
            for r in row["Assignment"]:
                s = int(float(r["seed"]))
                if s in by_seed:
                    delta_id.append(float(r["id_f1"]) - float(by_seed[s]["id_f1"]))
                    delta_row.append(float(r["row_f1"]) - float(by_seed[s]["row_f1"]))
            asg = {int(float(r["seed"])): r for r in row["Assignment"]}
            seeds = sorted(set(by_seed) & set(asg))
            if not seeds:
                continue
            mean_id = np.mean([float(asg[s]["id_f1"]) for s in seeds])
            mean_row = np.mean([float(asg[s]["row_f1"]) for s in seeds])
            row_id = np.mean([float(by_seed[s]["id_f1"]) for s in seeds])
            row_row = np.mean([float(by_seed[s]["row_f1"]) for s in seeds])
            density = np.mean([float(asg[s].get("density") or asg[s]["ratio"]) for s in seeds])
            coll = np.mean([float(asg[s]["collisions"]) for s in seeds])
            corr = np.mean([float(asg[s]["corrections"]) for s in seeds])
            new = np.mean([float(asg[s]["new_errors"]) for s in seeds])
            a = ci(delta_id)
            b = ci(delta_row)
            label = ABBR.get(g, g)
            lines.append(
                "%s & %s & %.3f & %.1f/%.1f & %.1f/%.1f & %+.1f [%+.1f,%+.1f] & %+.1f [%+.1f,%+.1f] \\\\"
                % (label, format(n, ","), density, row_id, mean_id, row_row, mean_row,
                   a[0], a[1], a[2], b[0], b[1], b[2]))
            csv_rows.append(dict(graph=g, n_sources=n, density=density, seeds=len(seeds),
                                 id_f1_row=row_id, id_f1_asg=mean_id, delta_id=a[0],
                                 delta_id_lo=a[1], delta_id_hi=a[2], row_f1_row=row_row,
                                 row_f1_asg=mean_row, delta_row=b[0], delta_row_lo=b[1],
                                 delta_row_hi=b[2], collisions=coll, corrections=corr,
                                 new_errors=new))
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)
    print("rows", len(lines))


if __name__ == "__main__":
    main()
