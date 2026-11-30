"""Count seed-level increases/decreases across the nested source prefixes."""
import csv
import glob
import os
import sys

root = sys.argv[1]
cells = {}
for path in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        names = reader.fieldnames or []
        if "graph" not in names or "id_f1" not in names:
            continue
        for r in reader:
            try:
                key = (r["graph"], int(float(r["seed"])), int(float(r["n_sources"])), r["decoder"])
            except (KeyError, ValueError):
                continue
            cells[key] = float(r["id_f1"])

steps = up = down = 0
dips = []
for g in sorted({k[0] for k in cells}):
    sizes = sorted({k[2] for k in cells if k[0] == g})
    for s in sorted({k[1] for k in cells if k[0] == g}):
        seq = [(n, cells[(g, s, n, "Assignment")] - cells[(g, s, n, "Row")])
               for n in sizes if (g, s, n, "Assignment") in cells and (g, s, n, "Row") in cells]
        for (n0, a), (n1, b) in zip(seq, seq[1:]):
            steps += 1
            if b > a:
                up += 1
            else:
                down += 1
                dips.append((g, s, n0, n1, round(b - a, 3), round(a, 3), round(b, 3)))
print("steps", steps, "up", up, "down", down)
for d in dips:
    print(d)
