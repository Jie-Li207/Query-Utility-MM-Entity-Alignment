"""Re-check the printed cells of Tables I, II and III against the CSVs in this folder.

Usage: python check_cells.py [results_dir]      (default: the folder this script is in)

Each printed number is compared with the stored value at the printed precision, so the check is on what the
paper claims, not on the full precision of the run.  The script also prints the cells it cannot check and
why, so nothing is silently skipped.
"""
import csv
import os
import re
import sys

R = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))


def load(rel):
    with open(os.path.join(R, rel), newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def gen(r):
    return re.sub(r"[^a-z0-9]", "", r["generator"].lower())


ok = bad = 0
fails = []


def check(label, stored, printed, nd=1):
    global ok, bad
    if stored is None:
        fails.append((label, "NOT STORED", printed))
        bad += 1
        return
    if round(float(stored), nd) == round(float(printed), nd):
        ok += 1
    else:
        bad += 1
        fails.append((label, round(float(stored), nd), printed))


# ---------- Table I: link accuracy and identifier F1
T1 = {
    ("FBDB15K_norm", "closed", "row"): (24.9, 54.4), ("FBDB15K_norm", "closed", "dense"): (36.3, 84.3),
    ("FBDB15K_norm", "expanded", "row"): (5.9, 10.4), ("FBDB15K_norm", "expanded", "dense"): (6.4, 11.0),
    ("FBYG15K_norm", "closed", "row"): (18.9, 52.1), ("FBYG15K_norm", "closed", "dense"): (27.5, 84.2),
    ("FBYG15K_norm", "expanded", "row"): (3.6, 7.3), ("FBYG15K_norm", "expanded", "dense"): (3.8, 7.7),
    ("DBP15K_zh_en", "closed", "row"): (58.4, 80.7), ("DBP15K_zh_en", "closed", "dense"): (77.5, 94.7),
    ("DBP15K_zh_en", "expanded", "row"): (26.6, 40.0), ("DBP15K_zh_en", "expanded", "dense"): (27.1, 39.8),
    ("DBP15K_fr_en", "closed", "row"): (47.5, 68.9), ("DBP15K_fr_en", "closed", "dense"): (67.1, 90.1),
    ("DBP15K_fr_en", "expanded", "row"): (15.2, 19.1), ("DBP15K_fr_en", "expanded", "dense"): (15.8, 19.9),
}
t1 = load("tables/table1_regimes_and_scorers.csv")
for (g, regime, dec), (acc, idf1) in T1.items():
    sel = [r for r in t1 if r["graph"] == g and r["regime"] == regime and r["decoder"] == dec
           and r["learner"] == "DES depth 2"]
    bym = {r["metric"]: r for r in sel}
    check("T1 %s %s %s accuracy" % (g, regime, dec), bym.get("identity_accuracy", {}).get("available_mean"), acc)
    check("T1 %s %s %s idF1" % (g, regime, dec), bym.get("query_f1", {}).get("available_mean"), idf1)

# ---------- Table II: CSLS candidates reranked by DESAlign
T2 = {
    "FBDB15K_norm": (15.0, 33.4, 27.1, 88.0), "FBYG15K_norm": (21.9, 45.9, 41.9, 91.4),
    "DBP15K_zh_en": (5.9, 22.0, 8.7, 62.6), "DBP15K_fr_en": (6.3, 21.1, 11.6, 53.9),
}
t2 = load("tables/table2_scope_seed_balanced.csv")
# FR--EN was summarised in its own file, as percentages at k=16; the three other graphs are in the table above.
fr = load("tables/scope_fr_summary.csv")
fr_k16 = {(r["metric"]): r for r in fr if r["retriever"] == "csls10" and r["k"] == "16"}
for g, (edge, pool, fixed, clos) in T2.items():
    sel = [r for r in t2 if r["graph"] == g and r["learner"] == "csls10"]
    bym = {(r["decoder"], r["metric"]): r for r in sel}
    if not bym and g == "DBP15K_fr_en":
        bym = {("Edge", "answer_disagreement"): {"available_mean": fr_k16["Edge"]["mean_pct"]},
               ("Pool", "answer_disagreement"): {"available_mean": fr_k16["Pool"]["mean_pct"]},
               ("Fixed", "answer_disagreement"): {"available_mean": fr_k16["Fixed"]["mean_pct"]},
               ("Closure", "context"): {"available_mean": fr_k16["Closure"]["mean_pct"]}}
    check("T2 %s Edge" % g, bym.get(("Edge", "answer_disagreement"), {}).get("available_mean"), edge)
    check("T2 %s Pool" % g, bym.get(("Pool", "answer_disagreement"), {}).get("available_mean"), pool)
    check("T2 %s Fixed" % g, bym.get(("Fixed", "answer_disagreement"), {}).get("available_mean"), fixed)
    check("T2 %s Closure" % g, bym.get(("Closure", "context"), {}).get("available_mean"), clos)

# ---------- Table III: sources touched, then price / online / closure medians
T3_TOUCH = {"FBDB15K_norm": (1.16, 86.95), "FBYG15K_norm": (1.37, 94.93), "DBP15K_zh_en": (1.28, 63.58)}
T3_TIME = {"FBDB15K_norm": (3.82, 0.59, 175.69), "FBYG15K_norm": (3.65, 0.66, 189.58),
           "DBP15K_zh_en": (3.89, 0.59, 108.53), "DBP15K_fr_en": (2.41, 0.63, 42.82)}
t3 = load("tables/table3_price_certificate_k16.csv")
for g, (dp, clos) in T3_TOUCH.items():
    r = next(x for x in t3 if x["graph"] == g and gen(x) == "csls10" and x["decoder"] == "Edge")
    check("T3 %s dp share" % g, 100 * float(r["ctx_dp"]), dp, 2)
    check("T3 %s closure share" % g, 100 * float(r["ctx_closure"]), clos, 2)
t4 = load("tables/table3_timings_isolated.csv")
for g, (price, online, clos) in T3_TIME.items():
    for stage, printed in (("price", price), ("online", online), ("closure", clos)):
        r = [x for x in t4 if x["graph"] == g and gen(x) == "csls10"
             and x["decoder"] == "Edge" and x["stage"] == stage]
        check("T3 %s %s ms" % (g, stage), r[0]["pooled_median_ms"] if r else None, printed, 2)

print("cells matching the shipped CSVs: %d" % ok)
print("cells not matching or not stored: %d" % bad)
for f in fails:
    print("   ", f)
print("\nprinted columns with no shipped source (listed in README.md):")
print("   Table I  row-answer F1 column (third value per cell)")
print("   Table III 'Map' column")
print("   Table IV catalog numbers, and the CDMEA-own / strong-scorer rows of Table II")
