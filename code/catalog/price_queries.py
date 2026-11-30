"""Replay the Abt--Buy SQL workload using original rows and held-out assignments.

Usage: python price_queries.py --evidence ../evidence --output results
Each Abt-Buy_block*.npz stores left/right (zero-based raw CSV positions), and
gold/edge/pool/gated (target positions within right, with -1 denoting abstention).
"""
import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "lib"))

import paths as layout

import argparse
import csv
import hashlib
import io
import re
import sqlite3
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ZIP_SHA = layout.reference("abt_archive")
AMOUNT = re.compile(r"\$(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)\.[0-9]{2}")
BANDS = ("unknown", "below 100", "100 to below 500", "500 and above")
DECODERS = ("edge", "pool", "gated")
BAND_SQL = """CASE WHEN cents IS NULL THEN 'unknown'
                   WHEN cents < 10000 THEN 'below 100'
                   WHEN cents < 50000 THEN '100 to below 500'
                   ELSE '500 and above' END"""
JOIN = """FROM source AS s JOIN mapping AS m ON m.s = s.id
          JOIN target AS t ON t.id = m.t WHERE s.band = ?"""
QUERIES = {
    "distinct": "SELECT DISTINCT t.id " + JOIN,
    "keyed": "SELECT s.id, t.cents " + JOIN + " AND t.cents IS NOT NULL",
    "aggregates": "SELECT COUNT(t.cents), SUM(t.cents), AVG(t.cents) " + JOIN,
}


def cents(value):
    if value == "":
        return None
    if not AMOUNT.fullmatch(value):
        raise ValueError(f"Unrecognized dollar price {value!r}")
    return int(100 * Decimal(value[1:].replace(",", "")))


def load_catalogs(data_path):
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != ZIP_SHA:
        raise ValueError("Unexpected Abt-Buy.zip version")
    with ZipFile(data_path) as archive:
        def records(name, encoding):
            with archive.open(name) as raw:
                return list(csv.DictReader(io.TextIOWrapper(raw, encoding, newline="")))

        source = records("Abt.csv", "cp1252")
        target = records("Buy.csv", "utf8")
        published = records("abt_buy_perfectMapping.csv", "utf8")
    pairs = {(r["idAbt"], r["idBuy"]) for r in published}
    return source, target, pairs


def execute_queries(conn, left, right, mapping):
    conn.execute("DELETE FROM mapping")
    conn.executemany("INSERT INTO mapping VALUES (?, ?)", [
        (int(i), int(right[j])) for i, j in zip(left, mapping) if j >= 0
    ])
    answers = {}
    for band in BANDS:
        answers[band] = {
            key: set(conn.execute(query, (band,))) for key, query in QUERIES.items()
            if key != "aggregates"
        }
        values = conn.execute(QUERIES["aggregates"], (band,)).fetchone()
        answers[band].update(zip(("count", "sum", "avg"), values))
    return answers


def compare_block(npz_path, source, target, pairs):
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE abt(id INTEGER PRIMARY KEY, cents INTEGER);
        CREATE TABLE target(id INTEGER PRIMARY KEY, cents INTEGER);
        CREATE TABLE mapping(s INTEGER PRIMARY KEY, t INTEGER UNIQUE);
    """)
    db.execute(f"CREATE VIEW source AS SELECT id, {BAND_SQL} AS band FROM abt")
    with np.load(npz_path, allow_pickle=False) as arrays:
        left, right = arrays["left"], arrays["right"]
        assert len(left) == len(set(left)) and len(right) == len(set(right))
        db.executemany("INSERT INTO abt VALUES (?, ?)", [
            (int(i), cents(source[i]["price"])) for i in left
        ])
        db.executemany("INSERT INTO target VALUES (?, ?)", [
            (int(i), cents(target[i]["price"])) for i in right
        ])
        gold = arrays["gold"]
        assert all(j >= 0 and (source[i]["id"], target[right[j]]["id"]) in pairs
                   for i, j in zip(left, gold))
        answers = {}
        for name in ("gold", *DECODERS):
            assignment = arrays[name]
            assert len(assignment) == len(left)
            assert np.all(assignment >= -1) and np.all(assignment < len(right))
            answers[name] = execute_queries(db, left, right, assignment)

    rows = []
    for band in BANDS:
        ref = answers["gold"][band]
        for decoder in DECODERS:
            pred = answers[decoder][band]
            row = {"block": npz_path.stem, "band": band, "decoder": decoder}
            for key in ("distinct", "keyed"):
                row[f"{key}_correct"] = len(ref[key] & pred[key])
                row[f"{key}_ref"] = len(ref[key])
                row[f"{key}_pred"] = len(pred[key])
            for key in ("count", "sum", "avg"):
                row[f"{key}_ref"] = ref[key]
                row[f"{key}_pred"] = pred[key]
            rows.append(row)
    db.close()
    return left, rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as dst:
        out = csv.DictWriter(dst, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, help="Optional directory containing both the original archive and the block maps.")
    p.add_argument("--output", type=Path, default=layout.stage("price_queries"))
    args = p.parse_args()
    source, target, pairs = load_catalogs((args.evidence or layout.WORK / "catalog/data") / "Abt-Buy.zip")
    blocks = [(args.evidence or layout.stage("catalog_reference")) / f"Abt-Buy_block{k}.npz" for k in (0, 1)]
    seen, rows = set(), []
    for block in blocks:
        left, local = compare_block(block, source, target, pairs)
        assert not seen.intersection(left)
        seen.update(left)
        rows.extend(local)
    assert len(seen) == 512
    summary = []
    for name in DECODERS:
        subset = [row for row in rows if row["decoder"] == name]
        result = {"decoder": name}
        for key in ("distinct", "keyed"):
            hits, reference, predicted = [
                sum(r[f"{key}_{field}"] for r in subset)
                for field in ("correct", "ref", "pred")
            ]
            assert reference + predicted > 0
            result[f"{key}_micro_f1_percent"] = 200 * hits / (reference + predicted)
        for key in ("count", "sum", "avg"):
            measured = [r for r in subset
                        if r[f"{key}_ref"] is not None and r[f"{key}_pred"] is not None]
            result[f"{key}_cells_compared"] = len(measured)
            denominator = sum(r[f"{key}_ref"] for r in measured)
            assert denominator > 0
            result[f"{key}_normalized_l1_percent"] = 100 * sum(
                abs(r[f"{key}_ref"] - r[f"{key}_pred"]) for r in measured
            ) / denominator
        summary.append(result)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "price_query_groups.csv", rows)
    write_csv(args.output / "price_query_summary.csv", summary)
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
