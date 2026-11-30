"""Materialize runtime reference constants from a pinned public source revision."""
import argparse
import ast
import io
import json
from pathlib import PurePosixPath
import urllib.request
import zipfile
from paths import REFERENCES

URL = "https://codeload.github.com/Jie-Li207/Query-Utility-MM-Entity-Alignment/zip/aaf2196"

def constant(archive, file, name):
    path, = (p for p in archive.namelist() if PurePosixPath(p).parts[1:] == ("code", *PurePosixPath(file).parts))
    for statement in ast.parse(archive.read(path)).body:
        if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in statement.targets):
            return ast.literal_eval(statement.value)
    raise ValueError(f"Missing literal {name} in {file}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", help="Use a trusted local copy of the same GitHub source ZIP.")
    args = parser.parse_args()
    if args.archive:
        source = args.archive
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            source = io.BytesIO(response.read())
    with zipfile.ZipFile(source) as archive:
        if not archive.comment.startswith(b"aaf2196"):
            raise ValueError("Wrong archive revision")
        catalogs = constant(archive, "dp_local/catalog_audit.py", "ARCHIVES")
        abt = constant(archive, "catalog/price_queries.py", "ZIP_SHA")
        if abt != catalogs["Abt-Buy"][2]:
            raise ValueError("The archived Abt-Buy pins disagree")
        values = dict(closed_gallery_plot=constant(archive, "analysis/fig_density.py", "CLOSED"),
                      abt_archive=abt, amazon_archive=catalogs["Amazon-GoogleProducts"][2],
                      catalog_seals=constant(archive, "catalog/run_catalog.py", "SEALS"),
                      glove_archive=constant(archive, "label_ladder/name_inputs.py", "SHA"))
    REFERENCES.parent.mkdir(parents=True, exist_ok=True)
    with REFERENCES.open("x", encoding="utf-8") as stream:
        json.dump(values, stream, indent=2)
    print("Original reference constants materialized.")

if __name__ == "__main__":
    main()