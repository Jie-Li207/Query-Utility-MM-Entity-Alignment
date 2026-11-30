# Query-Utility Multimodal Entity Alignment

Code and checks for *How Candidate Sets, Scorer Quality, and Matching Scope Change Query Answers in
Multimodal Entity Alignment*.

The repository holds two things that can be used independently:

- `results/` — the result files behind the paper's tables, plus the density inputs needed to replay the
  analysis. No dataset or model is required: `results/README.md` says, file by file, which printed numbers
  each CSV reproduces, and `results/check_cells.py` re-checks them.
- `code/` — the experiment code. `code/README.md` describes the stages, the directory layout and the
  environment variables.

The scripts at the repository root are the first-round protocol scripts from the earlier version of the
work; `code/` is the self-contained second-round tree that the paper reports.

## Checking the numbers without any data

```
cd results
python check_cells.py .
```

That checks all 66 printed cells that have a stored source (Table I's link accuracy and identifier F1, all
four graphs of Table II's CSLS rows, and Table III's touched-source shares and isolated timings), prints
`66 matching cells out of 66`, and then names what it cannot check because the source is not shipped here.

The density analysis in Section VI-A is replayable end to end from `results/density/`, without the original
runs:

```
cd code
python analysis/fixed_eval_density.py ../results/density <any-output-directory>
```

It prints the table of Section VI-A and ends with `row identical in all 168 checks: True`. Re-running it on
the shipped inputs reproduces `results/density/fixed_eval.csv` byte for byte.

## Requirements

Python 3.12 and the packages in `requirements.txt`; a CUDA build of PyTorch for the training stages.
`code/lib/paths.py` resolves every path, so nothing outside `code/` needs to be on `PYTHONPATH`.
