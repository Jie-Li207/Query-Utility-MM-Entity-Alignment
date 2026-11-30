# Result files

Everything here was produced by the runs reported in the paper. The files are small (CSVs and `.npz`
arrays), carry no personal paths, and are enough to re-check the printed table cells and to replay the
density analysis of Section VI-A without any dataset or trained model.

Run `python check_cells.py .` for the table check and the replay command in the root README for the
density analysis.

## What each file checks

### `tables/`

| File | Printed cells it reproduces |
| --- | --- |
| `table1_regimes_and_scorers.csv` | **Table I**, link accuracy and identifier F1 for all 16 cells (4 graphs × closed/full gallery × Row/Assignment), 32 numbers |
| `table2_scope_seed_balanced.csv` | **Table II**, the CSLS-10 candidate rows (Edge, Pool, Fixed, Closure) for FB–DB, FB–YG and ZH–EN, 12 numbers |
| `scope_fr_summary.csv` | **Table II**, the same four cells for FR–EN (rows with `retriever = csls10`, `k = 16`) |
| `table3_price_certificate_k16.csv` | **Table III**, the share of queries decided by the DP certificate and by closure, for FB–DB, FB–YG and ZH–EN, 6 numbers |
| `table3_timings_isolated.csv` | **Table III**, the price, online and closure medians, all four graphs, 12 numbers |
| `label_budget_summary.csv`, `label_budget_intervals.csv` | the label-budget rows of Section VI-B and Supplementary S1 |
| `scope_cdmea_summary.csv`, `scope_fr_summary.csv` | the CDMEA and FR–EN scope rows of Supplementary S3 and S14 |

`check_cells.py` reports **66 matching cells out of 66**: 32 from Table I, 16 from Table II and 18 from
Table III, with nothing unbacked.

### `density/`

The analysis of Section VI-A. `raw/` holds, for each graph and seed, the score matrix inputs
(`*_inputs.npz`: `left`, `right`, `gold`, `U`) and the two mappings the analysis needs
(`*_maps.npz`: `Row`, `Assignment`). `paper_density.csv` is the table printed in the paper;
`A_fullscale.csv`, `A_prefix_paired.csv` and `A_prefix_intervals.csv` are the all-sources and
fixed-evaluation-set estimates with their intervals; `fixed_eval.csv` is the output of
`code/analysis/fixed_eval_density.py` on these inputs.

Replaying that script on this folder (it reads `raw/`) reproduces `fixed_eval.csv` exactly and prints
`row identical in all 168 checks: True`.

## What is not here

These are printed in the paper but have no file in this package, so `check_cells.py` does not test them:

- the row-answer F1 column of Table I (accuracy and identifier F1 are stored; the third value of each cell comes
  from the row-answer stage, whose per-query records are not included);
- the CDMEA-own and strong-scorer rows of Table II, whose summaries are not included;
- the `Map` timing column of Table III, which needs the original measurement machine;
- Table IV, whose catalog numbers depend on the downloaded product catalogs.

Their generating code is in `code/` at the stages listed in `code/README.md`.
