# Core experiment code

Curated extract of the authors' experiment workspaces for

> *How Candidate Sets, Scorer Quality, and Matching Scope Change Query Answers in
> Multimodal Entity Alignment*

The scripts that produce the paper's tables are here; the datasets, the frozen
splits, the trained checkpoints and the per-run outputs are not. Paths inside the
scripts are placeholders (`<ORIGINAL_WORKSPACE>`, `<ROUND1_WORKSPACE>`, ...) or
defaults read from environment variables. The code is written against the
workspace layout described below, which is why most scripts begin with a
`sys.path.insert` on one of those variables.

## Environment

Python 3.10, `numpy`, `scipy`, `torch` (CUDA build), `faiss`, `transformers`,
`threadpoolctl`, `pynvml`. All runs in the paper were executed on one GPU.

## Path variables

| Variable | Meaning |
| --- | --- |
| `CANDIDATE_ORIGINAL` | Original DESAlign/CDMEA workspace: `confirmatory_v27/` (frozen splits and workloads), `revision_v53/` (candidate lists), `public_data/`, and the modules `desalign_gpu_v21.py`, `cdmea_gpu_v23.py`, `export_frozen_v27.py`, `confirmatory_data_v27.py` |
| `CANDIDATE_ROUND1` | Round-1 outputs: `E1_label_ladder/`, `E6_cdmea_scope/`, `E7_fr_scope/`, `E12_scope_harm/` |
| `ORIGINAL_GRAPH_WORK` | Graph workspace used by the scope and table scripts; its `revision_v53/` holds the per-block manifests and candidate lists |
| `CANDIDATE_R2_SCRATCH` | Scratch directory for the models retrained in round 2 (checkpoints, remapped embeddings) |
| `CANDIDATE_NAME_INPUTS` | Name and character embeddings for the name control |
| `PYNVML_PATH` | Path of `pynvml.py` in the interpreter's `site-packages`, used by the idle guard |

## Mapping to the paper

| Paper item | Scripts |
| --- | --- |
| Table I — five regimes x eight scorers (identity accuracy, query F1, row F1) | `tables/main_tables.py` (replays persisted mappings, then aggregates over seeds and blocks with percentile bootstrap), `tables/train_cdmea.py` (retrains the CDMEA scorer on the new seeds), `tables/merge_tables.py` (LaTeX assembly) |
| Table II — scorer ladder as the label budget grows | `label_ladder/ladder_train.py`, `ladder_eval.py`, `ladder_queue.py`, `ladder_report.py`, `name_inputs.py`, `name_control.py` |
| Table III — scope (closed vs. expanded gallery) for Edge/Pool/Fixed, closure, and the strong scorer | `scope_fr/scope.py`, `scope_cdmea/scope.py`, `strong/train.py`, `strong/evaluate.py`, `strong/cases.py`, `strong/summarize.py`, `strong/paths_r2.py` |
| Table IV — DP-Local against the Map baseline (answer disagreement, unit size, latency) | `dp_local/graph_prices.py` (global prices), `dp_local/aggregate_prices.py`, `tables/table4.py` |
| Table V — catalog construction, generator x reranker | `catalog/run_catalog.py`, `catalog/summarize_catalog.py`, `dp_local/catalog_audit.py` |
| Price join and the retail protocol (supplement S11) | `catalog/price_queries.py`, `dp_local/aggregate_prices.py` |
| Change to answer quality (supplement S14) | `scope_harm/scope_harm.py` |
| Row answers and the identifier-answer inflation check (supplement S15) | `row_answers/measure.py`, `row_answers/maps.py`, `row_answers/report.py` |
| Whole-test-set scale (supplement S16) | `scale/scale.py`, `scale/aggregate.py`, `scale/run_guarded.py`, `scale/idle_guard.py` |

## Notes

- `tables/main_tables.py --replay` re-scores the persisted mappings and checks
  them against the stored summaries; without the flag it only aggregates the CSV
  files written under `raw/`.
- Decoders are defined once, in `scope_fr/scope.py` and `scope_cdmea/scope.py`
  (`Edge`, `Pool`, `Fixed`), and consume the same score matrix, so changing the
  decoder never touches the scorer.
- The bootstrap uses 10,000 percentile resamples with seed 0; seeds and blocks
  are resampled independently, catalogs resample blocks and predicates.
- Nothing here writes outside the workspaces named above.
