# Code for the experiments

Code for

> *How Candidate Sets, Scorer Quality, and Matching Scope Change Query Answers in
> Multimodal Entity Alignment*

This folder is **source only**: no datasets, frozen splits, checkpoints, embeddings,
predictions or result tables are included. Source modules use descriptive filenames
without revision suffixes. Imports require the search paths described below and the
generated upstream packages. Some experiment stages still expect the archived result
layout; this release is not a complete fresh-checkout reproduction pipeline. The repository's
top-level files (`reproduce.py`, `settings.py`, ...) belong to the first-round
pipeline and are described in the top-level README.

**Status of reproducibility.** The experiments have *not* been re-run from a fresh
checkout, and the released tree does not contain the frozen identity lists or trained
models. Release checks cover syntax, internal module references, and independent small
CPU checks: 600 maximum-weight matching cases and 360 scope-matching cases against
exhaustive solutions, 7,440 price-certificate query subsets, component-closure invariance,
and the TFP sparse/dense algebra check. These checks do not reproduce the paper's
measurements or validate upstream model training. A full re-run needs the inputs below.

## Layout

| Folder | Content |
| --- | --- |
| `lib/` | Library modules imported by the stage scripts (split construction, frozen-feature export, decoders, query workloads, CDMEA/TFP scorers), the three `prepare_*.py` recipes that build the CPU/GPU ports of the upstream models, and `protocol_query_scope.json` |
| `label_ladder/`, `strong/`, `tables/`, `scope_fr/`, `scope_cdmea/`, `scope_harm/` | Round-1 and round-2 stage scripts (label budgets, strong scorers, main tables, scope experiments) |
| `dp_local/`, `scale/`, `row_answers/`, `catalog/` | Price certificate, whole-test-set units, row answers, product catalogs |
| `round2/A`, `round2/closed` | Density sweep over nested source prefixes (`run_A.py`) and the closed-gallery control (`run_closed.py`) |
| `round2/B`, `round2/anchors` | Float-versus-integer weight audit (`audit.py`) and the anchor checks that gate the round-2 runs |
| `analysis/` | Post-processing used for the density section: `fixed_eval_density.py`, `make_density_table.py`, `fig_density.py`, `check_monotone.py` |

## What you must supply

* **Python 3.12**, `numpy 2.2.6`, `scipy 1.14.1`, `torch 2.6.0` (CUDA 12.4 build), `transformers 4.46.3`, `faiss-cpu`, `threadpoolctl`, `psutil`, `pandas`, `scikit-learn`, `matplotlib`. The first-round `requirements.txt` pins the full set.
* **Upstream models**, checked out at the commits used and ported with the `prepare_*.py` recipes in `lib/`:
  [DESAlign](https://github.com/wyy-code/DESAlign) at `d22eb74130c77d5c6bb29b1e47e5ee7286400155` and [CDMEA](https://github.com/sutaoyu/CDMEA) at `c9929cc143d32ea6b9af97069c6f1d43c206c08d`. Place them under `lib/thirdparty/` and run `python prepare_desalign_cpu.py`, `python prepare_desalign_gpu.py` and `python prepare_cdmea_cpu.py` from `lib/`; these generate the `desalign_cpu/`, `desalign_gpu/` and `cdmea_cpu/` packages the modules import. Upstream code keeps its own licence.
* **Public data**: FBDB15K, FBYG15K and DBP15K as released with DESAlign (see `lib/desalign_baseline.py` for the expected folder), Abt–Buy and Amazon–Google from the Leipzig benchmark repository, and the Retail Visual RAG images.
* **Protocol files** `protocol_entity_development.json`, `protocol_desalign_development.json`, `protocol_consensus_development.json`, `protocol_crosskg_development.json`, `protocol_cdmea.json`, `protocol_confirmatory.json`, `protocol_candidate_continuation.json`, and `protocol_cdmea_retrieval.json` next to the modules in `lib/`. These eight files are not included in this folder. The modules read and hash their exact bytes. The repository-root `settings.py` contains earlier configurations with related names, but does not install or verify the archived inputs under `code/lib/`. Obtain the original protocol bytes to reproduce recorded hashes. The included `protocol_query_scope.json` has been renamed without changing its contents.
* **Frozen splits and workloads**: `lib/confirmatory_data.py` builds identity manifests and workloads from the public data, but first reads the original sealed-identity references in `lib/entity_v5/manifest.json` and `lib/desalign_v11/*_block0_manifest.json`. Those files are not included here. Obtain or reconstruct the reference manifests through the original pipeline and verify their provenance before running this stage. Keep the seal assertions enabled; deleting an assertion neither supplies the missing files nor establishes the original split. The supplementary PDF does not publish the full reference hash lists.

## Runtime directories and archived inputs

Several scripts expect `work/round1` (first-round outputs), `work/round2`
(models, embeddings and `results_round2`), `work/ladder_emb`, and `work/name_inputs`
under `code/`. Historical artifact folders such as `confirmatory_v27`, `frozen_v27`
and `revision_v53` retain their names to keep existing archived results readable;
these are data directories, not source-module versions. Renaming the source files
does not rename checkpoints, result manifests, or sealed data.

Path migration is incomplete: some older stages use ancestor-relative result
directories, and producer/consumer stages can expect different layouts. For example,
`label_ladder/ladder_train.py` writes budget plans under `code/raw/`, whereas
`strong/experiment_paths.py` reads the archived `E1_label_ladder/raw/` directory.
Review the stage's paths and supply its archived inputs before a full run. Environment
overrides include `CANDIDATE_ORIGINAL`, `CANDIDATE_ROUND1`, `CANDIDATE_R2_SCRATCH`,
`CANDIDATE_NAME_INPUTS`, `CANDIDATE_WORK`, `R1_HOME`, `ORIGINAL_GRAPH_WORK`, and
`PYNVML_PATH`; each applies only where that script reads it.

## Mapping to the paper

| Paper item | Scripts |
| --- | --- |
| Table I, closed versus full galleries | `tables/main_tables.py`, `tables/train_cdmea.py`, `tables/merge_tables.py` |
| Section VI-A, density sweep, fixed evaluation set, closed-gallery control (Fig. 3; supplementary S18) | `round2/A/run_A.py` (maps for nested source prefixes), `round2/closed/run_closed.py`, then `analysis/fixed_eval_density.py`, `analysis/fig_density.py`, `analysis/make_density_table.py`, `analysis/check_monotone.py` |
| Label-budget sweep (Section VI-B; supplementary S1) | `label_ladder/*.py` |
| Strong scorers (supplementary S12) | `strong/*.py` |
| Scope experiments, Table II (Section VI-E; supplementary S3) | `scope_fr/scope.py`, `scope_cdmea/scope.py`, `tables/table4.py` |
| Are changed answers wrong (supplementary S14) | `scope_harm/scope_harm.py` |
| Price certificate, Table III (Section VI-F; supplementary S5, S6) | `dp_local/graph_prices.py`, `dp_local/aggregate_prices.py`, `tables/table4.py` |
| Float versus integer weights (supplementary S5) | `round2/B/audit.py` |
| Whole test sets (supplementary S16) | `scale/scale.py`, `scale/aggregate.py`, `scale/run_guarded.py`, `scale/idle_guard.py` |
| Row answers and Theorem 2 (supplementary S15) | `row_answers/measure.py`, `row_answers/maps.py`, `row_answers/report.py` |
| Product catalogs, Table IV (Section VI-H) and price joins (S11) | `catalog/run_catalog.py`, `catalog/summarize_catalog.py`, `catalog/price_queries.py`, `dp_local/catalog_audit.py` |
| Retail images (Section VI-G) | `lib/retail_scope.py` |

## The density analysis, in one paragraph

`round2/A/run_A.py` stores, for every graph, seed and prefix size `n`, the best match (`Row`)
and the one-to-one assignment (`Assignment`) of the first `n` held-out sources against the
full gallery, in `*_maps.npz`, together with the 48 predicate masks `U` in `*_inputs.npz`.
Best match does not depend on other sources, so `Row[:e]` is identical at every `n`; the
script `analysis/fixed_eval_density.py` verifies this on every stored pair, scores only the
first `e` sources with `U[:, :e]`, and takes the assignment of the first `n >= e`. That
separates the share of the gallery owned by the evaluated sources from the number of
competing sources. Intervals are percentile bootstrap intervals over seeds (10,000
resamples, RNG seed 0).

## Known limitations of this release

* The protocol files and the sealed-identity reference list are not released (see above).
* The experiment scripts are research code: they keep the names of the stages in which they
  were run, and several import modules from sibling folders by name. Scripts such as
  `catalog/run_catalog.py`, `label_ladder/ladder_eval.py`, and `label_ladder/ladder_queue.py`
  need these sibling modules on the search path. Before running them set, from inside `code/`,

  ```powershell
  $env:PYTHONPATH = "lib;dp_local;label_ladder;strong"
  ```

  These paths expose the bundled helper modules; upstream packages and experiment
  inputs must still be prepared separately.
* The release passed syntax, reference and small CPU kernel checks; full model training
  and the paper's experimental outputs have not been re-run from this checkout.
