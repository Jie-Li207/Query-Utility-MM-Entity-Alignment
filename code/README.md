# Experiments for *How Candidate Sets, Scorer Quality, and Matching Scope Change Query Answers in Multimodal Entity Alignment*

Start in `code/`. If you have the archived density maps, the shortest route to a paper result is the fixed-evaluation command below. For another experiment, find its inputs and producer in the stage table. The repository-root README and requirements describe the earlier pipeline.

## Replaying the density analysis

```sh
python analysis/fixed_eval_density.py <A-stage-directory> <output-directory>
```

Supply the directory containing `raw/` with the original input masks and per-seed Row and Assignment maps. The script holds the evaluation sources fixed while changing the sources competing for targets. It prints the seed-paired changes and a row-identity check. It writes `fixed_eval.csv`, `fixed_eval_rows.tex` and `row_identity_check.json`. The full-gallery population and a block of sources are distinct evaluation sets.

## Inputs and paths

`lib/paths.py` resolves stage inputs and outputs from the script location. Relative command-line inputs are relative to the launch directory. The module supplies paths to sibling helpers and locally built ports. Run each entry as a Python script in its own process. The programs import packages from the project's Python environment. Install the repository's `requirements.txt` and use a suitable PyTorch/CUDA build for GPU entries.

| Setting | Default location | Contents |
| --- | --- | --- |
| `EA_SOURCE` | `local/source` under the repository | Original graph data, historical split/workload directories, reference exports and frozen states. Some development scripts also write generated manifests here. |
| `EA_WORK` | `local/work` | Generated model ports, working checkpoints, ladder embeddings, name features and graph/catalog caches. |
| `EA_ARTIFACTS` | `local/artifacts` | Experiment records and reports. Each stage has its own subdirectory. |
| `EA_STAGE_<NAME>` | `EA_ARTIFACTS/<name>` | Override one named stage, using the uppercase spelling in the variable. Both writers and readers use that directory. Use this to reference older folders in place. |
| `EA_UPSTREAM` | `local/upstream` | Local Git checkouts named `DESAlign` and `CDMEA`. |
| `EA_PROTOCOLS` | `lib/protocols` under `code/` | Experimental protocol configurations. File hashes identify the exact supplied bytes. |
| `EA_REFERENCES` | `EA_SOURCE/release_inputs.json` | Runtime reference file materialized from pinned public code. |

Set overrides before starting Python. The default `local/` is a sibling of `code/`. Direct an archived replay and a fresh computation to separate output directories when their recorded source or run manifests differ.

### Preparing the model code and reference inputs

Use clean DESAlign and CDMEA checkouts at the commits specified by their preparation scripts. The DESAlign GPU recipe uses the same pinned checkout as its CPU counterpart. From `code/`, run the recipes needed for your stage.

```sh
python lib/prepare_references.py
python lib/prepare_desalign_cpu.py
python lib/prepare_desalign_gpu.py
python lib/prepare_cdmea_cpu.py
```

The first command reads the pinned public source archive and creates the external reference file. For an offline run pass `--archive <original-github-source-zip>`. It restores the original archive pins, catalog seals and closed-gallery reference markers used by the plot. Use a fresh destination for this command. The model recipes verify the checkout revision and generate Python under `EA_WORK/ports`. They retain the upstream projects' licenses. Upstream projects are [DESAlign](https://github.com/wyy-code/DESAlign) and [CDMEA](https://github.com/sutaoyu/CDMEA).

### Reconstructing sealed identities

Place the released MMKB inputs under `EA_SOURCE/public_data/mmkb` and the original DESAlign datasets, including their image feature files, under `EA_SOURCE/public_data/desalign/selected/desalign_datasets`. With those inputs and the generated ports available, the following development-stage programs write the original reference lists locally.

```sh
python lib/entity_externality.py
python lib/desalign_crosskg.py --dataset FBYG15K/norm --block 0 --prepare-only
python lib/desalign_crosskg.py --dataset DBP15K/zh_en --block 0 --prepare-only
python lib/desalign_crosskg.py --dataset DBP15K/fr_en --block 0 --prepare-only
python lib/confirmatory_data.py
```

The first program writes `entity_v5/manifest.json`. The cross-graph program writes `desalign_v11/<dataset>_block0_manifest.json` with slashes in the dataset name replaced by underscores. The last program compares the recomputed ordered identity sequence to the corresponding manifest before writing identities and workloads under `confirmatory_v27`. For a historical replay, compare the generated seals with independently archived receipts. The public protocols retain experimental settings with internal workflow notes removed. Their file hashes differ from the original archived versions. For a historical replay, set `EA_PROTOCOLS` to the exact protocol files belonging to that run and keep the integrity checks enabled. Use separate output directories for newly generated records. The repository-root `settings.py` has its own serialization.

## Stage order and paper correspondence

Paths in the table refer to directories returned by `stage(name)` unless marked `SOURCE` or `WORK`. `<graph>`, `<seed>`, and `<budget>` are arguments from the registered schedule. The table groups independent experimental branches. A reader starting from a frozen artifact can enter at the stage that consumes it.

| Stage and entry from `code/` | Inputs | Outputs and next consumer | Paper location |
| --- | --- | --- | --- |
| Frozen representations — `python lib/export_frozen.py` | Original checkpoints, development score references and prepared graph features under SOURCE | `SOURCE/frozen_v27` embeddings and export checks for evaluation and scope analysis. `lib/confirmatory_eval.py` consumes the frozen workloads. | Experimental design, §V |
| Label budgets — `python label_ladder/ladder_queue.py`, then `python label_ladder/ladder_eval.py` and `python label_ladder/ladder_report.py` | Sealed identities, reproduction receipts, registered budgets, original and extension states | `label_ladder/raw/*_budget_plan.json` and eval records, `WORK/ladder/emb`, budget summaries. Strong and table stages read the same files. The optional queue extension uses `--five`. Set `EA_LADDER_DONE` to `WORK/ladder/five_finished` if running the evaluator with `--watch`. | §VI-B and label-budget supplement |
| Strong scorers — `python label_ladder/name_inputs.py` for DBP name inputs, then `python strong/train.py <graph> <seed> <budget>`, `python strong/evaluate.py <graph> <seed>`, `python strong/summarize.py baseline strong merge` | Budget plans, image/name features, translated names, original GloVe archive and frozen workloads | `strong/raw`, summaries, intervals and table rows for scorer and harm analyses. | §VI-B/C and strong-scorer supplement |
| Seed-balanced controls — `python tables/main_tables.py --replay`, `python tables/new_desalign.py controls`, `python tables/new_desalign.py des`, `python tables/train_cdmea.py --scratch <WORK>/seed_balance/cdmea`, `python tables/table4.py --new`, `python tables/merge_tables.py` | First-round score records, control/extension embeddings and candidate workloads. The CDMEA training entry requires its upstream data and training environment. | Records and aggregates under `tables/`, including the DES and CDMEA inputs used by map materialization. | Tables I and II, §VI-A/E |
| Row answers — `python row_answers/maps.py frozen`, repeat with `controls` and `cdmea`, then `python row_answers/measure.py` and `python row_answers/report.py` | Frozen, control and CDMEA mappings, gold identities and query masks | `row_answers/raw/maps`, per-query counts, `summary.csv`, `intervals.csv` and `table.tex`. The final report writes the row-answer column. | Table I, row-answer supplement |
| Candidate and scope runs — `lib/query_scope.py`, `scope_fr/scope.py`, `scope_cdmea/scope.py` and `scope_harm/scope_harm.py` | Graph scores, candidate lists, paired predicates, and CDMEA feature cache. Scope scripts expose per-mode commands via `--help`. | Per-block manifests, candidate maps, scope summaries and correctness breakdowns used by table, scale and price runs. | §VI-C/D/E, Table II |
| Graph prices — `python dp_local/graph_prices.py --only E2`, `python dp_local/check_reference.py`, `python dp_local/graph_prices.py --only E3`, `python dp_local/aggregate_prices.py E2`, `python dp_local/aggregate_prices.py E3` | Frozen scores, candidate files and archived scope maps from SOURCE | Certificate cells in `dp_local/raw`, `original_map_comparison.csv`, summaries and held-out query records. The float audit consumes the historical reference comparisons. | §VI-F, Table III |
| Whole-test-set units — `python scale/scale.py --sizes prepare`, `python scale/scale.py --sizes small`, `python scale/run_guarded.py`, `python scale/aggregate.py` | Graph preflight seals, frozen embeddings, graph caches and predicate definitions | `scale/raw` has graph/seed inputs for the density experiment and per-unit observations for scale aggregation. Guarded timing also requires the NVML environment expected by `scale/idle_guard.py`. | §VI-F, whole-test-set supplement |
| Anchors and density — `python round2/anchors/run_anchors.py`, `python round2/anchors/verify.py`, `python round2/A/run_A.py`, then `python round2/closed/run_closed.py` | Frozen baselines, row-answer table, graph preflight receipts and scale inputs. Verify the anchor status before starting A. The closed control reads A's full-gallery results. | The initial and continuation anchor receipts live under `anchors`. A writes maps, `A_fullscale.csv`, paired estimates and intervals. The closed control writes its separate paired comparison. | §VI-A, density figure and fixed-evaluation supplement |
| Density reporting — `analysis/fixed_eval_density.py <A-dir> <out-dir>`, `analysis/fig_density.py <fixed_eval.csv> <out.pdf>`, `analysis/make_density_table.py <A-dir> <out.tex>`, `analysis/check_monotone.py <A-dir>` | A maps for fixed evaluation, A metrics for the prefix table, public reference markers materialized above for the figure | Fixed-evaluation CSV and TeX rows, figure PDF, variable-evaluation table and direction counts. Pass only the A results directory to the table and monotonicity scripts. | §VI-A, density figure and supplement |
| Quantization — `python round2/B/audit.py` | Archived scopes, independent frozen source reference, graph-price and FR extension cells | Separate historical and FR-extension quantization CSVs, sensitivity cells and difference examples in `B/`. | §VI-F and quantization supplement |
| Product catalogs — `python dp_local/catalog_audit.py`, `python catalog/prepare_catalog.py`, `python catalog/run_catalog.py`, `python catalog/summarize_catalog.py`. Price joins use `python catalog/price_queries.py`. | Original catalog ZIPs under `WORK/catalog/data`, archived preflight and preregistration. The preparation stage combines the ZIPs and verified reference blocks to build `WORK/catalog/cache`. | `catalog_reference` holds block maps, `catalog` holds crossed-scorer summaries, and `price_queries` holds the SQL price-group and summary CSVs. | Table IV, §VI-H and catalog supplement |
| Retail images — `python lib/retail_scope.py` | Original retail metadata, images, features and fixed split. The top-level fetch and encode scripts describe the earlier data preparation. | Retail candidates, mappings, predicate masks and scope records under `SOURCE/revision_v53`. | §VI-G and retail supplement |

## Additional inputs for archived runs

* The ladder expects `reproduction/raw/seals.json` with a dataset field. Scale and A read `preflight/raw/seals.json` with a graph field. The catalog stage also checks `preflight/summary.csv` and `EA_ARTIFACTS/PREREGISTRATION.md`. Preserve the provenance and schema of each receipt.
* The anchor stage reads `anchors/PREREG.md`. The continuation verifier reads initial score receipts from `anchors/initial`, overridable with `EA_PRIOR_ANCHORS`. Frozen checkpoints, exported states, first-round metrics and signed-off inputs must come from their respective producers or archives.
* For B, set `EA_FROZEN_SCOPE_IMPL` and `EA_FROZEN_SCOPE_REFERENCE` to the archived Python implementation and its independently saved byte-identical reference. Defaults are `SOURCE/query_scope.py` and `dp_local/source_reference/query_scope.py`. Also make the frozen implementation's historical dependencies available in its run environment. The origin and byte checks run before decoding.
* The service timing and Map column require the measurement environments and timing archives described in the paper. Running the accuracy and density scripts produces their scientific metrics. Service timings and model training require their respective experiment environments.
