# Experiment code

Code for *How Candidate Sets, Scorer Quality, and Matching Scope Change Query Answers in Multimodal Entity Alignment*.
It covers the second-round experiments (label budgets, strong scorers, scope, price certificate, density,
quantization, catalogs). The earlier pipeline lives in the repository root and is described by the root README.

## Quick check: the density analysis

If you have the archived density maps (the stage directory that contains `raw/`):

```sh
python analysis/fixed_eval_density.py <A-stage-directory> <output-directory>
```

The script keeps the evaluated sources fixed and varies only the sources competing for targets. It prints one row per
setting and ends with `row identical in all 168 checks: True`. For FB--DB with 11,050 evaluated and 11,050 competing
sources the printed gains are identifier answers `+27.01 [+26.78,+27.15]` and row answers `+3.59 [+3.29,+3.96]`.
It writes `fixed_eval.csv`, `fixed_eval_rows.tex` and `row_identity_check.json`.

Related scripts, each taking the same A-stage directory:

| Script | Produces |
| --- | --- |
| `analysis/make_density_table.py <A-dir> <out.tex> [out.csv]` | table of every competing size, all sources scored |
| `analysis/check_monotone.py <A-dir>` | counts of rising and falling steps across sizes |
| `analysis/fig_density.py <fixed_eval.csv> <out.pdf>` | the density figure (needs `lib/prepare_references.py` to have been run once) |

## Setup

1. Python 3.12 and the packages pinned in the root `requirements.txt`, with a CUDA build of PyTorch for GPU stages.
2. Put DESAlign and CDMEA checkouts at the pinned commits under `local/upstream/DESAlign` and `local/upstream/CDMEA`
   ([DESAlign](https://github.com/wyy-code/DESAlign), [CDMEA](https://github.com/sutaoyu/CDMEA); both keep their own licenses). Then, from `code/`:

   ```sh
   python lib/prepare_references.py
   python lib/prepare_desalign_cpu.py
   python lib/prepare_desalign_gpu.py
   python lib/prepare_cdmea_cpu.py
   ```

   The three model recipes check the checkout revision and write ports under `local/work/ports`.
   `prepare_references.py` downloads the pinned public copy of this repository (or takes `--archive <zip>` offline) and
   writes a small reference file from constants already published in this code. Run it into a fresh location; it
   refuses to overwrite.
3. Run every script as its own process, for example `python label_ladder/ladder_train.py ...`. Each stage finds its
   siblings through `lib/paths.py`; no `PYTHONPATH` is needed.

### Where files go

`lib/paths.py` decides every input and output location. The default `local/` directory is a sibling of `code/`
(the root `.gitignore` excludes it, so its contents are never committed). Override with environment variables set
before starting Python:

| Variable | Default | Holds |
| --- | --- | --- |
| `EA_SOURCE` | `local/source` | original graph data, historical splits and workloads, frozen states |
| `EA_WORK` | `local/work` | generated ports, checkpoints, ladder embeddings, name features, caches |
| `EA_ARTIFACTS` | `local/artifacts` | experiment records; one sub-directory per stage |
| `EA_STAGE_<NAME>` | `EA_ARTIFACTS/<name>` | point one stage at an older folder, for example `EA_STAGE_PREFLIGHT` |
| `EA_UPSTREAM` | `local/upstream` | the `DESAlign` and `CDMEA` checkouts |
| `EA_PROTOCOLS` | `code/lib/protocols` | the protocol JSON files |
| `EA_REFERENCES` | `EA_SOURCE/release_inputs.json` | reference constants written by `prepare_references.py` |

Other overrides that exist in the code: `EA_FROZEN_SCOPE_IMPL` and `EA_FROZEN_SCOPE_REFERENCE` (stage B),
`EA_PRIOR_ANCHORS` (anchor verification), `EA_LADDER_DONE` (`ladder_eval.py --watch`).

### The protocol files

`lib/protocols/` holds the registered experiment settings. They are **edited copies**: internal workflow notes were
removed and the experimental settings were kept. Their file hashes therefore differ from the originals, and the
modules record those hashes in their outputs. To compare against a historical run, point `EA_PROTOCOLS` at that run's
exact files. Do not reformat a protocol file; the recorded hash would change.

### The sealed identity lists

To prepare the reference lists and workloads, place the MMKB inputs under `EA_SOURCE/public_data/mmkb` and the DESAlign
datasets (with image feature files) under `EA_SOURCE/public_data/desalign/selected/desalign_datasets`, then:

```sh
python lib/entity_externality.py
python lib/desalign_crosskg.py --dataset FBYG15K/norm --block 0 --prepare-only
python lib/desalign_crosskg.py --dataset DBP15K/zh_en --block 0 --prepare-only
python lib/desalign_crosskg.py --dataset DBP15K/fr_en --block 0 --prepare-only
python lib/confirmatory_data.py
```

`confirmatory_data.py` compares the recomputed identity order with those lists before writing identities and workloads.
Folder names such as `entity_v5`, `desalign_v11`, `confirmatory_v27` and `frozen_v27` are historical data-folder
names, kept so that archived results stay readable; they are not source versions.

## Stages, in order

Paths below are stage directories under `EA_ARTIFACTS` unless marked `SOURCE` or `WORK`.
You can enter at any stage whose inputs you already have.

| # | Stage | Commands (from `code/`) | Needs | Writes | Paper |
| --- | --- | --- | --- | --- | --- |
| 1 | Frozen representations | `lib/export_frozen.py` | trained checkpoints, prepared graph features | `SOURCE/frozen_v27` | §V |
| 2 | Label budgets | `label_ladder/ladder_queue.py`, then `ladder_eval.py`, `ladder_report.py` | sealed identities, budgets | `label_ladder/raw/`, `WORK/ladder/emb` | §VI-B, S1 |
| 3 | Strong scorers | `label_ladder/name_inputs.py` (DBP names), `strong/train.py <graph> <seed> <budget>`, `strong/evaluate.py <graph> <seed>`, `strong/summarize.py baseline strong merge` | budget plans, features, GloVe archive | `strong/raw`, summaries | §VI-B, S12 |
| 4 | Seed-balanced controls | `tables/main_tables.py --replay`, `tables/new_desalign.py controls` and `des`, `tables/train_cdmea.py --scratch <dir>`, `tables/table4.py --new`, `tables/merge_tables.py` | first-round scores, embeddings, workloads | `tables/` | Tables I, II |
| 5 | Row answers | `row_answers/maps.py frozen`, then `controls`, `cdmea`; `measure.py`; `report.py` | frozen, control and CDMEA mappings | `row_answers/raw`, `summary.csv`, `table.tex` | Table I, S15 |
| 6 | Scope experiments | `lib/query_scope.py`, `scope_fr/scope.py`, `scope_cdmea/scope.py`, `scope_harm/scope_harm.py` (modes via `--help`) | graph scores, candidate lists, predicates | per-block manifests and summaries | §VI-C to E, S3, S14 |
| 7 | Price certificate | `dp_local/graph_prices.py --only E2`, `dp_local/check_reference.py`, `graph_prices.py --only E3`, `dp_local/aggregate_prices.py E2` and `E3` | frozen scores, candidate files, scope maps | `dp_local/raw`, `heldout/`, summaries | §VI-F, S5, S6 |
| 8 | Whole test sets | `scale/scale.py --sizes prepare`, `--sizes small`, `scale/run_guarded.py`, `scale/aggregate.py` | preflight seals, frozen embeddings | `scale/raw` | S16 |
| 9 | Anchors, then density | `round2/anchors/run_anchors.py`, `verify.py`, `round2/A/run_A.py`, `round2/closed/run_closed.py` | frozen baselines, row-answer table, preflight receipts | anchor receipts; A: maps and paired estimates; closed control | §VI-A, S18 |
| 10 | Density reporting | `analysis/*.py` (see Quick check) | A directory | CSV, TeX rows, figure | §VI-A, S18 |
| 11 | Quantization audit | `round2/B/audit.py` | archived scopes, frozen reference implementation, price cells | quantization CSVs in `B/` | §VI-F, S5 |
| 12 | Product catalogs | `dp_local/catalog_audit.py`, `catalog/prepare_catalog.py`, `catalog/run_catalog.py`, `catalog/summarize_catalog.py`; price joins: `catalog/price_queries.py` | catalog ZIPs under `WORK/catalog/data` | `catalog_reference`, `catalog`, `price_queries` | Table IV, S11, S13 |
| 13 | Retail images | `lib/retail_scope.py` | retail metadata, images, features, split | `SOURCE/revision_v53` | §VI-G |

Stage 9 stops by itself when an anchor check fails and writes `BLOCKED.md`; fix the cause before restarting, because
the later experiments refuse to start while that file exists.
