# Example: a 200-model demonstration run

This folder holds a small end-to-end run of the pipeline and samples of its outputs. The run takes
the first 200 models (`global_rank` 1-200) of the production universe (7,361,656 AFDB v6 models:
the members of the Foldseek clusters with a representative pLDDT above 90 and an average pLDDT
above 85) and processes them as one batch, `b000`:

1. `afdb batch prepare` cuts the slice and writes the batch workspace;
2. `afdb batch run` downloads the CIF files from AlphaFold DB, parses them (per-model and
   per-residue metadata, DSSP), exports the active training models, their exclusions and the
   run provenance, writes the training shards and marks the batch COMPLETE;
3. `afdb batch run --retry-failed`, only if the batch recorded permanent failures, attempts
   them again and completes the batch again;
4. `afdb batch finalize` writes the dataset manifest;
5. `afdb split` assigns train/val/test by Foldseek cluster over the whole universe and audits the
   200 models for sequence leakage (MMseqs2) and structural similarity (Foldseek), then checks
   the fold_novel candidates without Foldseek's prefilter.

The CIF files were downloaded on 2026-10-30 with a development version of
afdb-curated-structures 0.2.0 and the default batch configs. The files here were regenerated
afterwards with the code of this repository, without new downloads (`source_commit` of
`dataset_manifest.json` is the release tag, `v0.2.0`): a fresh
`afdb batch prepare` and an `afdb batch run` on the CIF files and download state of that run (no
network: the download stage finds every file already downloaded), then `afdb batch finalize`
and `afdb split`. Everything here can be regenerated with [`run_demo.sh`](run_demo.sh). The
[PAE sample](#pae-sample-optional-step-4) comes from a separate 10-model batch.

## Reproduce

You need the environment of the repository (`environment.yml`: `afdb`, `mkdssp`, MMseqs2,
Foldseek), network access to AlphaFold DB (about 50 MB of CIF files) and the universe directory
`OUT` written by `afdb select`, `afdb members` and `afdb universe` (see
[docs/OPERATIONS.md](../docs/OPERATIONS.md)). From the repository root:

```bash
AFDB_UNIVERSE=OUT/afdb_production_model_universe_avgplddt_gt85.parquet \
    bash examples/run_demo.sh afdb_demo
```

The script writes the workspace `afdb_demo/` (ignored by git), logs every command to
`afdb_demo/logs/` and records wall times and exit codes in `afdb_demo/logs/timings.tsv`. Its
header lists the variables it reads (`AFDB_UNIVERSE_MANIFEST`, `MMSEQS`, `FOLDSEEK`,
`AFDB_THREADS`, `AFDB_ACCEPT_TRANSIENT`, ...). It runs these commands:

```bash
OUT=path/to/universe          # afdb_production_model_universe_avgplddt_gt85.parquet, production_universe_manifest.json
WORK=afdb_demo
afdb batch prepare --universe "$OUT/afdb_production_model_universe_avgplddt_gt85.parquet" \
    --batch-id b000 --rank-start auto --count 200 --workspace-root "$WORK"
afdb batch run --batch-root "$WORK/b000"
# Only if $WORK/b000/batch_manifest.json has permanent_failures.total > 0
# (add --accept-transient-failures to keep the transient ones left after it as exclusions):
afdb batch run --batch-root "$WORK/b000" --retry-failed
afdb batch finalize --batch-manifest "$WORK/b000/batch_manifest.json" \
    --production-universe-manifest "$OUT/production_universe_manifest.json" \
    --output "$WORK/dataset_manifest.json" --source-commit "$(git rev-parse --short HEAD)"
afdb split --universe "$OUT/afdb_production_model_universe_avgplddt_gt85.parquet" \
    --out "$WORK/split" --batch-root "$WORK/b000" --mmseqs mmseqs --foldseek foldseek
```

Permanent download failures come in two classes (see
[docs/OPERATIONS.md](../docs/OPERATIONS.md#download-failure-classes)). A *definitive* one (HTTP
404 or 410, or no such model or version in the AlphaFold DB API) becomes an exclusion and the
batch completes, as does a parse failure. A *transient* one (a spent HTTP 429 budget, 5xx,
timeouts...) does not show that the model is absent: `afdb batch run` then leaves the batch
uncompleted and exits with code 3, and the script retries the failures once; any transient
failure left after the retry stops it, unless `AFDB_ACCEPT_TRANSIENT=1` accepts them as
exclusions. `batch_manifest.json` counts the failures by class and reason in
`permanent_failures`.

The same universe gives the same 200 models: `batch_manifest.json` records the fingerprint of the
slice (`universe.sha256`) and `dataset_manifest.json` the sha256 of the universe manifest. Two
runs of the same batch write byte-identical files in `final/`, except `provenance.parquet`.

## Measured numbers

WSL2 (Ubuntu 22.04) on a 20-thread machine, default settings: 2 download connections, 8 parse
workers, 8 split threads. The download was measured on 2026-10-30 by an earlier version of the
script, which ran the download stage by itself (`afdb step3 download-cif`, from the batch root)
before `afdb batch run`; the other rows are those of the regeneration.

| Step | Wall time | Exit code |
|---|---:|---:|
| `afdb batch prepare` | 13 s | 0 |
| `afdb step3 download-cif` (2026-10-30) | 197.4 s | 0 |
| `--retry-failed` | not needed | - |
| `afdb batch run` (download resume, parse, export, compact, complete) | 53 s | 0 |
| `afdb batch finalize` | 1 s | 0 |
| `afdb split` (audit rounds and fold_novel check) | 22 s | 0 |

- **Download**: 200 of 200 CIF files (48.7 MB) by direct download, about 1 file/s. AlphaFold DB
  answered HTTP 429 four times; the shared cooldowns added up to 99.8 s and each of the 4 requests
  succeeded on retry. 0 permanent failures (`permanent_failures.download_classes`: 0 definitive,
  0 transient), 0 API fallbacks, so no `--retry-failed`.
- **Batch**: requested 200 = active 200 + excluded 0. Parse: 200 `PARSED_OK`, 0 with warnings,
  0 failures; DSSP succeeded for all 200. No model has a mean pLDDT below the training threshold
  of 70 (`LOW_MODEL_PLDDT`): the lowest is 72.5, the median 91.8. All 200 are single-chain models
  of 56 to 1,018 residues (median 210) from 186 Foldseek clusters. **Exclusion reasons: none**;
  the exclusions table is empty and is kept for its schema. One training shard of 200 models.
  The parse took 0.15 to 0.62 s per model (median 0.23 s, `provenance.parquet`), with DSSP 4.0.4;
  see [docs/OPERATIONS.md](../docs/OPERATIONS.md#secondary-structure-dssp) for the DSSP 4.5.8 of
  `environment.yml`.
- **Workspace**: 60 MB, of which 48 MB are the CIF files.

**Split.** The cluster assignment covers the whole universe (seed 20261030, fractions
0.90/0.05/0.05, 55 strata):

| Split | Clusters | Models |
|---|---:|---:|
| train | 182,827 | 6,638,846 |
| val | 10,154 | 357,697 |
| test | 10,157 | 365,113 |
| total | 203,138 | 7,361,656 |

The audit searched the 18 val/test models of the batch against its 182 train models:

| Split | Audited clusters | Audited models | Moved to train |
|---|---:|---:|---:|
| train | 172 | 182 | - |
| val | 9 | 11 | 0 |
| test | 5 | 7 | 0 |

- 1 round, converged. MMseqs2 found no hit at E-value <= 1e-3, so no sequence leak and no moved
  cluster.
- In the round, Foldseek (TM-align mode, default prefilter) found 1,158 alignments to train, 63
  of them structural hits (TM-score >= 0.5) from 16 of the 18 val/test models.
- The **fold_novel check** then aligned the models of the 2 clusters left without a hit at 0.5
  (one val, one test model) with all 182 train models without prefilter (`--exhaustive-search
  1`): 364 alignments in 2.2 s. The test model AF-A0A961UBC6-F1 reaches TM-scores of 0.528 and
  0.508 (normalised by its own length) with two train models that the prefilter had missed, so
  its cluster is seq_novel, not fold_novel. The two pairs are in `leakage_pairs.tsv` with
  `search` `exhaustive` (65 structural pairs in all, none enforced: `--structure-action
  report`).
- Highest TM-score to train: median 0.70 for val (0.45-0.81), 0.64 for test (0.50-0.73).

Tiers of the held-out clusters (models in parentheses):

| | fold_novel | seq_novel | unaudited |
|---|---:|---:|---:|
| val | 1 (1) | 8 (10) | 10,145 |
| test | 0 (0) | 5 (7) | 10,152 |

The tier of the val fold_novel cluster (model AF-C2MB13-F1, best TM-score 0.45 to train) rests on
the exhaustive check, and so does that of the test cluster the check made seq_novel; the other
12 seq_novel clusters rest on hits of the round (`tier_search`, `tiers.searches`).

**These tiers are provisional.** The audit searched 182 of the 6,638,846 train models of the
universe (`tiers.train_coverage.universe_train_model_fraction` 2.7e-5; 172 of 182,827 train
clusters, 9.4e-4), so "fold_novel" only means no hit among those 182 models; almost every
held-out cluster of the universe is still unaudited. `split_manifest.json` says so
(`tiers.scope` `audited_batches`, `tiers.provisional` true, `tiers.train_coverage`), and so do
`model_split.parquet` and `cluster_split.parquet` (`tier_provisional`). Run with
`--dataset-manifest dataset_manifest.json` instead of `--batch-root`, the same audit gives the
same tiers with scope `dataset` and not provisional, because this dataset is exactly this one
batch: they are final for training on these 182 train models only.

## Files

The layout follows the workspace: `b000/` is the batch root, the rest sit at the workspace root.

| File | Content |
|---|---|
| [`run_demo.sh`](run_demo.sh) | the script that reproduces the run |
| [`b000/batch_manifest.json`](b000/batch_manifest.json) | the batch after `afdb batch run`: `status` COMPLETE, `global_rank_start`/`_end`, `requested_count`, `excluded_count`, `training_model_count`, `universe` and `active_universe` fingerprints, `download_summary`, `parse_summary`, `permanent_failures` (`download`, `parse`, `total`, `download_classes`: definitive and transient counts and reasons, `transient_accepted`), `min_model_plddt`, the production universe it was cut from (fingerprint, sha256 and `production_universe_path`, relative to the batch root), the relative paths and `hashes` (sha256) of the final artifacts |
| [`b000/final/afdb_cif_only_model_metadata_compact.csv`](b000/final/afdb_cif_only_model_metadata_compact.csv) | one row per active model (all 200), decompressed from `afdb_cif_only_model_metadata_compact.csv.gz`. Identity: `model_id`, `accession`, `model_version`, `model_start`, `model_end`, `model_length`; cluster: `rep_id` (Foldseek representative), `n_members`, `rep_plddt`, `avg_plddt`; parse: `cif_parse_status`, `cif_n_chains`, `cif_structural_scope_class`, `cif_backbone_complete_fraction`, `cif_has_intrachain_breaks`; confidence: `cif_plddt_mean`, `_median`, `_min`, `_q05`, `_q10`, the fractions per pLDDT band and the low-pLDDT spans and tails; geometry: `cif_ca_radius_of_gyration`, `cif_ca_max_pairwise_distance`, `cif_ca_contact_density` (CA-CA contacts within 8 A per residue, \|i - j\| >= 3) and per CASP range `cif_short_range_contact_density` (6-11), `cif_medium_range_contact_density` (12-23), `cif_long_range_contact_density` (>= 24), with CA atoms where CASP uses CB; DSSP: `cif_dssp_fraction_helix`, `_strand`, `_coil`, `cif_dssp_status`; `final_status` |
| [`b000/final/cif_only_exclusions.parquet`](b000/final/cif_only_exclusions.parquet) | one row per excluded model: the model record, `download_state` and error, `cif_parse_state`/`_status`/`_reason_codes` and error, `exclusion_stage` (download, parse, training_policy) and `exclusion_reason` (for example `LOW_MODEL_PLDDT`). Empty in this run, with the schema of a non-empty table (text columns of type string) |
| [`b000/final/provenance.parquet`](b000/final/provenance.parquet) | the run provenance of the parse, kept out of the published metadata so that two runs give the same files: one row per requested model with `model_id`, `cif_parsed_at_utc`, `cif_parse_elapsed_seconds` and the CIF paths `cif_discovered_path` and `cif_expected_raw_path`, relative to the batch root |
| [`b000/final/training_backbone_manifest.json`](b000/final/training_backbone_manifest.json) | the training shards: per shard `path`, `row_count`, `sha256`, `global_rank_first`/`_last`; `active_universe`, `canonical_order` (by `global_rank`), dtypes |
| [`b000/final/training_backbone_shards/backbone-00000.first20.parquet`](b000/final/training_backbone_shards/backbone-00000.first20.parquet) | **truncated**: the first 20 of the 200 rows of `backbone-00000.parquet`, in training order. One row per model with per-residue lists: `residue_letters_1`, `residue_names_3`, `chain_ids`, `label_seq_ids`, `auth_seq_ids`, `plddt` (float32), `n_coords`, `ca_coords`, `c_coords`, `o_coords` (float32 x, y, z in A), `atom_masks`, `backbone_complete_mask`, `segment_ids`, `phi`, `psi`, `omega`, `dssp_ss8` |
| [`dataset_manifest.json`](dataset_manifest.json) | `afdb batch finalize`: `requested_total`, `active_total`, `excluded_total`, `min_model_plddt`, the download failures (definitive and accepted transient: `download_failures`, `batches_with_accepted_transient_failures`), the batches with their `batch_root`, rank intervals and fingerprints, every training shard with its sha256, `global_active_universe`, the universe manifest sha256 and `source_commit`; every path relative to the manifest's directory |
| [`split/model_split.parquet`](split/model_split.parquet) | one row per audited model: `split`, `initial_split`, `rep_id`, `batch_id`, `batch_root` (relative to `split/`); best sequence hit to train (`seq_max_id_to_train`, `seq_best_qcov`, `seq_best_tcov`, `seq_best_target`) and best structural hit (`struct_max_tm_to_train`, `struct_best_qtm`, `struct_best_ttm`, `struct_best_target`, `struct_best_search`: prefilter or exhaustive, `struct_hit_to_train`), null when there is none; `val_tier`, `test_tier`, `tier_provisional` |
| [`split/split_manifest.json`](split/split_manifest.json) | the parameters of the assignment and of the audit (the fold_novel check under `audit.structure.fold_novel_check`), tool names, versions and arguments, rounds, counts per split before (`initial`) and after (`final`) the audit, the audited val/test models with a structural hit to train (`audit.similarity`), and the tiers: counts, `scope`, `provisional`, `train_coverage`, `fold_novel_check`, `searches`; output hashes. Paths relative to `split/`. The rules are in [docs/OPERATIONS.md](../docs/OPERATIONS.md#split-tiers-and-their-sensitivity) |
| [`split/leakage_pairs.tsv`](split/leakage_pairs.tsv) | every pair at or above its threshold: `round`, `kind` (sequence or structure), `search` (prefilter for the rounds, exhaustive for the fold_novel check), `enforced`, `query`, `query_rep_id`, `query_split`, `target`, `target_rep_id`, `score`, `identity`, `qcov`, `tcov`, `qtmscore`, `ttmscore`. Here 65 structure pairs (63 of round 1, 2 of the check), none enforced |
| [`pae/step4c_pae_metadata.csv`](pae/step4c_pae_metadata.csv) | PAE metrics of 10 models, see below |
| [`pae/AF-A0A401H930-F1-predicted_aligned_error_v6.json.gz`](pae/AF-A0A401H930-F1-predicted_aligned_error_v6.json.gz) | the AlphaFold DB PAE file of AF-A0A401H930-F1 (252 residues), gzip-compressed as `afdb step4 download-pae` stores it: `predicted_aligned_error` (252 x 252, A) and `max_predicted_aligned_error` |

Not included, to keep the folder small: the CIF files, the full metadata Parquet, the full
training shard (3.5 MB), `cluster_split.parquet` (1.8 MB, every cluster of the universe; its val
and test clusters carry `val_tier`/`test_tier` with `tier_search`, `tier_scope`,
`tier_provisional` and `tier_audited_train_fraction`), the state databases, configs and reports,
and `moved_clusters.tsv` (header only in this run).

How the samples differ from the files of the run:

- No path was rewritten. The code writes paths relative to the batch root (`batch_manifest.json`,
  `provenance.parquet`), to the dataset manifest's directory (`dataset_manifest.json`) or to the
  split output directory (`split/`), and names MMseqs2 and Foldseek without their path. The
  universe directory of the run sat next to the workspace, as `../universe_official`, so the
  universe paths of the manifests do not resolve inside this folder; they are provenance only
  (the universe is matched by fingerprint and sha256).
- Hashes, sizes and row counts in the manifests describe the files of the run. The exclusions
  table, `provenance.parquet` and `training_backbone_manifest.json` are unchanged (their sha256
  match `batch_manifest.json`), and so are `model_split.parquet` and `leakage_pairs.tsv` (their
  sha256 match `split_manifest.json`); the compact CSV is decompressed (the manifest hashes the
  `.csv.gz`) and the training shard truncated.

`tests/unit/test_examples.py` checks that these files parse, that their columns are the ones the
code writes, that they agree with the manifests and that they hold no absolute home path.

## PAE sample (optional step 4)

`pae/` comes from a separate batch of the first 10 models of the universe (`global_rank` 1-10,
all of them also in the 200 above), run with `afdb batch prepare --count 10`, `afdb batch run`
and `afdb batch pae --yes` (see [docs/OPERATIONS.md](../docs/OPERATIONS.md#pae-optional-step-4));
the 200-model demo did not download PAE. Its PAE files were downloaded by development version
0.1.0; `step4c_pae_metadata.csv` was regenerated from them with the code of release 0.2.0 by an offline
`afdb batch pae --yes` that served the stored files to the downloader instead of AlphaFold DB.

`step4c_pae_metadata.csv` (the CSV export of `data/parquet/step4c_pae_metadata.parquet`) has one
row per model:

- download record: `step4b_local_path` (relative to the batch root), `step4b_gzip_bytes`,
  `step4b_gzip_sha256`, `step4b_raw_bytes`, `step4b_raw_sha256`, `step4b_pae_n_res`,
  `step4b_max_pae`, `step4b_download_state`;
- parse state and provenance: `pae_parse_state`, `step4c_generation_id` (the sha256 of the parser
  version and the models of its shard generation, the same for every run),
  `pae_parse_reason_code`, the schema versions and fingerprints, `step4c_pipeline_version`; no
  parse times, which stay in the shards and the parse state;
- metrics: `pae_n_res`, `pae_mean`, `pae_std`, `pae_min`, `pae_max_observed`, the quantiles
  `pae_q05` to `pae_q99`, `fraction_pae_le_{2,5,10,15,20,25,30}`, the off-diagonal fractions,
  `pae_upper_triangle_mean`/`pae_lower_triangle_mean`, nine sequence-separation bands
  (`pae_sep_0_*` to `pae_sep_192_plus_*`: count, mean, std, min, max, fractions <= 5, 10, 15,
  20 A) and the long-range block `pae_long_range_*` (|i - j| >= 24, the CASP long range of the
  contact columns).

The 10 models have 85 to 519 residues and a mean PAE of 2.8 to 6.5 A.

## Data license and attribution

[NOTICE](../NOTICE) states the license of this folder and of `tests/data/`. The structures,
metadata and PAE values in this folder are derived from
[AlphaFold DB](https://alphafold.ebi.ac.uk) data, available under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The PAE JSON file is the AlphaFold DB
file, gzip-compressed; the other files were computed from the AlphaFold DB mmCIF files by this
pipeline (parsed, summarized, filtered and, for the training shard, truncated). The cluster
assignments (`rep_id`, `n_members`, `rep_plddt`, `avg_plddt`) come from the AlphaFold DB Foldseek
clusters.

- Varadi, M. et al. AlphaFold Protein Structure Database in 2024: providing structure coverage
  for over 214 million protein sequences. *Nucleic Acids Research* 52, D368-D375 (2024).
- Jumper, J. et al. Highly accurate protein structure prediction with AlphaFold. *Nature* 596,
  583-589 (2021).
- Barrio-Hernandez, I. et al. Clustering predicted structures at the scale of the known protein
  universe. *Nature* 622, 637-645 (2023).
