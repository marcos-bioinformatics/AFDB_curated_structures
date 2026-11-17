# Example: a 200-model run

This folder holds a small end-to-end run of steps 4 and 5 of the pipeline and samples of its
outputs. The run takes the first 200 models (`global_rank` 1-200) of the universe capped at one
model per cluster (`afdb universe --max-members-per-cluster 1`: 203,138 AFDB v6 models, one per
Foldseek cluster with a representative pLDDT above 90 and an average pLDDT above 85) and
processes them as one batch, `b000`:

1. `afdb batch prepare` cuts the slice and writes the batch workspace;
2. `afdb batch import` imports the CIF files already at hand (here all of them);
3. `afdb batch run` downloads the other CIF files from AlphaFold DB, parses them (per-model and
   per-residue metadata, DSSP), exports every model that parses cleanly, the exclusions and the
   run provenance, writes the training shards and marks the batch COMPLETE;
4. `afdb batch finalize` selects the models with a mean pLDDT of at least 70 and writes the
   dataset manifest and the selected models.

The run, and the universe, were made on 2026-11-17 with the code of the commit that follows
`9a2fe2c` (`source_commit` `9a2fe2c`), the environment of `environment.yml` and the default batch
configs. The 200 CIF files were imported from earlier runs of the same slice, which had
downloaded them from AlphaFold DB (195 with commit a0a7202, 5 with a development version of this
code), so nothing was downloaded. Imported or downloaded, a v6 file gives the same outputs in `final/`. The
[PAE sample](#pae-sample-optional-step-4) comes from a separate 10-model batch.

## Reproduce

You need the environment of the repository (`environment.yml`: `afdb`, `mkdssp`), network
access to AlphaFold DB (26 MB of CIF files for these 200 models) and the universe
directory `OUT` written by `afdb select`, `afdb members` and `afdb universe
--max-members-per-cluster 1` (see the [README](../README.md#the-pipeline)). From the repository
root:

```bash
AFDB_UNIVERSE=OUT/afdb_production_model_universe_avgplddt_gt85_k1.parquet \
AFDB_UNIVERSE_MANIFEST=OUT/production_universe_manifest_k1.json \
    bash examples/run_demo.sh afdb_demo
```

The script runs `afdb batch prepare`, `afdb batch run` (and `--retry-failed` once if the batch
recorded permanent failures) and `afdb batch finalize`, writes the workspace `afdb_demo/` (ignored
by git), logs every command to `afdb_demo/logs/` and records wall times and exit codes in
`afdb_demo/logs/timings.tsv`. Its header lists the variables it reads. To use CIF files you
already have, run `afdb batch import --batch-root afdb_demo/b000 --from DIR` between the prepare
and the run.

Permanent download failures come in two classes (see
[docs/OPERATIONS.md](../docs/OPERATIONS.md#download-failure-classes)). A *definitive* one (HTTP
404 or 410, or no such model or version in the AlphaFold DB API) becomes an exclusion and the
batch completes, as does a parse failure. A *transient* one (a spent HTTP 429 budget, 5xx,
timeouts...) does not show that the model is absent: `afdb batch run` then leaves the batch
uncompleted and exits with code 3, and the script retries the failures once; any transient
failure left after the retry stops it, unless `AFDB_ACCEPT_TRANSIENT=1` accepts them as
exclusions.

The same universe gives the same 200 models: `batch_manifest.json` records the fingerprint of the
slice (`universe.sha256`) and `dataset_manifest.json` the sha256 of the universe manifest. Two
runs of the same batch write byte-identical files in `final/`, except `provenance.parquet`.

## Measured numbers

Linux on a 32-thread machine, default settings: 2 download connections, 8 parse workers.

| Step | Wall time | Exit code |
|---|---:|---:|
| `afdb batch prepare` | 0.5 s | 0 |
| `afdb batch import` (200 files) | 0.9 s | 0 |
| `afdb batch run` (no download; parse, export, compact, complete) | 13.3 s | 0 |
| `afdb batch finalize` | 0.3 s | 0 |

- **Download**: none, every file was imported; 0 permanent failures. The earlier run that
  downloaded 5 of them (0.9 MB) took 2.2 s, without HTTP 429. A run that downloads all
  200 takes a few minutes: the first 200 models of the uncapped universe, 48.7 MB, took 234 s.
- **Batch**: requested 200 = active 200 + excluded 0. Parse: 200 `PARSED_OK`, DSSP succeeded for
  all 200, 0.04 to 0.26 s per model (median 0.06 s, `provenance.parquet`). All 200 are
  single-chain models of 40 to 1,110 residues (median 97), one per cluster (197 of them the
  representative). **Exclusion reasons: none**; the exclusions table is empty and is kept for its
  schema. One training shard of 200 models.
- **Selection**: every model has a mean pLDDT of at least 90 (median 93.2), so all 200 pass the
  default threshold of 70; `--min-model-plddt 92` would keep 130 and 95 would keep 50.
- **Workspace**: 31 MB, of which 26 MB are the CIF files.

For the 195 models it shares with the run of commit a0a7202, the metadata is the same, column by
column, as in that run; the current code only adds `coordinates_version`.

## Files

The layout follows the workspace: `b000/` is the batch root, the rest sit at the workspace root.

| File | Content |
|---|---|
| [`run_demo.sh`](run_demo.sh) | the script of the run, without the import |
| [`b000/batch_manifest.json`](b000/batch_manifest.json) | the batch after `afdb batch run`: `status` COMPLETE, `global_rank_start`/`_end`, `requested_count`, `excluded_count`, `active_model_count`, `export_contract_schema`, `universe` and `active_universe` fingerprints, `download_summary`, `parse_summary`, `permanent_failures` (`download`, `parse`, `total`, `download_classes`: definitive and transient counts and reasons, `transient_accepted`), `coordinates_versions`, the production universe it was cut from (fingerprint, sha256 and `production_universe_path`, relative to the batch root), the relative paths and `hashes` (sha256) of the final artifacts |
| [`b000/final/afdb_cif_only_model_metadata_compact.csv`](b000/final/afdb_cif_only_model_metadata_compact.csv) | one row per active model (all 200), decompressed from `afdb_cif_only_model_metadata_compact.csv.gz`. Identity: `model_id`, `accession`, `model_version`, `coordinates_version`, `model_start`, `model_end`, `model_length`; cluster: `rep_id` (Foldseek representative), `n_members`, `rep_plddt`, `avg_plddt`; parse: `cif_parse_status`, `cif_n_chains`, `cif_structural_scope_class`, `cif_backbone_complete_fraction`, `cif_has_intrachain_breaks`; confidence: `cif_plddt_mean`, `_median`, `_min`, `_q05`, `_q10`, the fractions per pLDDT band and the low-pLDDT spans and tails; geometry: `cif_ca_radius_of_gyration`, `cif_ca_max_pairwise_distance`, `cif_ca_contact_density` (CA-CA contacts within 8 A per residue, \|i - j\| >= 3) and per CASP range `cif_short_range_contact_density` (6-11), `cif_medium_range_contact_density` (12-23), `cif_long_range_contact_density` (>= 24), with CA atoms where CASP uses CB; DSSP: `cif_dssp_fraction_helix`, `_strand`, `_coil`, `cif_dssp_status`; `final_status` |
| [`b000/final/cif_only_exclusions.parquet`](b000/final/cif_only_exclusions.parquet) | one row per excluded model: the model record, `download_state` and error, `cif_parse_state`/`_status`/`_reason_codes` and error, `exclusion_stage` (download or parse) and `exclusion_reason`. Empty in this run, with the schema of a non-empty table (text columns of type string) |
| [`b000/final/provenance.parquet`](b000/final/provenance.parquet) | the run provenance of the parse, kept out of the published metadata so that two runs give the same files: one row per requested model with `model_id`, `cif_parsed_at_utc`, `cif_parse_elapsed_seconds` and the CIF paths `cif_discovered_path` and `cif_expected_raw_path`, relative to the batch root |
| [`b000/final/training_backbone_manifest.json`](b000/final/training_backbone_manifest.json) | the training shards: per shard `path`, `row_count`, `sha256`, `global_rank_first`/`_last`; `active_universe`, `canonical_order` (by `global_rank`), dtypes |
| [`b000/final/training_backbone_shards/backbone-00000.first20.parquet`](b000/final/training_backbone_shards/backbone-00000.first20.parquet) | **truncated**: the first 20 of the 200 rows of `backbone-00000.parquet`, in training order. One row per model with per-residue lists: `residue_letters_1`, `residue_names_3`, `chain_ids`, `label_seq_ids`, `auth_seq_ids`, `plddt` (float32), `n_coords`, `ca_coords`, `c_coords`, `o_coords` (float32 x, y, z in A), `atom_masks`, `backbone_complete_mask`, `segment_ids`, `phi`, `psi`, `omega`, `dssp_ss8` |
| [`dataset_manifest.json`](dataset_manifest.json) | `afdb batch finalize`: `requested_total`, `active_total`, `excluded_total`, `min_model_plddt`, `selected_total` and `selected_models` (path, sha256 and fingerprint of the file below), the download failures (definitive and accepted transient: `download_failures`, `batches_with_accepted_transient_failures`), the batches with their `batch_root`, rank intervals, fingerprints and `selected_count`, every shard with its sha256 (`shards`, every active model), `global_active_universe`, the universe manifest sha256 and `source_commit`; every path relative to the manifest's directory |
| [`dataset_manifest_models.parquet`](dataset_manifest_models.parquet) | the dataset: the selected models, in the order of the training shards: `model_id`, `coordinates_version`, `rep_id`, `cif_plddt_mean`, `batch_id`, `shard` (the training shard, relative to the manifest) and `shard_row` |
| [`pae/step4c_pae_metadata.csv`](pae/step4c_pae_metadata.csv) | PAE metrics of 10 models, see below |
| [`pae/AF-A0A401H930-F1-predicted_aligned_error_v6.json.gz`](pae/AF-A0A401H930-F1-predicted_aligned_error_v6.json.gz) | the AlphaFold DB PAE file of AF-A0A401H930-F1 (252 residues), gzip-compressed as `afdb batch pae` stores it: `predicted_aligned_error` (252 x 252, A) and `max_predicted_aligned_error` |

Not included, to keep the folder small: the CIF files, the full metadata Parquet, the full
training shard (1.9 MB), the state databases, configs and reports.

How the samples differ from the files of the run:

- No path was rewritten. The code writes paths relative to the batch root (`batch_manifest.json`,
  `provenance.parquet`) or to the dataset manifest's directory (`dataset_manifest.json`,
  `dataset_manifest_models.parquet`). The universe directory of the run sat next to the
  workspace, as `../universe`, so the universe paths of the manifests do not resolve inside
  this folder; they are provenance only (the universe is matched by fingerprint and sha256).
- Hashes, sizes and row counts in the manifests describe the files of the run. The exclusions
  table, `provenance.parquet`, `training_backbone_manifest.json` and
  `dataset_manifest_models.parquet` are unchanged (their sha256 match the manifests); the compact
  CSV is decompressed (the manifest hashes the `.csv.gz`) and the training shard truncated.

`tests/unit/test_examples.py` checks that these files parse, that their columns are the ones the
code writes, that they agree with the manifests and that they hold no absolute home path.

## PAE sample (optional step 4)

`pae/` comes from a separate batch of the first 10 models of the uncapped universe
(`global_rank` 1-10), run with `afdb batch prepare --count 10`, `afdb batch run`
and `afdb batch pae --yes` (see [docs/OPERATIONS.md](../docs/OPERATIONS.md#pae-optional-step-4));
the 200-model run did not download PAE. Its 10 PAE files were downloaded from AlphaFold DB on
2026-11-12 with the code of this repository.

`step4c_pae_metadata.csv` is the CSV export of `data/parquet/step4c_pae_metadata.parquet`: one row
per model of the batch, every column of the table except the two per-residue profiles
(`row_mean_pae`, `column_mean_pae`, float32 lists in the Parquet file only). Here every model is
eligible and `pae_status` is `OK`:

- `model_id`, `model_version`, `pae_status` and `pae_reason` (null for `OK`), `pae_n_res`,
  `pae_json_sha256` (the AlphaFold DB file as downloaded);
- the off-diagonal entries: `pae_offdiag_mean`, `_std`, `_max`, the quantiles `pae_offdiag_q10`
  to `_q99` and `fraction_offdiag_pae_le_{5,10,15,20}`; `pae_upper_lower_mean_difference`;
- by sequence separation, the CASP ranges of the contact columns: `pae_sep_3_5_*`,
  `pae_sep_6_11_*` and `pae_sep_12_23_*` (mean, std, fractions <= 5 and 10 A), and the long range
  `pae_long_range_*` (|i - j| >= 24: mean, std, `q25`, `median`, `q75`, fractions <= 5, 10, 15,
  20 A).

[docs/OPERATIONS.md](../docs/OPERATIONS.md#pae-optional-step-4) defines every column. The 10
models have 85 to 519 residues and a mean off-diagonal PAE of 2.8 to 6.5 A.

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
