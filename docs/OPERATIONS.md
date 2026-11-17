# Operations

How to run the pipeline in production batches: the batch lifecycle, what resume and retry do,
the download rate-limit policy, disk sizing and the optional PAE step. `afdb <command> --help`
documents every option, and [COLUMNS.md](COLUMNS.md) every column of the model metadata and of
the backbone rows.

## Environment

```bash
conda env create -f environment.yml    # Python 3.11, pinned dependencies, mkdssp
conda activate afdb
pip install -e .
```

`environment.yml` is the validated environment: every Python dependency and the external tools
(DSSP 4.5.8) at the exact versions the test suite passes
with, the Python packages from conda-forge so that they load the environment's own `libstdc++`
(see the comment at its top). `pyproject.toml` declares compatible ranges instead (the tested
versions as lower bounds) and Python 3.11 or 3.12: the suite also passes on Python 3.12, with
the same versions except PyYAML 6.0.3. Outside conda, `pip install -e .` plus a DSSP >= 4 `mkdssp` on
`PATH` (for example `apt install dssp`) is enough for the whole pipeline, the optional PAE step
included. For development, `pip install -e '.[dev]'` adds pytest and ruff: `pytest`,
`ruff format --check` and `ruff check` must pass. GitHub Actions runs the three on pushes to
`main` and on pull requests (`.github/workflows/ci.yml`), in the `environment.yml` environment;
the tests need no network.

## Production universe

Three commands build the ranked universe from the AFDB clusters v6 files (file 2, the cluster
summary, and file 1, the members) and `accession_ids.csv`. They write into one output
directory; each refuses to overwrite its outputs and checks the sha256 of what the previous one
wrote.

```bash
afdb select   --source-dir SRC --downloaded-on 2026-10-30 --output-dir OUT
afdb members  --source-dir SRC --output-dir OUT --temp-dir TMP --memory-limit 8GB
afdb universe --output-dir OUT --accessions accession_ids.csv \
              --source-commit "$(git rev-parse --short HEAD)" --temp-dir TMP --memory-limit 8GB
```

The universe Parquet (`afdb_production_model_universe_avgplddt_gt85.parquet` with the default
gates) is the input of every batch; `production_universe_manifest.json` is needed again by
`afdb batch finalize`. The rules, with the manifest fields that count what each one did:

- **Clusters.** `afdb select` keeps the clusters of file 2 whose representative pLDDT is above R
  and whose average pLDDT is above A, both strict (90 and 85 by default; `cluster_filter`).
- **Members.** `afdb members` takes the cluFlag 1 rows of file 1 of those clusters (in v6,
  cluFlag 1 means clustered in AFDB clusters by Foldseek, 2 clustered in AFDB50 by MMseqs2 only)
  and drops exact duplicate rows (`exact_duplicate_membership_count`). nMem of file 2 is audited
  against them, not enforced: `nmem_audit` compares, per selected cluster, nMem with its cluFlag
  1 rows (`flag1_rows`) and with its distinct members (`distinct_members`); since the upstream
  correction of cluFlag on 2026-08-10 they differ for part of the clusters
  (`sources.afdbclusters.cluflag_correction` records whether the download predates it).
- **Ambiguous entries.** An entry (accession) that is a cluFlag 1 member of more than one
  selected cluster is left out, since its cluster is ambiguous: `afdb members` lists those
  entries in `ambiguous_entry_ids_<tag>.tsv.gz` and the universe manifest counts them
  (`ambiguous_entry_id_count`).
- **Models.** `afdb universe` joins the other members to their rows of `accession_ids.csv`
  (`accession_join`) and keeps the valid ones (a non-empty model_id, a positive model_version
  and `1 <= model_start <= model_end`; `invalid_model_rows`) of `--min-length` to `--max-length`
  residues, `model_end - model_start + 1` (40 and 1,200 by default; `model_length_min`,
  `model_length_max`, `out_of_length_range_rows`), once per model_id
  (`duplicate_model_id_count`). Other lengths add the suffix `_len<MIN>-<MAX>` to the outputs.
  `length_bin` groups the lengths in bins that start at 50, 100, 200, 400 and 800 residues, the
  first from the minimum length and the last up to the maximum.
- **Model ID class.** Only model_ids of the AFDB UniProt class `AF-<accession>-F<n>` (the
  model's own accession, n >= 1), the models the AFDB Foldseek clusters were computed on.
- **One model per range.** Among the `AF-<accession>-F<n>` models of one accession,
  model_start and model_end, the one with the highest model_version is kept, then the smallest
  model_id. The other models of that range with an equal or lower model_version, whatever their
  ID class, are listed with the kept model in `same_range_duplicates_<tag>.tsv.gz`
  (`same_range_duplicates`); every other model that the class rule leaves out is listed in
  `model_id_class_exclusions_<tag>.tsv.gz`, with reason `non_uniprot_model_id_class` (another ID
  scheme, such as `AF-<number>`) or `model_id_accession_mismatch` (`AF-<other
  accession>-F<n>`) (`model_id_class`). Both count the unique models of valid ranges and lengths
  before any cap, each left-out model once, in one file or the other. Distinct ranges of one
  accession are all kept (`multi_range_accessions`: the accessions with several ranges in the
  universe before any cap, and their models).
- **Rank.** `global_rank` orders the models by `SHA256('20260809\t' + model_id)`, then model_id
  (`ranking_seed`, `ranking_definition`).
- **Cap.** With `--max-members-per-cluster K` each cluster keeps at most K models, those of its
  representative first, then the others by `SHA256('20260809\tcap\t' + model_id)`, an order
  independent of the global rank (`cluster_cap`; the outputs carry the suffix `_k<K>`). Choosing
  them by global rank would give the kept models the first ranks too, so the first batches of a
  capped universe would over-represent large clusters, long models and members other than the
  representative. The manifest (`cap_order`) and the Parquet metadata (`afdb.cap_order`) of a
  capped universe record this order. `cluster_universe_size` counts the models of the cluster
  before the cap.

The manifest also records the source files with their sha256 and download date, the universe
fingerprint, the model and cluster counts (`model_count`, `unique_rep_id`...), the model length
statistics (`model_length_statistics`) and the sha256 of every output (`files`).

## Batch lifecycle

A batch is an exact slice of the universe by `global_rank`, processed in its own marked
workspace. The code can be installed anywhere; every path in a batch is relative to the batch
root.

1. **Prepare** (offline):

   ```bash
   afdb batch prepare --universe OUT/afdb_production_model_universe_avgplddt_gt85.parquet \
       --batch-id b000 --rank-start 1 --count 100000 --workspace-root WORK
   ```

   This creates `WORK/b000/` with the workspace marker `.afdb-workspace.json`, the slice
   (`batch_selection.parquet`), the Step 3 inputs (`input/`), the universe fingerprint, the
   configs (`config/step3_download.yaml`, `config/step3_parse.yaml`,
   `config/cif_only_export.yaml`) and `batch_manifest.json` in state `PREPARED`. The manifest
   also records the production universe the slice comes from: its fingerprint
   (`production_universe`, the `afdb.universe` metadata of the Parquet) and the Parquet sha256
   (`production_universe_sha256`).
   `--rank-start auto` starts after the last COMPLETE batch under `--workspace-root`;
   overlapping rank intervals are refused. A universe that left models out by the cap without
   recording its cap order (`afdb.cap_order`; universe manifests of schema v5 and earlier) was
   capped by an earlier version, whose order may differ: those up to commit a0a7202 kept each
   cluster's first models by global rank, a biased sample. It is refused (exit 3) until
   `afdb universe` builds it again.

2. **Run**:

   ```bash
   afdb batch run --batch-root WORK/b000
   ```

   It runs download, parse, export, compact and complete in order, prints one line per stage on
   stdout (the stages' own JSON reports and logs go to stderr) and stops at the first failing
   stage with its exit code and a one-line message on stderr. Every stage resumes, so after an
   interruption (`Ctrl+C`) or a failure the same command continues where the batch stopped. A
   COMPLETE batch is not run again. Parse failures and *definitive* download failures (the model or
   that version is absent from AlphaFold DB) do not stop the batch: they become exclusions, the
   batch completes and `batch_manifest.json` counts them in `permanent_failures`. *Transient*
   download failures (a spent HTTP 429 budget, 5xx, timeouts...) do not show that a model is
   absent: while any remains, the complete stage does not mark the batch COMPLETE and the
   command exits with code 3, suggesting `afdb batch run --retry-failed`; `--accept-transient-failures`
   completes the batch with them as exclusions (see
   [Download failure classes](#download-failure-classes) and
   [Resume and retry](#resume-and-retry)).

   - *download*: the CIF files of the slice into `data/raw/afdb_cif/cif_raw/`.
   - *parse*: canonical Step 3 shards of 200 models in `data/parquet/step3c/` with per-model
     and per-residue metadata and DSSP secondary structure ([COLUMNS.md](COLUMNS.md) describes
     the columns).
   - *export*: `final/afdb_cif_only_model_metadata_full.parquet` (103 columns: the universe
     columns, `coordinates_version`, the Step 3 ones with the prefix `cif_`, `final_status` and
     `warnings`), the 55 of
     them of `final/afdb_cif_only_model_metadata_compact.csv.gz`, and the exclusions,
     `final/cif_only_exclusions.parquet` and the same table tab-separated in
     `final/cif_only_exclusions.tsv.gz` (both with the same columns and types when empty).
     Every `PARSED_OK` model is active, whatever its pLDDT: the pLDDT threshold is applied by
     `afdb batch finalize` (step 3). `PARSED_WITH_WARNINGS` models (more than one chain, chain
     breaks, a length that does not match the universe...: their `exclusion_reason` is the parse
     reason codes) and download or parse failures are explicit exclusions, with
     `exclusion_stage` `download` or `parse`. The invariant is `requested = active + excluded`. The run provenance
     of the parse (`cif_parsed_at_utc`, `cif_parse_elapsed_seconds` and the CIF paths
     `cif_discovered_path` and `cif_expected_raw_path`, relative to the batch root) is kept
     apart in `final/provenance.parquet`, one row per requested model, so that the published
     files do not depend on the run (see [Reproducible outputs](#reproducible-outputs)).
   - *compact*: training backbone shards of up to 5,000 active models in `global_rank` order,
     the deterministic shuffle of the universe (`SHA256('20260809\t' + model_id)`, then
     `model_id`), in `final/training_backbone_shards/`; `training_backbone_manifest.json`
     records the order (`canonical_order`) and each shard's rank range. They are a
     read-optimized copy; the small canonical shards stay the transactional and recovery layer.
   - *complete*: validates the artifacts and switches the manifest to `COMPLETE` atomically
     (also available alone as `afdb batch complete`, which applies the same rule to transient
     download failures and takes the same `--accept-transient-failures`).

   `afdb batch run` is the only way to run the stages: they have no command of their own, except
   the complete stage, also available as `afdb batch complete`. Each stage reads its config in
   the batch, so a setting is changed there before the run reaches the stage:
   `config/step3_download.yaml` (download), `config/step3_parse.yaml` (parse) and
   `config/cif_only_export.yaml` (compact: `training_models_per_backbone_shard`). The export takes the exact exclusion reasons from the
   download and parse states of the batch.

3. **Finalize** the dataset once the batches are COMPLETE (offline, no parsing):

   ```bash
   afdb batch finalize --batch-manifest WORK/b000/batch_manifest.json \
       --batch-manifest WORK/b001/batch_manifest.json \
       --production-universe-manifest OUT/production_universe_manifest.json \
       --output dataset_manifest.json --min-model-plddt 70 \
       --source-commit "$(git rev-parse --short HEAD)"
   ```

   The dataset is the active models with a mean pLDDT (`cif_plddt_mean`) of at least
   `--min-model-plddt` (70 by default). Next to the manifest, `<its name>_models.parquet`
   (`dataset_manifest_models.parquet` here) has one row per selected model, in the order of the
   training shards: `model_id`, `coordinates_version`, `rep_id`, `cif_plddt_mean`, `batch_id`,
   `shard` (the training shard, relative to the manifest) and `shard_row` (its row in the shard).
   The manifest records the threshold, `selected_total`, `selected_count` per batch and the file
   with its sha256 and fingerprint (`selected_models`). That file is the dataset: the shards it
   points to (`shards`), like `active_total` and `global_active_universe`, cover every active
   model, whatever its pLDDT. Another threshold only needs another finalize, with another
   `--output`; any other filter can read the metadata of the batches, which keeps every active
   model.

   It accepts only COMPLETE batches of the given production universe (the fingerprint and
   Parquet sha256 in each `batch_manifest.json` must be those of
   `production_universe_manifest.json`, otherwise exit 4; a universe written before the
   fingerprints has none on either side and is matched by its sha256), verifies their hashes,
   rejects overlapping rank intervals and a model active in two batches, and computes the global
   active-universe fingerprint with a streaming merge. It also refuses (exit 3) a batch with transient download failures it did
   not accept; the dataset manifest records the definitive and the accepted transient download
   failures per batch and in total (`download_failures`,
   `batches_with_accepted_transient_failures`). A batch exported by an older version left its
   low-pLDDT models out of the export: the complete stage records the schema of the export
   contract (`export_contract_schema`), and finalize refuses (exit 3) a batch whose export is
   not the current one (v3; the batches of commit a0a7202 record none) until
   `afdb batch run --reexport` exports it again.

Keep the raw CIF files until the dataset is final: the parse cannot be redone offline without
them. Never resume a batch whose CIF files were deleted on purpose; if they are removed from a validated batch, keep its SQLite state, Parquet files,
manifests and reports, and record that a reparse needs a new download.

Only one download or parse may work in a batch at a time (lock file `.afdb-step3.lock`): a second
`afdb batch run` on the same batch stops with exit code 6.

## Reproducible outputs

Two runs of the same batch, on the same inputs with the same code and environment, write the
same bytes in `final/` except `final/provenance.parquet`, wherever the batch lives:

- the published tables hold no time, duration or absolute path. The parse times and CIF paths
  of the Step 3 metadata go to `final/provenance.parquet` (paths relative to the batch root);
  `cif_only_export_contract.json` records its row count but not its sha256, which
  `batch_manifest.json` holds (`hashes.provenance`) with the other hashes;
- the gzip files (`afdb_cif_only_model_metadata_compact.csv.gz`, `cif_only_exclusions.tsv.gz`)
  carry no file name and mtime 0 in their header;
- the parse error messages name the CIF file relative to the batch root.

The manifests that point to other files store relative paths: `batch_manifest.json` the
universe Parquet relative to the batch root (provenance only; the universe is matched by its
fingerprint and sha256), `dataset_manifest.json` every batch root, training shard and the
universe manifest relative to its own directory. Moving a workspace as a whole keeps these paths
valid.

The PAE table hashed in `pae_manifest.json` (`step4c_pae_metadata.parquet` and its CSV) follows
the same rule: it holds no time and no path, and the stored PAE files are gzip-compressed without
file name and with mtime 0.

## Contact columns

The per-model contact counts and densities (per residue) of the Step 3 metadata (`cif_` prefix
in `final/`) count pairs of CA atoms within 8 A (`qc.ca_contact_cutoff_angstrom`), by sequence
separation `s = |i - j|` of the `label_seq_id`s:

| Column | Separation |
|---|---|
| `ca_contacts_8A`, `ca_contact_density` | `s >= 3` (`qc.ca_contact_min_sequence_separation`): every non-trivial contact, local helical ones included |
| `short_range_ca_contacts_8A`, `short_range_contact_density` | CASP short range, `6 <= s <= 11` |
| `medium_range_ca_contacts_8A`, `medium_range_contact_density` | CASP medium range, `12 <= s <= 23` |
| `long_range_ca_contacts_8A`, `long_range_contact_density` | CASP long range, `s >= 24`, the same cut as the PAE `pae_long_range_*` block |

The three ranges are those of CASP, but CASP counts contacts between CB atoms (CA for glycine)
within 8 A; these are CA-CA contacts at the same cutoff. The CB definition follows the
side-chain direction and the CA one does not, so the counts differ from CASP-style values and
are not interchangeable with them. The total keeps `s >= 3`: it measures overall compactness and
is the sum of the three ranges plus the local contacts `3 <= s <= 5`. Pairs on different chains
count as long range. Earlier development versions named `6 <= s <= 11` `medium_range`,
`s >= 12` `long_range` and `s >= 24` `very_long_range`.

## Secondary structure (DSSP)

The parse runs `mkdssp` (DSSP 4 or later) once per model; the `dssp` block of
`config/step3_parse.yaml` sets `enabled`, `executable`, `timeout_seconds` and
`small_compound_dictionary`. DSSP is metadata, not a filter: a model on which it fails keeps its
parse status, with null DSSP fields and a `dssp_status` other than `OK`.

`mkdssp` is the largest cost of the parse, and how large depends on the build. The conda-forge
builds (the DSSP 4.5.8 of `environment.yml`) ship the whole Chemical Component Dictionary, about
500 MB, and open it once per residue type: about 1.2 s per model. With
`small_compound_dictionary: true` (the default) the parse gives `mkdssp` a private data directory
(`afdb-libcifpp-*` under the temporary directory, symbolic links only) in which the dictionary is
the subset of the 20 standard amino acids that the same builds ship: about 0.1 s per model, with
the same output. On the 477 downloaded models of a 500-model test batch every DSSP string and
fraction was identical, and the parse with 8 workers took 36 s instead of 258 s. A model whose
run with the small dictionary fails or does not align is run again with the full one before it
counts as a DSSP failure. A build that does not ship the subset (for example the Debian package,
DSSP 4.0.4, about 0.2 s per model) runs unchanged.

## Resume and retry

- **Download** always resumes from its SQLite state (`state/step3b/full_download_state.sqlite`):
  verified files are skipped, interrupted ones are fetched again. Models recorded as permanent
  failures are skipped too; `afdb batch run --retry-failed` puts them back to pending and
  fetches them again (see *Retry a batch* below).
- The download status in `reports/step3b_full_download_result.json` is `COMPLETE` when every
  model is downloaded, `COMPLETE_WITH_ISOLATED_FAILURES` when at least 98% are and
  `FAIL_SYSTEMIC` (the step fails) below 98%. With `continue_on_permanent_failure: true` (the
  batch default), `afdb batch run` still continues when every model is either downloaded or a
  permanent failure; those failures become export exclusions, and the complete stage then
  decides by their class: only definitive ones (or accepted transient ones) let the batch
  complete. Otherwise run it again later.
- **Parse** always resumes from its SQLite state (`state/step3c/parse_state.sqlite`): the models
  already parsed, failures included, are skipped, and the committed canonical shards are kept.
  `afdb batch run --retry-failed` also parses the failed ones again.
- **Retry a batch**: `afdb batch run --batch-root WORK/b000 --retry-failed` works on a
  COMPLETE or a partial batch. It downloads the permanent download failures again and parses
  the parse failures again (and the newly downloaded models), then exports, compacts and
  completes the batch again: `batch_manifest.json` is COMPLETE with the new counts, exclusions,
  hashes and `permanent_failures`. A COMPLETE batch is `RETRYING` from the start of the retry
  until it completes again, so `afdb batch finalize` refuses it meanwhile; if the retry stops
  part-way, `afdb batch run` (with or without the flag) goes on with it. A retry that leaves
  transient download failures stops before complete as above; add
  `--accept-transient-failures` (to the retry or a later run, also on a COMPLETE batch) to keep
  them as exclusions. Once `afdb batch pae`
  has run on a batch, the retry is refused (exit 3): the PAE step was built on the outputs it
  would change.
- **Re-export a batch**: `afdb batch run --batch-root WORK/b000 --reexport` exports, compacts and
  completes a COMPLETE batch again from its parsed models, without downloading or parsing
  anything, so it needs no network. Use it on a batch exported by an older version, which left
  the models under its `min_model_plddt` out of the export: afterwards every `PARSED_OK` model
  is active and `afdb batch finalize` accepts the batch. The batch is `RETRYING` until it
  completes again; if it stops part-way, run the same command again (without the flag,
  `afdb batch run` would go on with it as a retry and attempt the failed downloads). The
  transient download failures the batch had accepted stay accepted. Like a retry, the re-export
  is refused once `afdb batch pae` has run on the batch. It cannot be combined with
  `--retry-failed`.
- **Compact** reuses existing training shards built for the same active universe; shards built
  with another shard size or order are refused until `final/training_backbone_shards/` and
  `final/training_backbone_manifest.json` are removed. During a retry, shards built for other
  active models are replaced.

Exit codes, for every command: 0 success, 2 arguments or configuration, 3 blocked preflight
(for example missing upstream inputs, an output that would be overwritten or insufficient
disk), 4 integrity or identity mismatch, 5 runtime failure, 6 lock held, 130 interrupted. The
failure is reported in one line on stderr, `afdb <command>: <error type>: <message>` (a
traceback precedes it only for an unexpected error type); `afdb batch run` also names the
failing stage in its summary on stdout.

## Bulk downloads and import

`afdb batch run` downloads every CIF file its state does not record as downloaded. CIF files
obtained in bulk can be imported into the batch first, or between two runs, so that the run
downloads only the rest. The practical bulk source is the Google Cloud bucket of v4 models (it
needs a Google account and `gcloud`); v6 files you already have (another project, an earlier run)
are imported without `--allow-v4`. The v6 archives of the AlphaFold DB FTP area cover only
Swiss-Prot and some reference proteomes, well under 1 % of the universe.

```bash
# model_id, model_version, file_name, ebi_url, destination, v4_bucket_object, download_state
afdb batch files --batch-root WORK/b000 --out WORK/b000_files.tsv

# Google Cloud bucket: the v4 files of the models not downloaded yet
awk -F'\t' 'NR > 1 && $7 != "DOWNLOADED_UNPARSED" {print $6}' WORK/b000_files.tsv \
    | gcloud storage cp --read-paths-from-stdin GCS_DIR/
# and their v4 PAE files, only for the optional PAE step
awk -F'\t' 'NR > 1 && $7 != "DOWNLOADED_UNPARSED" {print $6}' WORK/b000_files.tsv \
    | sed 's/-model_v4\.cif$/-predicted_aligned_error_v4.json/' \
    | gcloud storage cp --read-paths-from-stdin GCS_DIR/
afdb batch import --batch-root WORK/b000 --from GCS_DIR --allow-v4

# v6 files already at hand: <model_id>-model_v6.cif or .cif.gz under V6_DIR
afdb batch import --batch-root WORK/b000 --from V6_DIR

afdb batch run --batch-root WORK/b000
```

`afdb batch import` searches `--from` recursively for `<model_id>-model_v<N>.cif` and `.cif.gz`
files. The file of a batch model whose N is its `model_version` passes the check of a download
(`minimum_response_bytes`, an mmCIF data block, `_atom_site`), is stored uncompressed where the
download stores it and is recorded `DOWNLOADED_UNPARSED` in the download state with its size,
SHA-256 and `resolution_mode` `IMPORTED_V6`, so the download verifies and keeps it. A downloaded
model is never replaced. `reports/step3b_import_report.tsv` gets a line per file and run with
`IMPORTED` or the reason it was skipped (`NAME_NOT_RECOGNISED`, `V4_NOT_ALLOWED`,
`VERSION_NOT_ACCEPTED`, `ALREADY_DOWNLOADED`, `CONTENT_INVALID:<reason>`, `UNREADABLE:<error>`);
files of other models are only counted (`NOT_IN_BATCH`, in the summary on stdout). The import can
be repeated, before or after a partial run, and takes the batch lock (exit 6 during a run); on a
COMPLETE batch, import the files of its failed models and run `afdb batch run --retry-failed`.
Like a retry, it is refused once `afdb batch pae` has run on the batch (exit 3). A file is
recorded in the download state before it takes its place: an interrupted import leaves at worst a
recorded file that is missing, which the next download fetches again from AlphaFold DB.

The bucket holds v4 models (none of those new in v6). Some were predicted again for v6 with the
same sequence, other coordinates and pLDDT, and the global pLDDT of a v4 file
(`_ma_qa_metric_global`) is the per-atom mean, the per-residue one in v6. With `--allow-v4` a v4
file is imported the same way (a v6 file of the model goes first), under the model's v6 file name,
the batch's storage key, with `resolution_mode` `IMPORTED_V4`. The export gives it
`coordinates_version` 4 and the per-residue mean as `cif_qa_global_plddt` (the pLDDT threshold
of `afdb batch finalize` already uses the per-residue `cif_plddt_mean`); `batch_manifest.json`
and the dataset manifest count the active models by version (`coordinates_versions`).

The PAE must match the coordinates, so `afdb batch pae` never downloads the v6 PAE of a model with
v4 coordinates. With `--allow-v4` the import also takes, for every model whose coordinates are v4,
its `<model_id>-predicted_aligned_error_v4.json` (or `.json.gz`) under `--from`, once it is a PAE
matrix of the model's length (the checks of [the PAE step](#pae-optional-step-4)), and stores it
gzip-compressed with the PAE files, under its v4 name; the report says `PAE_IMPORTED`,
`PAE_ALREADY_IMPORTED`, `PAE_COORDINATES_NOT_V4` (the model's coordinates are not v4) or
`PAE_INVALID:<reason>`, and the summary counts `v4_pae_imported`. `afdb batch pae` validates it
again and uses it; a model with v4 coordinates and no v4 PAE file gets `NO_PAE_FOR_COORDINATES`.

## Download rate-limit policy

AlphaFold DB answers HTTP 429 even at two connections, so the batch configs are conservative:
2 concurrent downloads (`fixed_concurrency`) and an API fallback limited to 1 request per second
with 1 connection. The `rate_limit` block of the download config sets the rest (configs without
it get these defaults):

- `min_interval_seconds: 0.5`: one limiter for the whole run paces the start of every request,
  direct downloads and API calls alike.
- `backoff_base_seconds: 5`, `max_cooldown_seconds: 300`: an HTTP 429 pauses every worker. The
  pause is the server's `Retry-After` when given, otherwise 5 s doubled at each new 429 with
  random jitter, capped at 300 s; 10 successful responses without a new 429 reset the backoff.
- `max_429_retries: 20`: the 429 budget of each model. A 429 waits out the pause and does not
  use the `max_attempts` (5) of other errors (timeouts, connection and protocol errors such as a
  connection closed in the middle of a body, undecodable bodies, 408, 425 and 5xx, retried with
  their own exponential backoff from 1 to 32 s, or the server's `Retry-After` capped at
  `max_cooldown_seconds`). A model that spends its 429 budget is a permanent failure, without
  the API fallback, which sits behind the same limit.

A redirect is followed once, only to an AlphaFold DB `/files/...cif` URL, and its request waits
for the limiter too. An error of one model never stops the run: it ends as that model's
permanent failure with its reason (`HTTP_404`, `DIRECT_RETRIES_EXHAUSTED`,
`UNSAFE_REDIRECT:...`; from the API fallback `API_EXACT_MODEL_NOT_FOUND`,
`VERSION_MISMATCH_NO_SUBSTITUTION`, `API_HTTP_<status>` when its retries are spent,
`API_TRANSPORT_ERROR:<error>`, `API_INVALID_RESPONSE`...).

### Download failure classes

The complete stage classifies every permanent download failure of the batch (the exclusions of
stage `download`) by its reason (`afdb.download.failure_reason`, `failure_class`):

| Class | Reasons | Meaning |
|---|---|---|
| definitive | `HTTP_404`, `HTTP_410` (direct or fallback download), `API_EXACT_MODEL_NOT_FOUND`, `VERSION_MISMATCH_NO_SUBSTITUTION` | AlphaFold DB says the model, or that version, does not exist |
| transient | `HTTP_429` (budget spent), `HTTP_5xx`, `DIRECT_RETRIES_EXHAUSTED` (timeouts, transport and protocol errors), `API_HTTP_<status>`, `API_TRANSPORT_ERROR`, `API_INVALID_RESPONSE`, `UNSAFE_REDIRECT`, `CONTENT_INVALID`, any other | nothing shows the model absent; a later retry may download it |

Missing models are not random (they follow the rate-limit windows and the file sizes), so a
batch that lost models to an AlphaFold DB incident must not look complete.
`batch_manifest.json` records `permanent_failures.download_classes` (per class: `count` and
`reasons`, the count per reason) and `transient_accepted`. `afdb batch run` and `afdb batch
complete` refuse to mark a batch COMPLETE while unaccepted transient failures remain (exit 3, the
counts are recorded); `afdb batch run --retry-failed` attempts them again,
`--accept-transient-failures` (on either command) accepts them as exclusions. `afdb batch
finalize` also refuses a COMPLETE batch whose transient failures were not accepted (one
completed by an earlier version): `afdb batch run --accept-transient-failures` accepts them.

`reports/step3b_full_download_result.json` reports the latest download run at its top level
(`batch_metrics` per chunk of 2,000 models, `cooldown_seconds_total`: the total pause time).
Each run, a resume or a retry, is appended to `runs` (start and end time, `retry_failed`,
status, counts and the run's summed `metrics`: `attempted`, `http_429`, `cooldown_seconds`,
`retries`...), and `all_runs` sums those metrics over the runs, so a later resume that
downloads nothing keeps the HTTP 429 counts of the run that did.

## Disk estimates

The download preflight requires free disk of
`max(minimum_free_disk_gb, pending models x disk_bytes_per_model x disk_safety_factor)`, with
the `resources` block of the download config (defaults 1 GB, 300,000 bytes and 2). The pending
models are those not downloaded yet (with `--retry-failed`, also the permanent failures), so a
new 100,000-model batch needs 60 GB (about 56 GiB) free before it starts, while a resumed,
retried or already downloaded batch needs only the space of what remains. Without that space
the download stops before any request with exit 3 and a message with the free and required
disk (also in `reports/step3b_input_gate.json`).

Measured on a 500-model test batch (477 CIF files downloaded, 23 permanent failures), a
COMPLETE batch takes about 0.27 MB per requested model, about 27 GB per 100,000 models. A
downloaded CIF file is 236 kB on average (`afdb.download.MEAN_CIF_BYTES`, the raw storage
estimate of the download preflight report); per requested model:

| Part | Per requested model |
|---|---|
| raw CIF (`data/raw/`) | 227 kB |
| canonical Parquet shards (`data/parquet/`) | 21 kB |
| final outputs and training shards (`final/`) | 17 kB |
| state, reports, inputs and exports | 8 kB |

`afdb batch pae` requires the same free disk for the PAE files it has still to download, with
the default values, which is generous: the stored PAE files of the 10-model sample of
`examples/` take 2 to 75 kB (85 to 519 residues).

## PAE (optional step 4)

PAE (predicted aligned error) is not part of the CIF-only dataset. One command adds it to a
COMPLETE batch:

```bash
afdb batch pae --batch-root WORK/b000 --dry-run   # plan: eligible models, pending downloads
afdb batch pae --batch-root WORK/b000 --yes       # download, validate and parse
```

Without `--yes` (and without `--dry-run`) nothing is written or downloaded. The step reads only
six columns of the batch's step-3 metadata (`model_id`, `model_version`, `parse_status`,
`monomer_candidate_strict`, `model_length`, `coordinate_sequence_length`), whose universe
fingerprint must be the batch's, and the version of the coordinates in the download state
(`resolution_mode`), and runs three stages under one lock (`state/step4b/pae.lock`). The PAE of a
model is that of the AlphaFold DB version of its coordinates: the model's own, downloaded, or for
v4 coordinates the v4 file imported with them (see [Bulk downloads and
import](#bulk-downloads-and-import)), never the v6 one.

1. **Eligibility** (`afdb.pae.eligibility`). A model gets a PAE when it passes five rules; the
   first one it fails is its exclusion reason:

   | Reason | Rule failed |
   |---|---|
   | `NOT_PARSED` | `parse_status` is `PARSED_OK` or `PARSED_WITH_WARNINGS` (the CIF exists and parsed) |
   | `NOT_STRICT_MONOMER` | `monomer_candidate_strict`: one model, one polymer entity, one polymer chain |
   | `MODEL_COORDINATE_LENGTH_MISMATCH` | `coordinate_sequence_length` equals `model_length`: the coordinates cover the model's residue range |
   | `LENGTH_GT_MAXIMUM` | at most 1,200 residues (the default maximum of the universe) |
   | `NO_PAE_FOR_COORDINATES` | the coordinates are of the model's own version, or a PAE file of their version was imported with them |

   The PAE of an eligible model must be a square matrix of `coordinate_sequence_length` residues.
2. **Download** (`afdb.pae.download`). The version-pinned PAE JSON of each eligible model, with
   the CIF downloader's policy: 2 connections, its rate limit and shared HTTP 429 cooldown,
   retries with backoff for timeouts, transport errors, 5xx and empty or unreadable bodies. A
   file is stored only after it is validated: one PAE object, a square matrix of finite
   non-negative numbers of the expected size, within the declared maximum (0.5 A tolerance). It
   is kept gzip-compressed in `data/raw/afdb_pae/json_gz/` (no file name, mtime 0), written
   through a temporary file. The SQLite state `state/step4b/pae_download_state.sqlite` records
   each model with the size and sha256 of its file. An HTTP 404 or 410, or an invalid file, is a
   definitive failure: the model's row says `DOWNLOAD_FAILED` and why. Any other failure stops
   the run before the table (exit 5); run the command again later to retry those models. A
   PAE file imported with v4 coordinates is not downloaded: it is validated the same way and
   recorded in the state.
3. **Parse** (`afdb.pae.metrics`). Every stored file is read once, checked against the sha256 of
   its download and validated again (a file that changed is downloaded again by the next run),
   and the table is written at the end: `data/parquet/step4c_pae_metadata.parquet` and
   `data/exports/step4c_pae_metadata.csv` (its scalar columns).

The table has one row per model of the batch, sorted by `model_id`. PAE[i][j] is the expected
position error of residue j when the prediction is aligned on residue i (A; AlphaFold DB gives
integers, 0 on the diagonal):

| Columns | Content |
|---|---|
| `model_id`, `model_version` | the model |
| `pae_status`, `pae_reason` | `OK`; `EXCLUDED` with the reason above; `DOWNLOAD_FAILED` with `HTTP_404`, `HTTP_410` or the validation failure |
| `pae_n_res`, `pae_json_sha256` | matrix size; sha256 of the AlphaFold DB file as downloaded |
| `pae_offdiag_mean`, `_std`, `_max` | the off-diagonal entries (i != j); population standard deviation |
| `pae_offdiag_q10`, `_q25`, `_median`, `_q75`, `_q90`, `_q95`, `_q99` | their quantiles (numpy, linear interpolation) |
| `fraction_offdiag_pae_le_{5,10,15,20}` | fraction of them <= 5, 10, 15, 20 A |
| `pae_upper_lower_mean_difference` | mean over j > i minus mean over j < i |
| `pae_sep_3_5_*`, `pae_sep_6_11_*`, `pae_sep_12_23_*` | by sequence separation s = \|i - j\|: local, short and medium range, the CASP ranges of the [contact columns](#contact-columns); mean, std, fractions <= 5 and 10 A |
| `pae_long_range_*` | long range, s >= 24: mean, std, `q25`, `median`, `q75`, fractions <= 5, 10, 15, 20 A |
| `row_mean_pae`, `column_mean_pae` | per residue (float32 lists, Parquet only): the mean error over the protein when aligned on the residue, and the mean error of the residue over all alignments |

The metrics of an empty set are null (no long range under 25 residues). `pae_manifest.json`,
next to `batch_manifest.json`, records the outputs and their sha256, the pipeline version, the
parameters and the counts (eligible, excluded by reason, with PAE metrics and by the version of
their PAE, download failures by reason). The core batch outputs are only read, and a COMPLETE `pae_manifest.json` makes the
command a no-op. An interrupted run resumes: the next run downloads only the models whose file
is not stored yet (or no longer has its recorded size) and parses every stored file again; to
recompute the table, for example with newer code, remove `pae_manifest.json` and run the command
again. The download state belongs to the batch's universe; another one is refused.

## Configuration files

`afdb batch prepare` writes its configs into each batch: `config/step3_download.yaml`,
`config/step3_parse.yaml` and `config/cif_only_export.yaml`, read by the stages of
`afdb batch run` (the PAE step has no config: its parameters are constants of `afdb.pae`).
The file in `config/production/` documents the defaults and is checked by the tests:

| File | Role |
|---|---|
| `cif_only_template.yaml` | the defaults in one place (universe gates and lengths, download, parse, export, the pLDDT threshold of finalize) |

The download and parse configs of a batch hold only keys that the code reads; an unknown
top-level key is a configuration error (exit 2). In `step3_parse.yaml`,
`qc.ca_ca_min_warning`/`ca_ca_max_warning` (2.5-4.5 A) and `qc.c_n_min_warning`/`c_n_max_warning`
(1.0-1.8 A) bound the consecutive CA-CA and C-N distances outside which a pair is an intrachain
break (`INTRACHAIN_BREAKS`). In `step3_download.yaml`, `storage.shard_characters` must be 2, the
layout that the parse reads.

The parse workers (8) and the shard sizes are conservative defaults, not tuned to a host;
benchmark the worker count (for example 8, 12, 16, 20 and 24) on the target machine before
changing it.

## Known limitations and sensitivity

- **Cluster files and model versions.** The cluster gate (`repPlddt`, `avgPlddt`) and the
  memberships come from the v6 files of the AFDB clusters download page
  (<https://afdb-cluster.steineggerlab.workers.dev/>), the clustering of Barrio-Hernandez et al.
  (2023), first computed on an earlier AlphaFold DB release. Per the changelog of that page, the
  files were updated for AFDB v6 on 2026-03-04 (later in March 2026, `repLen` and the LCA taxon
  of file 2) and the cluFlag column of v6 files 1 and 5 was corrected on 2026-08-10; copies of
  files 1 and 5 downloaded before that date carry the uncorrected flags (`afdb select` records the
  download date). The page does not say whether the clustering or the pLDDT averages of file 2
  were recomputed from the v6 models, so the gate may rest on pLDDT values of other coordinates
  than the v6 models this pipeline downloads. The per-model threshold of `afdb batch finalize`
  mitigates it: it uses the mean pLDDT of each model's own coordinates.
- **PAE eligibility.** `afdb batch pae` accepts `PARSED_WITH_WARNINGS` models as well as
  `PARSED_OK` ones, and whatever their pLDDT, so PAE is also downloaded and parsed for models
  outside the dataset; filter the table on the selected models of `afdb batch finalize`.
- **Download state writes.** The download state commits every state change of every model in its
  own SQLite transaction with `synchronous=FULL` (an fsync each), from the asyncio loop of the
  downloader: negligible at the 2 default connections, a limit if the concurrency were raised
  far.
