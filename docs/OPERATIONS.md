# Operations

How to run the pipeline in production batches: the batch lifecycle, what resume and retry do,
the download rate-limit policy, disk sizing and the optional PAE step. `afdb <command> --help`
documents every option, and [COLUMNS.md](COLUMNS.md) every column of the model metadata and of
the backbone rows.

## Environment

```bash
conda env create -f environment.yml    # Python 3.11, pinned dependencies, mkdssp, MMseqs2, Foldseek
conda activate afdb
pip install -e .
```

`environment.yml` is the validated environment: every Python dependency and the external tools
(DSSP 4.5.8, MMseqs2 18.8cc5c, Foldseek 10.941cd33) at the exact versions the test suite passes
with, the Python packages from conda-forge so that they load the environment's own `libstdc++`
(see the comment at its top). `pyproject.toml` declares compatible ranges instead (the tested
versions as lower bounds) and Python 3.11 or 3.12: the suite also passes on Python 3.12, with
the same versions except PyYAML 6.0.3. Outside conda, `pip install -e .` plus a DSSP >= 4 `mkdssp` on
`PATH` (for example `apt install dssp`) is enough for the whole pipeline, the optional PAE step
included. For development, `pip install -e '.[dev]'` adds pytest and ruff: `pytest`,
`ruff format --check` and `ruff check` must pass. GitHub Actions runs the three on pushes to
`main` and on pull requests (`.github/workflows/ci.yml`), in the `environment.yml` environment;
the tests need no network, and the split integration test runs there with the real MMseqs2 and
Foldseek.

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
  and `1 <= model_start <= model_end`; `invalid_model_rows`) of 40 to 1,200 residues,
  `model_end - model_start + 1` (`out_of_length_range_rows`), once per model_id
  (`duplicate_model_id_count`).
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
  representative first, then the others by global rank (`cluster_cap`; the outputs carry the
  suffix `_k<K>`). `cluster_universe_size` counts the models of the cluster before the cap.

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
   overlapping rank intervals are refused.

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
   - *export*: `final/afdb_cif_only_model_metadata_full.parquet` (101 columns: the universe
     columns, the Step 3 ones with the prefix `cif_`, `final_status` and `warnings`), the 54 of
     them of `final/afdb_cif_only_model_metadata_compact.csv.gz`, and the exclusions,
     `final/cif_only_exclusions.parquet` and the same table tab-separated in
     `final/cif_only_exclusions.tsv.gz` (both with the same columns and types when empty).
     `PARSED_OK` models with a mean pLDDT of at least `min_model_plddt` (70 by default, in
     `config/cif_only_export.yaml`) are the active training models; low-pLDDT models
     (`LOW_MODEL_PLDDT`), `PARSED_WITH_WARNINGS` models and download or parse failures are
     explicit exclusions. The invariant is `requested = active + excluded`. The run provenance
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
   `config/cif_only_export.yaml` (export and compact: `min_model_plddt`,
   `training_models_per_backbone_shard`). The export takes the exact exclusion reasons from the
   download and parse states of the batch.

3. **Finalize** the dataset once the batches are COMPLETE (offline, no parsing):

   ```bash
   afdb batch finalize --batch-manifest WORK/b000/batch_manifest.json \
       --batch-manifest WORK/b001/batch_manifest.json \
       --production-universe-manifest OUT/production_universe_manifest.json \
       --output dataset_manifest.json --source-commit "$(git rev-parse --short HEAD)"
   ```

   It accepts only COMPLETE batches of the given production universe (the fingerprint and
   Parquet sha256 in each `batch_manifest.json` must be those of
   `production_universe_manifest.json`, otherwise exit 4; a universe written before the
   fingerprints has none on either side and is matched by its sha256), verifies their hashes,
   rejects overlapping rank intervals, a model active in two batches and batches exported with
   different `min_model_plddt`, and computes the global active-universe fingerprint with a
   streaming merge. It also refuses (exit 3) a batch with transient download failures it did
   not accept; the dataset manifest records the definitive and the accepted transient download
   failures per batch and in total (`download_failures`,
   `batches_with_accepted_transient_failures`).

4. **Split**: `afdb split --universe ... --out ... --dataset-manifest dataset_manifest.json`
   assigns train/val/test by Foldseek cluster and audits sequence and structure leakage with
   MMseqs2 and Foldseek (see `afdb split --help` and [Split tiers](#split-tiers-and-their-sensitivity)).
   Foldseek reads the batch CIF files.

Keep the raw CIF files until the dataset is final: the parse cannot be redone offline without
them and the split audit reads them. Never resume a batch whose CIF files were deleted on
purpose; if they are removed from a validated batch, keep its SQLite state, Parquet files,
manifests and reports, and record that a reparse needs a new download.

Only one download or parse may work in a batch at a time (lock file `.afdb-step3.lock`): a second
`afdb batch run` on the same batch stops with exit code 6.

## Split tiers and their sensitivity

`afdb split` assigns whole Foldseek clusters to train, val and test, then audits the active
models of the batches it is given: val/test against train with MMseqs2 (sequence leaks move
their cluster to train) and Foldseek in TM-align mode (structural similarity, reported). Every
val and test cluster gets a tier: `fold_novel` when no audited model has a structural hit
`max(qtmscore, ttmscore) >= --fold-tm` (0.5) to an audited train model, `seq_novel` when one
has, `unaudited` when none of its models was audited. The rules:

- **Assignment.** Over the whole universe and without structures, every cluster (`rep_id`) goes
  whole to one split. The clusters are stratified by size (`size_bin`: the models of the cluster
  in the universe, `cluster_universe_size`, in bins from 1, 2, 5, 11, 51, 201 and 1001),
  representative length (`rep_length_bin`: `rep_length`, or the median `model_length` of the
  cluster when it is null, in bins from 0, 100, 200, 400 and 800) and `is_dark`. Within a
  stratum of n clusters ordered by `SHA256('<seed>\t' + rep_id)`, the cluster at position i
  (from 0) takes u = (i + 0.5) / n and goes to val when u < f_val, to test when
  u < f_val + f_test and to train otherwise: round(n x f) clusters of each split per stratum,
  whatever the order of the input.
- **Sequence leaks.** MMseqs2 `easy-search` of the val/test sequences (queries) against the
  train sequences (targets), `residue_letters_1` of the training shards, keeps every hit with an
  E-value of at most 1e-3. `fident` is identical residues / alignment length (`--seq-id-mode
  0`), `qcov` and `tcov` the fractions of the query and of the target covered by the alignment.
  A pair leaks when `fident >= --seq-id` (0.3) and `max(qcov, tcov) >= --seq-cov` (0.5): the
  alignment covers at least that fraction of the query or of the target. Sequence leaks are
  always enforced.
- **Structural hits.** Foldseek `easy-search` in TM-align mode (`--alignment-type 1`, with the
  default 3Di prefilter and `--max-seqs`) of the val/test structures (queries) against the train
  structures (targets), the batch CIF files. `qtmscore` is the TM-score normalised by the query
  (val/test model) length, `ttmscore` by the target (train model) length; the score of a pair is
  `max(qtmscore, ttmscore)`, so a hit normalised by either length counts, and the pair is a
  structural hit when its score is at least `--tm` (0.5). With `--structure-action report` (the
  default) structural hits are measured and reported; with `enforce` they also move clusters,
  like sequence leaks.
- **Rounds.** Every val/test cluster with a model in an enforced pair moves whole to train.
  Round 1 searches the val/test models against all train models; each later round searches the
  remaining val/test models against the models moved in the previous round, with both tools,
  until a round moves nothing (status `AUDITED`, `converged`) or `--max-rounds` rounds ran
  (status `NOT_CONVERGED`, exit code 1). Only audited models are searched, and val is not
  searched against test. `leakage_pairs.tsv` holds the pairs at or above the threshold of their
  kind: the sequence leaks and structural hits of the rounds (`search` `prefilter`) and the
  structural hits of the fold_novel check (`search` `exhaustive`, numbered after the last
  round); `enforced` pairs moved their val/test cluster to train, the others are reported only.
- **Measurement.** For every audited model whose cluster ends in val or test,
  `model_split.parquet` records its best hits to the final train models over all rounds (round
  1 against the initial train models, each later one against the models just moved, so the
  measurement is complete when the audit converged). `struct_max_tm_to_train` is the highest
  `max(qtmscore, ttmscore)` among its Foldseek alignments to train, with that alignment's
  qtmscore (`struct_best_qtm`), ttmscore (`struct_best_ttm`), train model
  (`struct_best_target`) and search (`struct_best_search`: `prefilter`, or `exhaustive` when the
  fold_novel check found a higher score); `struct_hit_to_train` is `struct_max_tm_to_train >=
  --tm`. `seq_max_id_to_train` is the highest `fident` among its MMseqs2 hits to train (E-value
  <= 1e-3, any coverage; ties go to the larger `max(qcov, tcov)`), with that hit's
  `seq_best_qcov`, `seq_best_tcov` and `seq_best_target`. They are null when the tool reported no
  alignment to train (`struct_hit_to_train` is then false). Train models are not measured; a
  multi-chain model takes its best chain.
- **Tiers.** `val_tier` and `test_tier` of `cluster_split.parquet` come from the audited models
  of each val and test cluster: `fold_novel` when none has `struct_max_tm_to_train >= --fold-tm`
  (a model without any Foldseek alignment to train has no hit), `seq_novel` otherwise (separated
  from train by cluster and by sequence, but structurally similar to a train model), `unaudited`
  when none was audited; null for train clusters and with `--no-structure-audit`. The main tier
  is val and test as a whole: whole clusters without a sequence leak to train, whose structural
  similarity to train is measured (`report`) or, with `enforce`, without a structural hit found
  by the rounds. The novel-fold tier is the fold_novel clusters of val and test; seq_novel
  clusters belong to the main tier only, and unaudited ones were not checked. `tier_search` says
  what a fold_novel or seq_novel tier rests on: `exhaustive` (the fold_novel check), `prefilter`
  (the rounds alone) or `none` (there was no audited train model).

"fold_novel" is only as strong as the search behind it:

- **Coverage.** Only the audited train models are searched. `split_manifest.json` records in
  `tiers.train_coverage` the audited train models and clusters against the train models and
  clusters of the universe (`universe_train_model_fraction`, `..._cluster_fraction`) and, with
  `--dataset-manifest`, whether every active model of the dataset was audited. The tiers are
  final for a dataset (`tiers.scope` `dataset`, `provisional` false) only when it was; otherwise
  `scope` is `audited_batches` and `provisional` true. `cluster_split.parquet` carries the same
  per held-out cluster (`tier_scope`, `tier_provisional`, `tier_audited_train_fraction`: the
  audited fraction of the dataset's train models, or of the universe's without a complete
  dataset), and `model_split.parquet` `tier_provisional`. With `--batch-root` alone the tiers
  are always provisional. The 200-model demo batch of `examples/` audits 182 of the 6,638,846
  train models of the universe (fewer than 3 in 100,000): its fold_novel cluster only has no hit
  among those 182.
- **Search.** The audit rounds use Foldseek's default 3Di prefilter (and `--max-seqs` 1000),
  which can miss pairs with a TM-score of 0.5 or more. So the fold_novel candidates (the val/test
  clusters without a hit at `--fold-tm` after the rounds) are aligned with every audited train
  model without prefilter: `--exhaustive-search 1`, `-e inf` and `--max-seqs` set to the number
  of train models. Its hits join the measurement (`struct_best_search` `exhaustive`), the tiers
  and `leakage_pairs.tsv` (`search` `exhaustive`, never enforced, numbered after the last
  round): with `--structure-action enforce`, a structural hit that only this check finds leaves
  its cluster in val/test, as seq_novel. `tier_search` says what each tier rests on:
  `exhaustive` for the clusters of that check, `prefilter` for a seq_novel cluster found by the
  rounds. Its cost is candidate models x audited train models TM-align alignments: trivial for a
  batch, but for very large audits `--fold-novel-search prefilter` skips it (`tier_search` then
  `prefilter` for every tier); the audit rounds themselves keep the prefilter.
- **Scores.** Foldseek's TM-align mode (`--tmalign-fast 1` by default) aligns whole models: low
  pLDDT tails lower the length-normalised TM-scores, so a hit can fall just under the threshold.
- **Pairs not searched.** Val is not searched against test.

`split_manifest.json` records the parameters and counts of these rules as data:
`assignment` (seed, fractions, the lower bounds of the bins, number of strata),
`audit.sequence` and `audit.structure` (thresholds, `action`, tool name, version and
arguments; under `audit.structure.fold_novel_check` the search and arguments of the check),
`audit.rounds` and the totals (`leak_pairs`, `leaking_models`, `moved_clusters`, `converged`),
`audit.similarity` (per held-out split, the audited models and those with a structural hit to
train), `counts` (clusters and models per split, `initial` and `final`) and `tiers`: `fold_tm`,
`fold_novel_search`, the tier `counts`, `scope`, `provisional`, `train_coverage`,
`tiers.fold_novel_check` (candidates, targets, hits and the clusters it moved to seq_novel) and
`tiers.searches` (the tiers counted by search).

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
universe manifest relative to its own directory, and `split_manifest.json` and
`model_split.parquet` (`batch_root`) the universe, batches and dataset manifest relative to the
`--out` directory; the split manifest names MMseqs2 and Foldseek with their version, without
their path. Moving a workspace as a whole keeps these paths valid: `afdb split
--dataset-manifest` resolves them from the manifest's directory.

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
  anything, so it needs no network. Use it after editing `config/cif_only_export.yaml`, for
  example to lower `min_model_plddt` (a higher threshold needs no re-export: filter the metadata
  by `cif_plddt_mean`). The batch is `RETRYING` until it completes again; if it stops part-way,
  run the same command again (without the flag, `afdb batch run` would go on with it as a retry
  and attempt the failed downloads). The transient download failures the batch had accepted stay
  accepted. Every batch of a dataset must be exported with the same `min_model_plddt`
  (`afdb batch finalize` refuses a mix), and like a retry the re-export is refused once
  `afdb batch pae` has run on the batch. It cannot be combined with `--retry-failed`.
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
fingerprint must be the batch's, and runs three stages under one lock (`state/step4b/pae.lock`):

1. **Eligibility** (`afdb.pae.eligibility`). A model gets a PAE when it passes four rules; the
   first one it fails is its exclusion reason:

   | Reason | Rule failed |
   |---|---|
   | `NOT_PARSED` | `parse_status` is `PARSED_OK` or `PARSED_WITH_WARNINGS` (the CIF exists and parsed) |
   | `NOT_STRICT_MONOMER` | `monomer_candidate_strict`: one model, one polymer entity, one polymer chain |
   | `MODEL_COORDINATE_LENGTH_MISMATCH` | `coordinate_sequence_length` equals `model_length`: the coordinates cover the model's residue range |
   | `LENGTH_GT_MAXIMUM` | at most 1,200 residues (the universe stops there too) |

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
   the run before the table (exit 5); run the command again later to retry those models.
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
parameters and the counts (eligible, excluded by reason, with PAE metrics, download failures by
reason). The core batch outputs are only read, and a COMPLETE `pae_manifest.json` makes the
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
| `cif_only_template.yaml` | the batch defaults in one place (universe gates, download, parse, training export) |

The download and parse configs of a batch hold only keys that the code reads; an unknown
top-level key is a configuration error (exit 2). In `step3_parse.yaml`,
`qc.ca_ca_min_warning`/`ca_ca_max_warning` (2.5-4.5 A) and `qc.c_n_min_warning`/`c_n_max_warning`
(1.0-1.8 A) bound the consecutive CA-CA and C-N distances outside which a pair is an intrachain
break (`INTRACHAIN_BREAKS`). In `step3_download.yaml`, `storage.shard_characters` must be 2, the
layout that the parse and the split read.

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
  than the v6 models this pipeline downloads. The per-model training policy mitigates it: every
  active model has a mean pLDDT of at least 70 on its own v6 coordinates (`LOW_MODEL_PLDDT`
  otherwise).
- **Audit sensitivity.** Foldseek aligns and scores whole models, low-pLDDT tails included,
  and the TM-scores are normalised by the full lengths, so a disordered tail lowers them;
  Foldseek's `--mask-bfactor-threshold`, which would keep low-pLDDT residues out of the
  prefilter seeds, is not used, and the audit rounds use the 3Di prefilter (see
  [Split tiers](#split-tiers-and-their-sensitivity)).
  MMseqs2 runs with its default `--max-seqs` (300 prefilter hits per query), so
  `seq_max_id_to_train` is the closest train sequence among those hits, an approximation for
  queries with very many homologues in train. Val is not searched against test.
- **PAE eligibility.** `afdb batch pae` accepts `PARSED_WITH_WARNINGS` models as well as
  `PARSED_OK` ones, so PAE is also downloaded and parsed for models that the export excludes
  from training; filter the table on the training models when needed.
- **Download state writes.** The download state commits every state change of every model in its
  own SQLite transaction with `synchronous=FULL` (an fsync each), from the asyncio loop of the
  downloader: negligible at the 2 default connections, a limit if the concurrency were raised
  far.
