# Operations

How to run the steps on a real scale: what each one writes, how it resumes, what fails and how.
`afdb <command> --help` documents every option and [COLUMNS.md](COLUMNS.md) every column.

## Steps 1-3: the universe

```bash
afdb select   --source-dir SRC --downloaded-on 2026-11-15 --output-dir OUT
afdb universe --output-dir OUT --accessions accession_ids.csv --temp-dir TMP \
              --memory-limit 16GB --threads 16 --max-members-per-cluster 1
```

`afdb select` writes `OUT/clusters.parquet` and `OUT/clusters.json` (one selection per
directory). `afdb universe` reads file 1 from the directory `afdb select` read (`--source-dir`
names another) and writes `OUT/universe[_len<MIN>-<MAX>][_k<K>].parquet` and its manifest, the
`.json` of the same name: the rules applied, the rows each rule left (`counts`), the sha256 of
the sources (checked against a `SHA256SUMS.txt` next to them) and of the Parquet, and the
fingerprint of the universe (`universe`, and `uncapped_universe` before the cap). The fingerprint
is the sha256 of `afdb.universe.v1` and the sorted model ids, one per line: the same models give
the same fingerprint.

The full universe (7.4 million models) takes about 1.5 minutes and 20 GB of memory with 16 GB for
DuckDB, 16 threads and its temporary files in `--temp-dir`; each `--max-members-per-cluster`
gives another universe from the same `OUT`. A command cut short is run again as it was; one that
already finished returns its manifest; the same output with other parameters is refused (exit 3).

## Step 4: batches

A batch is a slice of the universe by `global_rank`, in its own directory:

```
WORK/b000/
├── batch.json        status (PREPARED, INCOMPLETE, COMPLETE), slice, options, counts, runs
├── models.parquet    the slice of the universe
├── state.sqlite      one row per model: download and parse outcome, coordinates version
├── cif/              the CIF files, in sha256(model_id)[:2] subdirectories
└── parsed/           the metadata and backbones of the parsed models, 200 per chunk
```

```bash
afdb batch prepare --universe OUT/universe_k1.parquet --batch-id b000 --rank-start auto \
                   --count 50000 --workspace-root WORK
afdb batch run --batch-root WORK/b000 --workers 8
```

`prepare` checks the universe Parquet against the sha256 of its manifest (exit 4 if it changed)
and refuses ranks that overlap another batch of the same universe in the workspace (exit 3);
`--rank-start auto` starts after the last batch of that universe. Run again, it returns the batch
it made. `--no-dssp` parses without DSSP. `run` downloads the CIF files not downloaded yet, in rank
order, parses the downloaded models not parsed yet (`--workers` processes, 8 by default) and
completes the batch. It prints the batch manifest; progress goes to stderr. Every `run` and
`import` adds an entry with its provenance to `runs` in `batch.json`.

**Long batches.** A 50,000-model batch downloads for about 16 hours at the rate the EBI file server
allows. Run it where a closed terminal does not stop it, and follow it:

```bash
nohup afdb batch run --batch-root WORK/b000 > WORK/b000.log 2>&1 &     # or inside tmux
tail -f WORK/b000.log
sqlite3 WORK/b000/state.sqlite "SELECT download, parse, count(*) FROM models GROUP BY 1, 2"
```

**Resume.** Stop it at any moment (`Ctrl+C`, exit 130, a power cut): the same command goes on.
A file is synced to disk and takes its place only once its check passes, and the state records it
after that, so a cut leaves at most a file downloaded again; a downloaded file found missing is
downloaded again, and parse chunks whose outcome was not recorded, or whose files are gone, are
parsed again. A COMPLETE batch whose state still holds work (an import or a retry that was cut, a
lost file) is run again. A state that does not hold the models of the batch is refused (exit 4). One process at a
time works in a batch: a second `run` or `import` exits with code 6. A process killed hard
(`kill -9`) can leave `afdb-duckdb-*` directories in `--temp-dir` and `.*.tmp` files, which can
be removed.

**Download policy.** Version-pinned EBI file URLs only, two connections, one rate limiter for the
run: one request start every 0.5 s; an HTTP 429 pauses every worker for the server's
`Retry-After` in full (seconds or a date), or without one for 5 s doubled at each new 429 with
jitter, at most 300 s; ten successful answers reset the backoff. Each model has a budget of 20
HTTP 429; when three models in a row spend theirs, the run stops: the models not requested stay
pending, the batch stays INCOMPLETE and `run` exits with code 3 (run it again later). Timeouts,
transport errors, 408, 425 and 5xx get five attempts with backoff, waiting the server's
`Retry-After` when it sends one. A body is checked (size, an mmCIF data block, `_atom_site`, no
HTML, and its revision history must end at the version of the file) before it is stored. Each run records its counts, HTTP 429s and cooldown in
`batch.json` (`runs`). The download needs free disk for 600 kB per pending model (at least 1 GB);
a COMPLETE batch takes about 0.25 MB per model, most of it the CIF files.

**Failures.** An error of one model is that model's outcome, never the run's:

| Outcome | Reasons | What happens |
|---|---|---|
| definitive | `HTTP_404`, `HTTP_410`, `CONTENT_INVALID:VERSION_MISMATCH` | AlphaFold DB has no such file (or another version): recorded, the batch completes, finalize counts it |
| transient | `HTTP_429` (budget spent), `HTTP_5xx`, `HTTP_3xx`, `TRANSPORT_ERROR`, `CONTENT_INVALID` (other checks), `UNSAFE_REDIRECT` | nothing shows the model absent: the batch stays INCOMPLETE and `run` exits with code 3 |
| parse failure | the exception | recorded with its message; finalize counts it |

Run `afdb batch run --retry-failed` later to download the transient failures again (never the
definitive ones) and parse the parse failures again. `--accept-transient-failures` completes the batch with them (they are excluded from
the dataset and counted); it is never the default. Missing models are not random (they follow the
rate-limit windows and the file sizes), so a batch that lost models to an incident must not look
complete.

**Bulk files and v4.** `afdb batch files --batch-root WORK/b000 --out files.tsv` lists every model:
`model_id`, `model_version`, `file_name`, `ebi_url`, `v4_bucket_object` and `download` (its state).
To fetch the v4 files of the models not downloaded yet from the Google Cloud bucket (a Google
account and `gcloud`):

```bash
awk -F'\t' 'NR > 1 && $6 != "DONE" {print $5}' files.tsv | gcloud storage cp --read-paths-from-stdin GCS_DIR/
afdb batch import --batch-root WORK/b000 --from GCS_DIR --allow-v4
afdb batch run --batch-root WORK/b000
```

`import` searches `--from` recursively for `<model_id>-model_v<N>.cif` and `.cif.gz` of the
models not downloaded yet, with N their version (6), or 4 with `--allow-v4` (a v6 file first). A
file is checked like a download (its content must say it is of version N), stored uncompressed and
recorded with its `coordinates_version`;
the counts it prints give the files skipped and why. Importing into a COMPLETE batch makes it
INCOMPLETE until the next `run` parses the new files.

## Step 5: the dataset

```bash
afdb finalize --batch-root WORK/b000 --batch-root WORK/b001 --universe OUT/universe_k1.parquet \
              --out DATASET --min-model-plddt 70
```

Every model of the batches ends with one outcome, the first filter it fails or selected:
definitive download failure, accepted transient failure, parse failure, parse warnings, length
outside `--min-length`/`--max-length` (no bound by default), mean pLDDT below
`--min-model-plddt`. `dataset.json` records the counts by filter and by parse warning, the batches,
the universe, the fingerprint of the selected models, provenance and the sha256 of every file.
Only models downloaded and `PARSED_OK` can be selected; any other model without a reason is an
integrity error (exit 4). `finalize` refuses batches of another universe or that overlap (exit 4)
and batches that are not COMPLETE (exit 3), holds their locks and one on `--out` while it works
(exit 6 if held), and writes the dataset next to `--out` before renaming it into place. Another
threshold needs another `--out`.

## Step 6: PAE

```bash
afdb pae --dataset DATASET [--from PAE_DIR]
```

Each model gets the PAE of the version of its coordinates (`coordinates_version` in
`models.parquet`). `--from` imports local `<model_id>-predicted_aligned_error_v<N>.json[.gz]` files
first (the only way to the v4 ones); the v6 files left are downloaded with the policy of step 4. A
file is stored (gzip, `pae/files/`) only once it is a square matrix of the model's residues within
its declared maximum; its metrics are recorded at once in `pae/state.sqlite`. HTTP 404/410 and an
invalid file (served twice) are definitive (`DOWNLOAD_FAILED`); any other failure, or HTTP 429 that
stops the download, stops the command before the table (exit 3) and the next run tries it again.
Every run resumes; `pae.parquet` and its manifest `pae.json` (provenance, counts by status, the
sha256 of the table) are written at the end.

## Versions and provenance

Every file afdb reads back records its schema version (`afdb.common.SCHEMAS`): `clusters.json`, the
universe manifest, `batch.json`, the batch state, `dataset.json`, the PAE state and `pae.json`. One of another
version is refused with `made by another version of afdb ... rebuild it with this one` (exit 3).
Every manifest records `afdb_version` and `source_commit`: `git describe --always --dirty` of the
checkout afdb runs from (a `-dirty` suffix shows uncommitted changes), null otherwise, or the value
of `--source-commit`.

## Exit codes

0 success; 2 usage (an invalid option or value, `mkdssp` missing or older than 4); 3 blocked (a
missing input, an output with other parameters, ranks that overlap a batch, transient download
failures or HTTP 429 that stopped a download, an incomplete batch, cluster files older than the
cluFlag correction, a file of another version, too little disk); 4 integrity (a changed or missing
file, a state that does not hold its batch, another universe, overlapping batches); 5 an
unexpected failure (with its traceback); 6 a lock held by another afdb process; 130 interrupted.
The failure is reported in one line on stderr: `afdb <command>: <error type>: <message>`.

## Known limitations

- **Cluster files and model versions.** The cluster filter and the memberships come from the v6
  files of the AFDB clusters page, the clustering of Barrio-Hernández et al. (2023), first computed
  on an earlier AlphaFold DB release; the page says the files were updated for AFDB v6 on
  2026-03-04 and `cluFlag` corrected on 2026-08-10 (`afdb select` refuses files downloaded
  before), but not whether the pLDDT averages were recomputed from the v6 models.
- **State writes.** The batch state commits every download with an fsync: negligible at two
  connections, a limit if the concurrency were raised far.
