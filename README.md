# afdb-curated-structures

A reproducible pipeline that builds a **non-redundant, high-quality set of structures from
AlphaFold DB v6**. It does not recluster AlphaFold DB: it starts from the AFDB Foldseek clusters,
keeps the clusters of very high confidence, takes up to K models from each one, downloads them,
extracts their quality information and leaves the final filter to you. One command-line tool,
`afdb`, runs it in six steps:

1. **Foldseek clusters**: `afdb select` reads the AFDB clusters v6 files.
2. **Cluster pLDDT filter**: `afdb select --rep-plddt-gt R --avg-plddt-gt A`.
3. **Up to K members per cluster**: `afdb universe --max-members-per-cluster K`, in a fixed,
   unbiased order (the universe).
4. **Download and quality information**: `afdb batch prepare` and `afdb batch run`, one slice of
   the universe at a time (`afdb batch files` and `afdb batch import` for CIF files you already
   have).
5. **Your filter**: `afdb finalize --min-model-plddt X`: the dataset.
6. **Optional, PAE**: `afdb pae`, the predicted aligned error of the dataset's models.

![The six steps: afdb select (steps 1 and 2), afdb universe (step 3), afdb batch prepare and run (step 4), afdb finalize (step 5) and the optional afdb pae (step 6)](docs/pipeline.svg)

> **About this project.** afdb-curated-structures is an independent, personal
> project. The idea was inspired by the AlphaFold DB clusters paper
> (Barrio-Hernández et al., 2023). After reading it, I began exploring
> AlphaFold DB v6 and its Foldseek cluster manifests in R. That exploration
> led to the first concrete plan: work with a sensible number of Foldseek
> clusters, filter them, and take representatives from the filtered clusters,
> keeping only high-quality models. The idea grew over the summer of 2026.
> I then implemented it as a fuller version ready to share,
> with added features such as PAE extraction. The curation decisions are
> mine and draw on my experience preparing data to train models. Each change was
> checked against fixed
> reference runs and a test suite, so that the code does what the design asks.

## Installation

Linux x86-64 or WSL2 and [conda](https://conda-forge.org/download/) or miniforge.

```bash
git clone https://github.com/marcos-bioinformatics/afdb-curated-structures.git
cd afdb-curated-structures
conda env create -f environment.yml   # Python 3.11 and DSSP (mkdssp)
conda activate afdb
pip install -e .
pytest                                # offline, under a minute
```

`environment.yml` pins the versions the tests run with; `pyproject.toml` declares compatible
ranges.

## Inputs

- **AFDB clusters v6** files, from the
  [AFDB clusters page](https://afdb-cluster.steineggerlab.workers.dev/):
  `1-AFDBClusters-repId_entryId_cluFlag_taxId.tsv.gz` (members) and
  `2-repId_isDark_nMem_repLen_avgLen_repPlddt_avgPlddt_LCAtaxId.tsv.gz` (cluster summary). Use
  copies downloaded after 10 August 2026, when the `cluFlag` column of file 1 was corrected.
- **`accession_ids.csv`**, the list of AlphaFold DB models, from the
  [AlphaFold DB FTP area](https://ftp.ebi.ac.uk/pub/databases/alphafold/) (about 8 GB).

## A worked example

`SRC` holds the cluster files, `OUT` the universe, `WORK` the batches and `DATASET` the result.
Every threshold is an option: choose them for your problem (`afdb <command> --help`).

```bash
afdb select   --source-dir SRC --downloaded-on 2026-11-15 --output-dir OUT    # steps 1-2
afdb universe --output-dir OUT --accessions accession_ids.csv \
              --max-members-per-cluster 1 --memory-limit 16GB                 # step 3
afdb batch prepare --universe OUT/universe_k1.parquet --batch-id b000 \
                   --rank-start auto --count 50000 --workspace-root WORK      # step 4
afdb batch run --batch-root WORK/b000
afdb finalize --batch-root WORK/b000 --universe OUT/universe_k1.parquet \
              --out DATASET --min-model-plddt 70                              # step 5
afdb pae --dataset DATASET                                                    # step 6
```

Every command resumes after a cut: run the same command again. Every file afdb reads back
records its schema version; one made by another version of afdb is refused and must be rebuilt.
[docs/OPERATIONS.md](docs/OPERATIONS.md) covers long batches, failures and exit codes, and
[examples/](examples/) holds a 200-model run.

## The steps

**1-2. The Foldseek clusters and their pLDDT filter.** `afdb select` keeps the clusters of file 2
whose representative has a pLDDT above R and whose members a mean pLDDT above A (strict; 90 and
85 by default).

**3. Up to K members per cluster: the universe.** `afdb universe` takes the members the cluster
files flag as Foldseek members (`cluFlag` 1) of the selected clusters, leaves out the entries that
are members of two selected clusters, joins them to `accession_ids.csv` and keeps the UniProt
models (`AF-<accession>-F<n>`) of 40 to 1,200 residues (`--min-length`, `--max-length`), one per
accession and residue range (the highest version). With `--max-members-per-cluster K` each cluster
keeps at most K models: its representative's first, then the others in a pseudo-random order of
their own, independent of the rank. The universe is ranked in a fixed pseudo-random order
(`global_rank`), so any slice of it is a fair sample. Its manifest records the universe
fingerprint, a hash of its model ids. No structure is downloaded.

**4. Download and quality information.** A batch is a slice of the universe by rank. `afdb batch
run` downloads the mmCIF file of each model from the EBI file server, in rank order, and parses it:
pLDDT statistics, integrity checks, backbone geometry, contacts and DSSP secondary structure, with
nothing trimmed. The server throttles file-by-file downloads (HTTP 429 even at two connections), so
the downloader keeps two connections and paces its requests; an HTTP 429 pauses it for as long as
the server asks. A model gives up after 20 HTTP 429, and when three models in a row give up the run
stops, leaves the rest for later and exits with code 3. A model that is not on the server (HTTP
404) is recorded; any other failure is transient and keeps the batch from COMPLETE until `afdb
batch run --retry-failed` fetches it. CIF files you already have go in with `afdb batch import
--from DIR`, checked like a download (the file must say it is of the version its name gives); the
run then fetches only the rest.

**5. Your filter.** `afdb finalize` gathers COMPLETE batches of one universe and keeps the models
that parsed without warning (one chain, no chain break, finite coordinates, a complete backbone,
the length and identity of their record) and have a mean pLDDT of at least X (`--min-model-plddt`, 70 by default; `--min-length` and
`--max-length` bound the length). `dataset.json` counts every other model by the first filter it
failed: nothing is dropped silently. Another threshold only needs another finalize.

**6. PAE (optional).** `afdb pae --dataset DATASET` adds the predicted aligned error of the
dataset's models, summarised in ten metrics per model. The PAE always follows the version of the
coordinates: a model with v4 coordinates takes the v4 PAE file you import with `--from DIR`, never
the v6 one, and without it the table says so (`NO_PAE_FOR_COORDINATES`).

## Outputs

```
DATASET/
├── dataset.json            the batches, the filters, the counts by reason, provenance, hashes
├── models.parquet          one row per selected model: cluster, coordinates version, quality
├── backbones/part-*.parquet  per-residue backbones of the selected models (row order of models.parquet)
├── pae.parquet, pae.json   optional: the PAE metrics of each model, and their manifest
└── pae/                    optional: the PAE files (gzip) and the state of afdb pae
```

Each model carries its cluster (`rep_id`, cluster pLDDT and size, dark flag, taxon), the version
of its coordinates, its integrity checks, its confidence (mean pLDDT, pLDDT bands, low-confidence
tails and spans), its shape and packing (radius of gyration, contacts by sequence range) and its
secondary structure. The backbones hold, per residue, the amino acid, the N, CA, C and O
coordinates, the pLDDT, the DSSP state and the phi, psi and omega angles.
[docs/COLUMNS.md](docs/COLUMNS.md) describes every column. Group the models by `rep_id` (their
Foldseek cluster) to split train, validation and test.

## Bulk downloads and v4 files

We tested the pipeline downloading from the EBI file server, its default. `afdb batch files`
lists the file of every model of a batch, with its EBI URL and its object in the v4 Google Cloud
bucket `gs://public-datasets-deepmind-alphafold-v4` (it needs a Google account), so that you can
fetch them in bulk and import them. v4 files are imported only with `afdb batch import
--allow-v4`: some models were predicted again for v6, so they are recorded as v4
(`coordinates_version` 4) and `dataset.json` counts them. The version comes from the file itself
(its revision history), not only from its name.

## Where it stands

| Stage | Result |
|---|---|
| AFDB clusters v6 | 2,597,930 Foldseek clusters |
| Steps 1-2, clusters filtered by pLDDT | 204,609 clusters (7.9 %) |
| Step 3, universe | 7,361,656 models in 203,138 clusters; 203,138 with `--max-members-per-cluster 1`, 404,668 with 2; rebuilt from the sources with the same fingerprint |
| Step 4, end-to-end run | v1.0.0 from a clean clone and a new environment, universe capped at one model per cluster. Batch `imp`, ranks 1–100,000: 99,612 CIF files imported from an earlier run, 388 downloaded from the EBI (13 HTTP 429, 8 min), 100,000 parsed. Batch `dl`, ranks 100,001–101,000: 1,000 downloaded (25 HTTP 429, 18 min), 1,000 parsed |
| Step 5, finalize | of 101,000 models, 100,997 with a mean pLDDT of at least 70, 100,909 of at least 85 and 100,676 of at least 90 |
| Step 6, PAE of the dataset of batch `dl` | 1,000 of 1,000 v6 PAE files in 16 min (22 HTTP 429) |
| Download rate | an earlier download of 100,000 models from the EBI file server took about 16 h per 50,000 at two connections, with about 1,450 HTTP 429 each |
| Example ([examples/](examples/)) | 200 models of the universe capped at one model per cluster |

## Known limitations

- **No train / validation / test split.** Group the models by `rep_id` with your own tool.
- **Scale.** The whole universe has not been downloaded: the largest run is the 101,000-model
  end-to-end run.
- **Slow downloads.** The EBI file server throttles file-by-file downloads; plan days, not hours,
  for hundreds of thousands of models.
- **Cluster pLDDT.** The cluster filter uses the pLDDT values published with the AFDB clusters;
  their page does not say whether they were recomputed on the v6 models. The per-model threshold
  of step 5 uses each model's own coordinates.
- **Monomers only.** Models with more than one chain, chain breaks or a length that does not match
  their record are left out. Signal peptides and transmembrane segments are not annotated.
- **Imported v4 files.** The universe is chosen from the v6 clusters, and the pipeline downloads
  only v6. A v4 file you import with `--allow-v4` may not be the v6 model: some models were
  predicted again for v6, and a model missing from the AFDB list of changes is not proof that both
  versions are the same. Imported v4 models keep `coordinates_version` 4 in `models.parquet` and are
  counted in `dataset.json`; drop them if you need v6 only. v4 PAE files are not on the EBI file
  server, so a v4 model has a PAE only if you import its v4 PAE file. The v4 import is covered by
  the tests and the version check was run on real v4 files, but no end-to-end run has used them.

## Data sources and terms of use

- **AlphaFold DB** (model files, `accession_ids.csv`) — CC BY 4.0. Jumper et al., *Nature* 596,
  583–589 (2021); Varadi et al., *Nucleic Acids Res.* 52, D368–D375 (2024).
- **AFDB clusters** — Barrio-Hernández et al., *Nature* 622, 637–645 (2023), computed with
  **Foldseek** — van Kempen et al., *Nat. Biotechnol.* 42, 243–246 (2024). The pipeline reads the
  published cluster files: Foldseek and MMseqs2 are not needed to run it.

The files derived from AlphaFold DB in `tests/data/` and `examples/` are under CC BY 4.0;
[NOTICE](NOTICE) lists them and what was changed. Software: DSSP (Kabsch & Sander, 1983; Hekkelman
et al., 2025) and GEMMI (Wojdyr, 2022). [CITATION.cff](CITATION.cff) has every reference.

## Citation, license and contact

If you use afdb-curated-structures, please cite it as described in [CITATION.cff](CITATION.cff)
(GitHub shows it under *Cite this repository*). The code is released under the
[MIT License](LICENSE). Questions and bug reports:
[GitHub issues](https://github.com/marcos-bioinformatics/afdb-curated-structures/issues).
