# afdb-curated-structures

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

A reproducible pipeline that builds a **non-redundant, high-quality set of
structures from AlphaFold DB v6**. It does not recluster AlphaFold DB: it starts
from the AFDB Foldseek clusters, keeps the clusters of very high confidence,
takes up to K models from each one, downloads them and extracts their quality
information, and leaves the final filter to you. Everything runs through one
command-line tool, `afdb`.

![The pipeline: the universe (afdb select, members and universe), the batches (afdb batch prepare, run and finalize) and the optional PAE step](docs/pipeline.svg)

## Installation

Linux x86-64 or WSL2 and [conda](https://conda-forge.org/download/) or
miniforge.

```bash
git clone https://github.com/marcos-bioinformatics/afdb-curated-structures.git
cd afdb-curated-structures
conda env create -f environment.yml   # Python 3.11 and DSSP
conda activate afdb
pip install -e .
pytest                                # 337 tests, no network
```

`environment.yml` pins the versions the tests were validated with;
`pyproject.toml` declares compatible ranges (Python 3.11 or 3.12).

## Inputs

- **AFDB clusters v6** files, from the
  [AFDB clusters page](https://afdb-cluster.steineggerlab.workers.dev/):
  `1-AFDBClusters-repId_entryId_cluFlag_taxId.tsv.gz` (members) and
  `2-repId_isDark_nMem_repLen_avgLen_repPlddt_avgPlddt_LCAtaxId.tsv.gz`
  (cluster summary). Use copies downloaded after 10 August 2026, when the
  `cluFlag` column of file 1 was corrected.
- **`accession_ids.csv`**, the list of AlphaFold DB models, from the
  [AlphaFold DB FTP area](https://ftp.ebi.ac.uk/pub/databases/alphafold/)
  (about 8 GB).

## The pipeline

`SRC` is the directory with the cluster files, `OUT` the directory of the
universe and `WORK` that of the batches. Every threshold is an option: choose
them for your own problem. `afdb <command> --help` documents every option.

**1. The Foldseek clusters.** `afdb select` reads the cluster summary of the
AFDB clusters v6 files.

**2. Filter the clusters by pLDDT.** `afdb select` keeps the clusters whose
representative has a pLDDT above R and whose members have a mean pLDDT above A
(`--rep-plddt-gt`, `--avg-plddt-gt`; 90 and 85 by default).

```bash
afdb select --source-dir SRC --downloaded-on 2026-10-30 --output-dir OUT
```

**3. Up to K members per cluster: the universe.** `afdb members` takes the
members of the selected clusters that the cluster files flag as Foldseek-cluster
members (`cluFlag` 1): they are not sequence duplicates and they share a fold.
`afdb universe` joins them with `accession_ids.csv` and keeps the UniProt models
(`AF-<accession>-F<n>`) of 40 to 1,200 residues (`--min-length`, `--max-length`),
one per accession and residue range. With `--max-members-per-cluster K` each
cluster keeps at most K models: its representative first (when it is in the
universe), then others chosen pseudo-randomly (`afdb batch prepare` refuses a
universe capped by an earlier version, which did not record its cap order). The
universe is ranked in a fixed pseudo-random order (`global_rank`), so that any
slice of it is a fair sample. No structure is downloaded yet.

```bash
afdb members  --source-dir SRC --output-dir OUT
afdb universe --output-dir OUT --accessions accession_ids.csv \
              --max-members-per-cluster 1 --source-commit "$(git rev-parse --short HEAD)"
```

The default lengths leave out few models: 1,989 above 1,200 residues (0.03 %
of the candidates) and 10,925 under 40 (0.15 %). Other lengths and a cap add
`_len<MIN>-<MAX>` and `_k<K>` to the output names.

**4. Download and extract the quality information.** The universe is processed
in batches, slices of it by rank. `afdb batch run` downloads the mmCIF file of
each model, parses it and computes its metadata (pLDDT, DSSP secondary
structure, backbone geometry, contacts) without trimming any residue, and
exports every model that parses cleanly. Models that fail to download or parse,
or that do not parse cleanly (more than one chain, chain breaks, a length that
does not match the universe), are exclusions with their reason. Every stage
resumes where it stopped.

```bash
afdb batch prepare --universe OUT/afdb_production_model_universe_avgplddt_gt85_k1.parquet \
    --batch-id b000 --rank-start auto --count 50000 --workspace-root WORK
afdb batch run --batch-root WORK/b000
```

A batch gets its CIF files by one of three routes:

- **The EBI file server**, by default: one version-pinned v6 file per model.
  The server throttles file-by-file downloads (HTTP 429 even at the default two
  connections), so the downloader paces its requests and waits out every 429.
  It is slow, about 16 h per batch of 50,000.
- **v6 files you already have**, from another project or an earlier run:
  `afdb batch import --batch-root WORK/b000 --from DIR` checks them like a
  download and `afdb batch run` downloads only the rest. The v6 archives of the
  [AlphaFold DB FTP area](https://ftp.ebi.ac.uk/pub/databases/alphafold/) cover
  only Swiss-Prot and some reference proteomes, well under 1 % of the universe.
- **The v4 Google Cloud bucket** `gs://public-datasets-deepmind-alphafold-v4`
  (it needs a Google account; `afdb batch files` lists each model's object),
  imported with `afdb batch import --allow-v4`. v4 may differ from v6, because
  some models were predicted again for v6, so these models are recorded as v4
  (`coordinates_version` 4, counted in the manifests).

[docs/OPERATIONS.md](docs/OPERATIONS.md) has the batch lifecycle, the retries,
the download policy and the import commands.

**5. Your filter.** `afdb batch finalize` gathers the COMPLETE batches and
selects the models with a mean pLDDT of at least X (`--min-model-plddt`, 70 by
default). It writes the dataset manifest and, next to it,
`<its name>_models.parquet`, the dataset: one row per selected model with its
`model_id`, `coordinates_version`, Foldseek cluster (`rep_id`), mean pLDDT,
batch and where to read it (training shard and row). The shards themselves hold
every active model. Another threshold only needs another finalize. The
metadata of every parsed model stays in the batches, so you can filter by
anything else too.

```bash
afdb batch finalize --batch-manifest WORK/b000/batch_manifest.json \
    --production-universe-manifest OUT/production_universe_manifest_k1.json \
    --output WORK/dataset_manifest.json --min-model-plddt 70 \
    --source-commit "$(git rev-parse --short HEAD)"
```

**6. Optional: PAE.** `afdb batch pae --batch-root WORK/b000 --yes` downloads
the predicted aligned error of a COMPLETE batch and summarises it in one table.
The PAE follows the coordinates: for a v4 model it takes the v4 PAE file
(`<model_id>-predicted_aligned_error_v4.json`) that `afdb batch import
--allow-v4` found with its CIF file, never the v6 one; without it, the model is
marked as having no PAE matching its coordinates.

**Quick test.** [examples/run_demo.sh](examples/run_demo.sh) runs steps 4 and 5
on the first 200 models of a universe (about 26 MB of downloads for the universe
capped at one model per cluster, 49 MB for the uncapped one; a few minutes). [examples/](examples/) holds the outputs of such a run.

## Outputs

```
WORK/
├── b000/                               one batch
│   ├── batch_manifest.json             state, counts, hashes, failures by class
│   ├── data/                           raw mmCIF files and intermediate tables
│   └── final/
│       ├── afdb_cif_only_model_metadata_full.parquet    one row per PARSED_OK model
│       ├── training_backbone_shards/                    per-residue backbones
│       ├── cif_only_exclusions.parquet                  excluded models and why
│       └── provenance.parquet                           times and paths of the run
├── dataset_manifest.json               the COMPLETE batches and the pLDDT threshold
└── dataset_manifest_models.parquet     the dataset: the selected models and where to read them
```

Each model carries its cluster (`rep_id`, cluster pLDDT and size, dark flag,
taxon), the outcome of its parse and the integrity checks behind the exclusions
(chains, breaks, lengths, backbone completeness), its confidence (mean pLDDT,
pLDDT bands, low-confidence tails and internal spans), its secondary structure
fractions and its shape and packing (radius of gyration, contacts by sequence
range). The backbone shards hold, per residue, the amino acid, the N, CA, C and
O coordinates, the pLDDT, the DSSP state and the phi, psi and omega angles.
[docs/COLUMNS.md](docs/COLUMNS.md) describes every column. Two runs of the same
batch write byte-identical files in `final/`, except `provenance.parquet`.

## Where it stands

| Stage | Result |
|---|---|
| AFDB clusters v6 | 2,597,930 Foldseek clusters |
| Clusters filtered by pLDDT (`afdb select`) | 204,609 clusters (7.9 %) |
| Universe (`afdb universe`) | 7,361,656 models in 203,138 clusters; 203,138 with `--max-members-per-cluster 1`, 404,668 with 2 |
| Example ([examples/](examples/)) | the first 200 models of the universe capped at one model per cluster: 200 active, 0 excluded, all of them with a mean pLDDT of at least 90 |
| Demonstration dataset | 2 batches of 50,000 of the universe capped at one model per cluster: 99,994 active; about 16 h of download per batch from the EBI file server at two connections (about 1,450 HTTP 429 each), about 7 min for the rest of each batch. Made with commit a0a7202, before the current cap order and export: its export left out the models under a mean pLDDT of 70, and `afdb batch run --reexport` brings a batch to the current one (offline) before `afdb batch finalize` |
| Tests | 337, offline, about 1 min |

## Known limitations

- **No train / validation / test split.** Group the models by `rep_id` (their
  Foldseek cluster) with your own tool.
- **Scale.** The whole universe has not been downloaded: the largest run is the
  100,000-model demonstration dataset.
- **Cluster pLDDT.** The cluster filter uses the pLDDT values published with
  the AFDB clusters; their page does not say whether they were recomputed on
  the v6 models. The per-model threshold of step 5 uses each model's own
  coordinates.
- **Monomers only.** Models with more than one chain, chain breaks or a length
  that does not match the universe are excluded. Signal peptides and
  transmembrane segments are not annotated.
- **Slow downloads.** The EBI file server throttles file-by-file downloads.

[docs/OPERATIONS.md](docs/OPERATIONS.md#known-limitations-and-sensitivity) lists
the rest.

## Data sources and terms of use

- **AlphaFold DB** (model files, `accession_ids.csv`) — CC BY 4.0. Jumper et
  al., *Nature* 596, 583–589 (2021); Varadi et al., *Nucleic Acids Res.* 52,
  D368–D375 (2024).
- **AFDB clusters** — Barrio-Hernández et al., *Nature* 622, 637–645 (2023).

The files derived from AlphaFold DB in `tests/data/` and `examples/` are under
CC BY 4.0; [NOTICE](NOTICE) lists them and what was changed.

Software: DSSP (Kabsch & Sander, 1983; Hekkelman et al., 2025) and GEMMI (Wojdyr,
2022). [CITATION.cff](CITATION.cff) has every reference.

## Citation, license and contact

If you use afdb-curated-structures, please cite it as described in
[CITATION.cff](CITATION.cff) (GitHub shows it under *Cite this repository*).
The code is released under the [MIT License](LICENSE). Questions and bug
reports: [GitHub issues](https://github.com/marcos-bioinformatics/afdb-curated-structures/issues).
