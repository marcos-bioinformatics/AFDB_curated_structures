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
training structures from AlphaFold DB v6**. It does not recluster AlphaFold DB:
it starts from the AFDB Foldseek clusters, keeps the clusters of very high
confidence, downloads and parses their models with per-model and per-residue
metadata, and assigns a train / validation / test split by cluster with a
sequence and structure leakage audit. Everything runs through one command-line
tool, `afdb`.

## What it does

From the AFDB clusters v6 files and the AlphaFold DB accession list:

1. keeps the Foldseek clusters whose representative has a pLDDT above 90 and
   whose members have a mean pLDDT above 85 (`afdb select`);
2. takes every member of those clusters that the cluster files flag as a
   Foldseek-cluster member, `cluFlag` 1 (`afdb members`): they are not sequence
   duplicates (the clustering first collapsed sequences at 50 % identity) and
   they share a fold;
3. builds the **universe**: UniProt models (`AF-<accession>-F<n>`) of 40 to
   1,200 residues, one per accession and residue range, in a fixed
   pseudo-random order (`afdb universe`). Up to here no structure is
   downloaded;
4. processes the universe in **batches**: downloads the mmCIF file of each
   model, parses it and computes its metadata (pLDDT, DSSP secondary structure,
   backbone geometry, contacts), without trimming any residue (`afdb batch`);
5. keeps as training models those that parse without warnings and have a mean
   pLDDT of at least 70. Every other model is an explicit exclusion with its
   reason, and a batch that lost models to a transient download failure is not
   marked complete;
6. assigns whole clusters to train, validation and test (90 / 5 / 5), moves to
   train the clusters with a sequence leak (MMseqs2) and measures the structural
   similarity to train (Foldseek) without enforcing it (`afdb split`);
7. optionally downloads the predicted aligned error (PAE) of a batch and
   summarises it (`afdb batch pae`).


The thresholds should be selected by the user. A
representative pLDDT above 90 and a member mean
above 85 keep the clusters of high-quality models, and the per-model mean of at
least 70 drops the poor members that a cluster mean can hide. In my case, The 40–1,200
residue range leaves out the very large proteins, which are few (1,989 models
above 1,200 residues, 0.03 % of the candidates), and the chains under 40
residues (10,925, 0.15 %). All of them are options or configuration values.

## Where it stands

| Stage | Result |
|---|---|
| AFDB clusters v6 | 2,597,930 Foldseek clusters |
| Cluster gate (`afdb select`) | 204,609 clusters (7.9 %) |
| Universe (`afdb universe`) | **7,361,656 models** in 203,138 clusters |
| Split assignment (`afdb split`) | 182,827 / 10,154 / 10,157 clusters (train / validation / test) |
| Demonstration batch ([examples/](examples/)) | 200 models requested, 200 active, 0 excluded; 3.3 min of download and about 1.5 min for the rest |
| Tests | 349, offline, about 2 min |

> **Downloading structures.** AlphaFold DB's EBI file server throttles
> file-by-file downloads (HTTP 429 even at two connections), so the pipeline
> does not rely on it for large selections. Instead, it writes the selected
> entries as a list of paths in the AlphaFold Google Cloud Public Dataset
> (`gs://public-datasets-deepmind-alphafold-v4`) and downloads them in
> parallel with `gcloud storage cp --read-paths-from-stdin`, the bulk route
> recommended by AlphaFold DB. Entries that are not in the v4 bucket fall
> back to the EBI server with conservative concurrency and retries. A
> demonstration batch is included so the pipeline can be tested without a
> Google Cloud account.

## Pipeline

![The afdb-curated-structures pipeline in four phases: the universe (afdb select, members and universe), the batches (afdb batch prepare, run and finalize), the split (afdb split) and the optional PAE step](docs/pipeline.svg)

| Command | What it does | Main output |
|---|---|---|
| `afdb select` | Applies the cluster pLDDT gate to the cluster summary (file 2) | `afdb_clusters_avgplddt_gt85.parquet` |
| `afdb members` | Expands the `cluFlag` 1 members (file 1) of the selected clusters | `afdb_cluster_members_avgplddt_gt85.parquet` |
| `afdb universe` | Joins the members with `accession_ids.csv`, applies the model rules and ranks the models | `afdb_production_model_universe_avgplddt_gt85.parquet`, `production_universe_manifest.json` |
| `afdb batch prepare` | Cuts a slice of the universe by rank into its own workspace | `<batch>/batch_manifest.json` |
| `afdb batch run` | Downloads, parses, exports, compacts and completes the batch, the only way to run these stages; resumes where it stopped | `<batch>/final/` |
| `afdb batch complete` | The complete stage alone: validates the batch and marks it COMPLETE | `<batch>/batch_manifest.json` |
| `afdb batch finalize` | Checks the COMPLETE batches and writes the dataset manifest | `dataset_manifest.json` |
| `afdb split` | Assigns train / validation / test by cluster and audits the batches | `cluster_split.parquet`, `model_split.parquet`, `split_manifest.json` |
| `afdb batch pae` | Optional: downloads and summarises the PAE of a COMPLETE batch | `pae_manifest.json`, `step4c_pae_metadata.parquet` |

`afdb <command> --help` documents every option. The stages of a batch read their settings
from the configs that `afdb batch prepare` writes into it (`<batch>/config/`).

## Installation

Linux x86-64 or WSL2 and [conda](https://conda-forge.org/download/) or
miniforge.

```bash
git clone https://github.com/marcos-bioinformatics/afdb-curated-structures.git
cd afdb-curated-structures
conda env create -f environment.yml   # Python 3.11, DSSP, MMseqs2, Foldseek
conda activate afdb
pip install -e .
pytest                                # 349 tests, no network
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
- The mmCIF files are downloaded by the pipeline from AlphaFold DB.

## Usage

```bash
# 1. Universe (tables only)
afdb select   --source-dir SRC --downloaded-on 2026-10-30 --output-dir OUT
afdb members  --source-dir SRC --output-dir OUT
afdb universe --output-dir OUT --accessions accession_ids.csv \
              --source-commit "$(git rev-parse --short HEAD)"

# 2. One batch of the universe
afdb batch prepare --universe OUT/afdb_production_model_universe_avgplddt_gt85.parquet \
    --batch-id b000 --rank-start auto --count 200 --workspace-root WORK
afdb batch run --batch-root WORK/b000
afdb batch finalize --batch-manifest WORK/b000/batch_manifest.json \
    --production-universe-manifest OUT/production_universe_manifest.json \
    --output WORK/dataset_manifest.json --source-commit "$(git rev-parse --short HEAD)"

# 3. Split and leakage audit
afdb split --universe OUT/afdb_production_model_universe_avgplddt_gt85.parquet \
    --out WORK/split --dataset-manifest WORK/dataset_manifest.json
```

`SRC` is the directory with the cluster files. The cluster gate, the number of
members per cluster (`--max-members-per-cluster`), the per-model pLDDT threshold
and the split thresholds are options or configuration values, so each user can
choose them for their own problem.

**Quick test.** [examples/run_demo.sh](examples/run_demo.sh) runs steps 2 and 3
on the first 200 models of the universe (about 50 MB of downloads, a few
minutes). [examples/](examples/) holds the outputs of that run.

A new batch of 100,000 models needs about 60 GB of free disk to start and
keeps about 27 GB. [docs/OPERATIONS.md](docs/OPERATIONS.md) explains the batch
lifecycle, resume and retry, the download rate-limit policy and the PAE step.

## Outputs

```
WORK/
├── b000/                               one batch
│   ├── batch_manifest.json             state, counts, hashes, failures by class
│   ├── data/                           raw mmCIF files and intermediate tables
│   └── final/
│       ├── afdb_cif_only_model_metadata_full.parquet    one row per training model
│       ├── training_backbone_shards/                    per-residue backbones
│       ├── cif_only_exclusions.parquet                  excluded models and why
│       └── provenance.parquet                           times and paths of the run
├── dataset_manifest.json               the COMPLETE batches of one universe
└── split/
    ├── cluster_split.parquet           train / val / test and tier of every cluster
    ├── model_split.parquet             models of the batches: split and closest train sequence and structure
    └── split_manifest.json             thresholds, counts, audit and tiers
```

Each training model carries its cluster (representative, cluster pLDDT and
size, dark flag, taxon), the outcome of its parse and the integrity checks the
exclusions rest on (chains, breaks, lengths, backbone completeness), its
confidence (mean pLDDT, pLDDT bands, low-confidence tails and internal spans),
its secondary structure fractions and its shape and packing (radius of
gyration, contacts by sequence range). The backbone shards hold, per residue,
the amino acid, the N, CA, C and O coordinates, the pLDDT, the DSSP state and
the phi, psi and omega angles. [docs/COLUMNS.md](docs/COLUMNS.md) describes
every column.

Two runs of the same batch write byte-identical files in `final/`, except
`provenance.parquet`.

## Known limitations

- **Scale.** The whole universe has not been downloaded (see *Where it
  stands*), so the split audit has only run on small batches. The tiers of a
  partial audit are marked provisional: `fold_novel` only means that no audited
  train model is structurally similar.
- **Cluster pLDDT.** The gate uses the pLDDT values published with the AFDB
  clusters; their page does not say whether they were recomputed on the v6
  models. The per-model threshold bounds it: every training model has a mean
  pLDDT of at least 70 on its own v6 coordinates.
- **Monomers only.** Models with more than one chain, chain breaks or a length
  that does not match the universe are excluded. Signal peptides and
  transmembrane segments are not annotated.

[docs/OPERATIONS.md](docs/OPERATIONS.md#known-limitations-and-sensitivity) lists
the rest.

## Data sources and terms of use

- **AlphaFold DB** (model files, `accession_ids.csv`) — CC BY 4.0. Jumper et
  al., *Nature* 596, 583–589 (2021); Varadi et al., *Nucleic Acids Res.* 52,
  D368–D375 (2024).
- **AFDB clusters** — Barrio-Hernández et al., *Nature* 622, 637–645 (2023).

The files derived from AlphaFold DB in `tests/data/` and `examples/` are under
CC BY 4.0; [NOTICE](NOTICE) lists them and what was changed.

Software: Foldseek (van Kempen et al., 2024), MMseqs2 (Steinegger & Söding,
2017), DSSP (Kabsch & Sander, 1983; Hekkelman et al., 2025) and GEMMI (Wojdyr,
2022). [CITATION.cff](CITATION.cff) has every reference.

## Citation, license and contact

If you use afdb-curated-structures, please cite it as described in
[CITATION.cff](CITATION.cff) (GitHub shows it under *Cite this repository*).
The code is released under the [MIT License](LICENSE). Questions and bug
reports: [GitHub issues](https://github.com/marcos-bioinformatics/afdb-curated-structures/issues).
