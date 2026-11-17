# Example: a 200-model run of steps 4 to 6

This folder holds samples of a small run of steps 4, 5 and 6 on the universe capped at one model
per cluster (`afdb universe --max-members-per-cluster 1`: 203,138 AlphaFold DB v6 models, one per
Foldseek cluster with a representative pLDDT above 90 and a mean pLDDT above 85). The run takes the
200 models of `global_rank` 100,001 to 100,200 as one batch, `b000`, and:

1. `afdb batch prepare` cuts the slice and writes the batch;
2. `afdb batch import` imports their CIF files (all 200 were at hand, from an earlier run that had
   downloaded them from AlphaFold DB), so `afdb batch run` downloads nothing, parses them and
   completes the batch;
3. `afdb finalize` keeps the models that parsed without warning and have a mean pLDDT of at least
   70, and writes the dataset;
4. `afdb pae --from` imports the AlphaFold DB PAE files of those models (also at hand from the same
   earlier run) and writes their PAE metrics.

An imported v6 file gives the same outputs as a downloaded one. The manifests record the code that
made the run (`provenance`: afdb 1.0.0 and its commit).

## Reproduce

You need the environment of the repository (`afdb`, `mkdssp`) and the universe directory `OUT` of
[the README](../README.md#a-worked-example). From the repository root:

```bash
AFDB_UNIVERSE=OUT/universe_k1.parquet AFDB_RANK_START=100001 AFDB_PAE=1 \
    bash examples/run_demo.sh afdb_demo
```

Without `AFDB_CIF_DIR` and `AFDB_PAE_DIR` (directories of files you already have), the script
downloads the files from AlphaFold DB (about 26 MB for 200 models; a few minutes at the rate of
the EBI file server). Its header lists the variables it reads; `afdb_demo/logs/` keeps the output
and the wall time of every step.

## Measured numbers

Linux on a 32-thread machine, default options (`afdb batch run` with 8 parse processes):

| Step | Wall time | Exit code |
|---|---:|---:|
| `afdb batch prepare` | 0.4 s | 0 |
| `afdb batch import` (200 files found among the 1,000 of the earlier run) | 1.0 s | 0 |
| `afdb batch run` (no download; parse with DSSP, complete) | 13.6 s | 0 |
| `afdb finalize` | 0.4 s | 0 |
| `afdb pae --from` (200 files imported, no download) | 1.1 s | 0 |

- **Batch**: 200 models, all `PARSED_OK` with DSSP; one cluster each (197 of them the
  representative's model), 40 to 529 residues (median 95). No download and no failure.
- **Dataset**: every model has a mean pLDDT of at least 85, so all 200 pass the default threshold
  of 70; 90 would keep 199, 92 would keep 127 and 95 would keep 35 (`dataset.json` counts the
  others by filter).
- **PAE**: 200 of 200 `OK`, `pae_version` 6 like their coordinates; a mean off-diagonal PAE of 1.9
  to 15.8 A.
- **Disk**: 26 MB for the batch, most of it the CIF files; 4 MB for the dataset with its PAE files.

## Files

| File | Content |
|---|---|
| [`run_demo.sh`](run_demo.sh) | the script of the run |
| [`b000/batch.json`](b000/batch.json) | the batch manifest after `afdb batch run`: status, slice, universe (fingerprint and Parquet sha256), options, counts, and the import and the run with their provenance |
| [`dataset/dataset.json`](dataset/dataset.json) | the dataset manifest: parameters, batches, counts by filter, fingerprint of the selected models, provenance and the sha256 of every file |
| [`dataset/models.parquet`](dataset/models.parquet) | one row per selected model: the universe columns, `coordinates_version`, `batch_id` and the quality columns ([docs/COLUMNS.md](../docs/COLUMNS.md)) |
| [`dataset/backbones/part-00000.first20.parquet`](dataset/backbones/part-00000.first20.parquet) | **truncated**: the first 20 rows of `backbones/part-00000.parquet`, the per-residue backbones |
| [`dataset/pae.parquet`](dataset/pae.parquet) | the PAE metrics of every selected model |
| [`dataset/pae.json`](dataset/pae.json) | the PAE manifest: provenance, counts by status and version, the sha256 of `pae.parquet` |
| `dataset/pae/files/` | one of the PAE files, gzip-compressed as `afdb pae` stores it |

The manifests describe the files of the run: the backbone sample is truncated (its sha256 is not
the one in `dataset.json`) and the CIF files, the state databases and the other PAE files are not
included. Paths in the manifests are relative to the batch or the dataset directory; the universe
of the run is not included, so its path does not resolve here (it is matched by sha256 and
fingerprint).

## Data license and attribution

[NOTICE](../NOTICE) states the license of this folder: the structures, metadata and PAE values are
derived from [AlphaFold DB](https://alphafold.ebi.ac.uk) data, available under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (Jumper et al., *Nature* 596, 583-589,
2021; Varadi et al., *Nucleic Acids Research* 52, D368-D375, 2024). The cluster fields (`rep_id`,
`n_members`, `rep_plddt`, `avg_plddt`) come from the AlphaFold DB clusters (Barrio-Hernandez et
al., *Nature* 622, 637-645, 2023), computed with Foldseek (van Kempen et al., *Nature
Biotechnology* 42, 243-246, 2024). Foldseek and MMseqs2 are not needed to run the pipeline.
