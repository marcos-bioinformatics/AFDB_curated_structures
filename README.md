# afdb-curated-structures

A reproducible pipeline that builds a non-redundant, high-quality training-structure dataset
from AlphaFold DB v6: it selects models from the AFDB Foldseek clusters, downloads and parses
their mmCIF files with full per-model and per-residue metadata, and assigns a train/val/test
split by cluster with a sequence and structure leakage audit. Everything runs through one
command-line tool, `afdb`.

Documentation in progress. Operating notes for production batches are in
[docs/OPERATIONS.md](docs/OPERATIONS.md).

## License and citation

The code is released under the MIT License ([LICENSE](LICENSE)). The data files derived from
AlphaFold DB in `tests/data/` and `examples/` are under CC BY 4.0: [NOTICE](NOTICE) lists them
and what was changed. [CITATION.cff](CITATION.cff) gives the citation of this software and of
the resources it builds on (AlphaFold DB, the AlphaFold DB clusters, Foldseek, MMseqs2, DSSP,
gemmi).
