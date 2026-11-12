"""The versions of the Step 3 parse outputs, defined once.

afdb.parse writes them into every model and backbone row (the backbone schema version into the
backbone rows only), afdb.state records them in the parse state and refuses to resume a parse
written by other versions, and afdb.export accepts only backbone shards of
BACKBONE_SCHEMA_VERSION. A change of the parse outputs bumps PARSER_VERSION, and the schema
version of the shards whose columns or types change.
"""

# 0.3.0: per-residue psi, contact ranges, PCA shape and pLDDT tails (geometry), float32
# coordinates, shards of models_per_output_shard models, no pilot columns.
# 0.4.0: DSSP secondary structure (afdb.dssp): dssp_ss8 per residue in the backbone shards,
# dssp_fraction_helix/strand/coil, dssp_status and dssp_version per model.
# 0.5.0: the CASP contact ranges (short_range_* added, medium_range_* and long_range_* redefined,
# very_long_range_* removed); parse error messages name the CIF relative to the batch root; no
# model_length_bin, n_nonpolymer_chains, plddt_atom_consistency_max_range or expected_gzip_path.
# 0.6.0: the model metadata keeps the columns docs/COLUMNS.md describes (the published table
# goes from 303 to 101 columns): no aliases, bond-length statistics, copies of the file-level
# ModelCIF metadata or columns constant for AlphaFold DB models. The values of the columns kept
# and the backbone rows (but their pipeline_version and model_schema_version) are those of 0.5.0.
PARSER_VERSION = "step3c-parser-0.6.0"
# Model shards: 4 since parser 0.6.0, for the columns above.
MODEL_SCHEMA_VERSION = 4
# Backbone shards: 4 since parser 0.5.0, for the changes that version 3 (float32 pLDDT) did not
# record: float32 coordinates (0.3.0) and dssp_ss8 (0.4.0).
BACKBONE_SCHEMA_VERSION = 4
