# Columns

What every column of the per-model metadata and of the per-residue backbone rows means.

The metadata of the active models (every `PARSED_OK` model, whatever its pLDDT) is
`final/afdb_cif_only_model_metadata_full.parquet`, one row per active model of a batch: the columns of the universe, then those of the Step 3 parse
with the prefix `cif_`, then two export columns (a third, `coordinates_version`, follows
`model_version`). The Step 3 parse writes the same columns
without the prefix, for every requested model, in `data/parquet/step3c_model_metadata.parquet`
(null for the models without a parse). There the counts are stored as floating-point numbers,
because of those nulls, and the published table keeps their type. The compact export
`final/afdb_cif_only_model_metadata_compact.csv.gz` holds 55 of these columns
(`afdb.export.COMPACT_COLUMNS`).

pLDDT values are those of AlphaFold DB (0-100). Distances are in Angstrom. "Residues" are the
residues with coordinates of the polymer chains, in the order of the backbone rows.

## Identity and universe

From the production universe (`afdb universe`), unprefixed.

| Column | Meaning |
|---|---|
| `global_rank` | Rank of the model in the deterministic shuffle of the universe (`SHA256('20260809\t' + model_id)`, then `model_id`); batches are rank intervals and training shards follow it |
| `model_id` | AlphaFold DB model id (`AF-<accession>-F<n>`, or an opaque `AF-<digits>` id) |
| `accession` | UniProt accession of the model |
| `entry_id` | Member id of the model in the AFDB clusters files (its accession) |
| `model_version` | AlphaFold DB version of the model in the universe, the file the pipeline downloads (see `coordinates_version`) |
| `model_start`, `model_end` | First and last residue of the model in the UniProt sequence |
| `model_length` | Residues of the model, `model_end - model_start + 1` |
| `length_bin` | Bin of `model_length` (`40-49`, `50-99`, `100-199`, `200-399`, `400-799`, `800-1200` with the default lengths of the universe) |
| `rep_id` | Representative of the Foldseek cluster of the model: group by it to split train, validation and test by cluster |
| `is_representative` | The model is its cluster's representative |
| `is_dark` | `isDark` of the AFDB clusters: 1 for a dark cluster, without functional annotation |
| `n_members` | Members of the cluster (`nMem`) |
| `rep_length` | Length of the representative (`repLen`) |
| `avg_length` | Mean length of the members (`avgLen`) |
| `rep_plddt` | Mean pLDDT of the representative (`repPlddt`) |
| `avg_plddt` | Mean pLDDT of the members (`avgPlddt`) |
| `member_tax_id` | NCBI taxon of the model's organism (`taxId`) |
| `cluster_lca_tax_id` | Lowest common ancestor taxon of the cluster (`LCAtaxId`) |
| `cif_model_id_pattern_valid` | `model_id` is `AF-<accession>-F<n>` with the model's own accession (false for opaque ids) |
| `cif_software_names_pipe` | Software the CIF names (`_software.name`, `\|`-joined): `AlphaFold\|dssp` for the AlphaFold Monomer v2.0 models, `ColabFold\|...` for the ColabFold ones |
| `cif_software_versions_pipe` | Their versions (`_software.version`, `\|`-joined, repeated values once) |

## Parse outcome

| Column | Meaning |
|---|---|
| `cif_file_exists` | The CIF file was found in the batch's raw storage |
| `cif_file_sha256` | SHA-256 of the parsed CIF file |
| `cif_download_state` | Download state of the model (`DOWNLOADED_UNPARSED` for a stored file) |
| `cif_parse_status` | `PARSED_OK`, `PARSED_WITH_WARNINGS`, `PARSE_FAILED` or `FILE_MISSING`; only `PARSED_OK` models can be active |
| `cif_parse_reason_codes` | `OK`, the warning codes joined with `\|`, the exception type of a failure or `FILE_MISSING` |
| `cif_parse_warning_count` | Number of warning codes |

The warning codes, each resting on columns of the next section: `MODEL_ID_METADATA_MISMATCH`,
`ACCESSION_MISMATCH`, `SEQUENCE_RANGE_MISMATCH` (the comparison statuses), `COORDINATE_LENGTH_MISMATCH`
(`cif_exact_coordinate_length_match`), `INTRACHAIN_BREAKS` (`cif_n_intrachain_breaks_union`),
`MULTICHAIN_MODEL` (`cif_n_polymer_chains`), `MULTI_MODEL_CIF` (`cif_n_models`) and
`PLDDT_OUT_OF_RANGE` (`cif_plddt_values_in_range`).

### Integrity

| Column | Meaning |
|---|---|
| `cif_n_models` | Models in the CIF file (`pdbx_PDB_model_num`); more than 1 is `MULTI_MODEL_CIF` |
| `cif_n_chains` | Polymer chains summed over the models of the file; equal to `cif_n_polymer_chains` in a single-model file |
| `cif_n_polymer_chains` | Distinct polymer chains (`label_asym_id`); more than 1 is `MULTICHAIN_MODEL` |
| `cif_n_polymer_entities` | Polymer entities (`_entity`) |
| `cif_structural_scope_class` | `SINGLE_POLYMER_CHAIN`, `MULTI_POLYMER_CHAIN` or `MULTI_MODEL` |
| `cif_monomer_candidate_strict` | One model, one polymer entity and one chain (required by the PAE step) |
| `cif_model_id_comparison_status` | The model ids the CIF gives (`_entry.id`, `_struct.entry_id`, the data block name, an `AF-` code of `_database_2`) against `model_id`: `MATCH`, `MISMATCH`, `AMBIGUOUS` (several ids) or `NOT_AVAILABLE` |
| `cif_accession_comparison_status` | The target accession of the CIF (`_ma_target_ref_db_details`) against `accession`: `MATCH`, `MISMATCH` or `NOT_AVAILABLE` |
| `cif_sequence_range_comparison_status` | The target residue range of the CIF against `model_start`-`model_end`: `MATCH`, `MISMATCH`, `NOT_AVAILABLE` or `NOT_EVALUABLE` (one end missing or not a number) |
| `cif_n_polymer_residues` | Residues |
| `cif_n_coordinate_residues` | Residues (the same count, a column of the compact export) |
| `cif_coordinate_sequence_length` | Length of the one-letter sequence of the residues (the same count, the PAE expected length) |
| `cif_canonical_sequence_length` | Length of the sequence of the only polymer entity (`_entity_poly`); null with several entities or none |
| `cif_exact_coordinate_length_match` | Residues equal `model_length`; false is `COORDINATE_LENGTH_MISMATCH` |
| `cif_exact_canonical_length_match` | `cif_canonical_sequence_length` equals `model_length`; null without a canonical sequence |
| `cif_n_intrachain_sequence_index_gaps` | Consecutive residues of a chain whose `label_seq_id` is not the next one |
| `cif_n_intrachain_ca_ca_breaks` | Consecutive residues of a chain whose CA-CA distance is outside `qc.ca_ca_min_warning`-`qc.ca_ca_max_warning` (2.5-4.5) |
| `cif_n_intrachain_c_n_breaks` | Consecutive residues of a chain whose C-N peptide distance is outside `qc.c_n_min_warning`-`qc.c_n_max_warning` (1.0-1.8) |
| `cif_n_intrachain_breaks_union` | Consecutive residues with any of the three breaks; more than 0 is `INTRACHAIN_BREAKS` |
| `cif_has_intrachain_breaks` | `cif_n_intrachain_breaks_union` is more than 0 |
| `cif_fraction_in_largest_segment` | Fraction of the residues in the longest contiguous segment (no chain change, no break) |
| `cif_n_residues_with_CA` | Residues with a CA atom |
| `cif_n_residues_with_NCACO` | Residues with the four backbone atoms N, CA, C and O |
| `cif_backbone_complete_fraction` | `cif_n_residues_with_NCACO` over the residues |
| `cif_coordinate_nan_count` | Atom coordinates (x, y or z) that are not a number, over every atom site |
| `cif_coordinate_inf_count` | Infinite atom coordinates, over every atom site |

## Confidence

The per-residue pLDDT is the local pLDDT of the ModelCIF quality metrics (`_ma_qa_metric_local`),
or the CA B-factor of a residue without one. The tails and spans are measured per chain and
summed over chains (the longest span: the maximum); a non-finite pLDDT is not low.

| Column | Meaning |
|---|---|
| `cif_qa_global_plddt` | Global pLDDT the CIF reports (`_ma_qa_metric_global`, rounded as in AlphaFold DB); for a v4 file (`coordinates_version` 4), whose value is the per-atom mean, the per-residue mean rounded to two decimals as in v6 |
| `cif_plddt_mean` | Mean per-residue pLDDT; `afdb batch finalize` selects the models with at least `--min-model-plddt` (70 by default) |
| `cif_plddt_median`, `cif_plddt_min` | Median and minimum per-residue pLDDT |
| `cif_plddt_q05`, `cif_plddt_q10`, `cif_plddt_q25` | 5th, 10th and 25th percentiles of the per-residue pLDDT |
| `cif_fraction_plddt_ge_90` | Fraction of residues with pLDDT >= 90 (very high confidence) |
| `cif_fraction_plddt_70_90` | Fraction with 70 <= pLDDT < 90 (confident) |
| `cif_fraction_plddt_50_70` | Fraction with 50 <= pLDDT < 70 (low) |
| `cif_fraction_plddt_lt_50` | Fraction with pLDDT < 50 (very low) |
| `cif_plddt_values_in_range` | The model has finite pLDDT values, all within 0-100; false is `PLDDT_OUT_OF_RANGE` |
| `cif_longest_plddt_lt_50_span`, `cif_longest_plddt_lt_70_span` | Longest run of consecutive residues below 50 (70), terminal tails included |
| `cif_n_terminal_plddt_lt_50_tail_length`, `cif_n_terminal_plddt_lt_70_tail_length` | Residues of the run below 50 (70) that starts at the N-terminus, 0 if the first residue is not low |
| `cif_c_terminal_plddt_lt_50_tail_length`, `cif_c_terminal_plddt_lt_70_tail_length` | The same at the C-terminus |
| `cif_internal_plddt_lt_50_span_count`, `cif_internal_plddt_lt_70_span_count` | Runs below 50 (70) that touch neither end |
| `cif_longest_internal_plddt_lt_50_span`, `cif_longest_internal_plddt_lt_70_span` | Longest of those internal runs |

## Shape and packing

Over the CA atoms with finite coordinates. A contact is two CA atoms within 8 A
(`qc.ca_contact_cutoff_angstrom`) at a sequence separation `s = |i - j|` of their `label_seq_id`s;
pairs on different chains count as long range. The densities are per residue. The three ranges are
those of CASP, which counts CB atoms: see [Contact columns](OPERATIONS.md#contact-columns).

| Column | Meaning |
|---|---|
| `cif_ca_radius_of_gyration` | Radius of gyration of the CA atoms |
| `cif_ca_rg_normalized` | Radius of gyration over `2.2 N^0.38`, the globular scaling: about 1 for a compact domain, more for extended or multi-domain models |
| `cif_ca_max_pairwise_distance` | Largest CA-CA distance, the diameter of the model |
| `cif_ca_pca_extent_1`, `cif_ca_pca_extent_2`, `cif_ca_pca_extent_3` | Extent (max - min) of the CA atoms along their principal axes, by decreasing variance |
| `cif_ca_contacts_8A`, `cif_ca_contact_density` | Contacts with `s >= 3` (`qc.ca_contact_min_sequence_separation`): every non-trivial contact |
| `cif_short_range_ca_contacts_8A`, `cif_short_range_contact_density` | Contacts with `6 <= s <= 11` |
| `cif_medium_range_ca_contacts_8A`, `cif_medium_range_contact_density` | Contacts with `12 <= s <= 23` |
| `cif_long_range_ca_contacts_8A`, `cif_long_range_contact_density` | Contacts with `s >= 24` |
| `cif_omega_cis_fraction` | Fraction of the peptide bonds with a defined omega that are cis (`\|omega\| <= 30` degrees) |
| `cif_omega_noncanonical_fraction` | Fraction that are neither cis nor trans (more than 30 degrees from both 0 and 180) |

## Secondary structure

DSSP (`mkdssp` >= 4) on every parsed model; see
[Secondary structure (DSSP)](OPERATIONS.md#secondary-structure-dssp). The fractions are over all
residues; on a DSSP failure they are null and the model stays.

| Column | Meaning |
|---|---|
| `cif_dssp_fraction_helix` | Fraction of residues in a helix (DSSP H, G or I) |
| `cif_dssp_fraction_strand` | Fraction in a strand or bridge (E or B) |
| `cif_dssp_fraction_coil` | Fraction of the others (turn, bend, polyproline or none) |
| `cif_dssp_status` | `OK`, `DISABLED`, `TIMEOUT`, `FAILED` or `UNALIGNED` (the DSSP residues are not the parsed ones) |
| `cif_dssp_version` | Version of `mkdssp` |

## Versions and export

| Column | Meaning |
|---|---|
| `cif_pipeline_version` | Version of the parser that wrote the row (`afdb.versions.PARSER_VERSION`) |
| `cif_model_schema_version` | Version of the columns of the row (`afdb.versions.MODEL_SCHEMA_VERSION`) |
| `coordinates_version` | AlphaFold DB version of the parsed CIF file (export column, after `model_version`, also in the compact export and the selected models of `afdb batch finalize`): `model_version`, or 4 for a v4 file imported with `afdb batch import --allow-v4` |
| `final_status` | `COMPLETE`: an active model with its metadata and backbone row (compact export column) |
| `warnings` | Empty for an active model (compact export column) |

## Step 3 metadata only

`data/parquet/step3c_model_metadata.parquet` also has these columns. The export moves the first
four to `final/provenance.parquet` (paths relative to the batch root), since they change from one
run to the next, and leaves out the last two, null for every active model.

| Column | Meaning |
|---|---|
| `parsed_at_utc` | When the model was parsed |
| `parse_elapsed_seconds` | How long its parse took |
| `expected_raw_path` | Where the CIF file was looked for |
| `discovered_path` | Where it was found (null when missing) |
| `error_type` | Exception type of a failed parse |
| `error_message` | Its message (the CIF named relative to the batch root) |

## Backbone rows

One row per parsed model in the canonical shards (`data/parquet/step3c/backbone_shards/`) and per
active model in `final/training_backbone_shards/`. Per-residue columns are lists, one value per
residue, all of the same length; a missing atom has NaN coordinates and a 0 in its mask.

| Column | Meaning |
|---|---|
| `model_id` | AlphaFold DB model id |
| `pipeline_version` | Version of the parser that wrote the row |
| `model_schema_version` | Version of the model metadata columns written with it |
| `backbone_schema_version` | Version of these columns (`afdb.versions.BACKBONE_SCHEMA_VERSION`) |
| `chain_ids` | `label_asym_id` of every residue |
| `label_seq_ids` | `label_seq_id` of every residue |
| `auth_seq_ids` | Author residue number of every residue |
| `insertion_codes` | Insertion code of every residue (empty without one) |
| `residue_names_3` | Three-letter residue names |
| `residue_letters_1` | One-letter sequence, `X` for a non-standard residue (a string) |
| `plddt` | Per-residue pLDDT (float32) |
| `n_coords`, `ca_coords`, `c_coords`, `o_coords` | N, CA, C and O coordinates, `[x, y, z]` per residue (`output.coordinate_dtype`, float32 by default) |
| `atom_masks` | `[N, CA, C, O]` presence flags (1 or 0) per residue |
| `backbone_complete_mask` | 1 for a residue with the four backbone atoms |
| `segment_ids` | Contiguous segment of every residue, from 0: a new one at every chain change and intrachain break |
| `phi` | `dihedral(C(i-1), N(i), CA(i), C(i))` in degrees; NaN at a chain start, a break or a missing atom |
| `psi` | `dihedral(N(i), CA(i), C(i), N(i+1))`; NaN at a chain end, a break or a missing atom |
| `omega` | `dihedral(CA(i-1), C(i-1), N(i), CA(i))`, the peptide bond i-1 to i; NaN as `phi` |
| `dssp_ss8` | DSSP state of every residue: H, G, I, E, B, T, S or `-` (a string, null on a DSSP failure) |

## Not in the metadata

Parser 0.6.0 (model schema 4) dropped from the 0.5.0 metadata: aliases of kept columns (for
example `n_polymer_chain_instances`, `n_sequence_index_gaps`, `parser_version`), the bond-length
statistics of N-CA, CA-C, C-O, C-N and CA-CA, the copies of the file-level ModelCIF metadata and the
global QA tables, counts that are constant for AlphaFold DB models (altlocs, occupancies, waters,
ligands, hydrogens), differences derivable from kept columns, and the model sequence, which is
`residue_letters_1` of the backbone rows.
