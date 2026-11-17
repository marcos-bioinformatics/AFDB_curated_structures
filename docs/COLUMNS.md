# Columns

Every column of the tables afdb writes: the universe (step 3), the dataset (step 5:
`models.parquet` and the backbones) and the PAE table (step 6). pLDDT values are those of AlphaFold
DB (0-100); distances are in Angstrom; "residues" are the residues with coordinates of the polymer
chains, in the order of the backbone rows.

## Universe

`universe[_k<K>].parquet` of `afdb universe`, one row per model, sorted by `global_rank`. These
columns open `models.parquet` too.

| Column | Meaning |
|---|---|
| `global_rank` | Rank of the model in the fixed pseudo-random order of the universe, `SHA256('20260809\t' + model_id)` then `model_id`; batches are rank intervals |
| `rep_id` | Representative of the model's Foldseek cluster: group by it to split train, validation and test by cluster |
| `entry_id` | Member id of the model in the AFDB clusters files (its accession) |
| `model_id` | AlphaFold DB model id, `AF-<accession>-F<n>` |
| `accession` | UniProt accession of the model |
| `model_version` | AlphaFold DB version of the model, the file downloaded from AlphaFold DB (6) |
| `model_start`, `model_end` | First and last residue of the model in the UniProt sequence |
| `model_length` | Residues of the model, `model_end - model_start + 1` |
| `length_bin` | Bin of `model_length`: `40-49`, `50-99`, `100-199`, `200-399`, `400-799`, `800-1200` with the default lengths |
| `is_representative` | The model is its cluster's representative |
| `is_dark` | `isDark` of the AFDB clusters: 1 for a dark cluster, without functional annotation |
| `n_members` | Members of the cluster (`nMem`) |
| `rep_length`, `avg_length` | Length of the representative and mean length of the members (`repLen`, `avgLen`) |
| `rep_plddt`, `avg_plddt` | pLDDT of the representative and mean pLDDT of the members (`repPlddt`, `avgPlddt`): the cluster filter of step 2 |
| `member_tax_id` | NCBI taxon of the model's organism (`taxId`) |
| `cluster_lca_tax_id` | Lowest common ancestor taxon of the cluster (`LCAtaxId`) |
| `cluster_universe_size` | Models of the cluster in the universe before the cap of `--max-members-per-cluster` |

## Dataset

`models.parquet` of `afdb finalize`, one row per selected model in `global_rank` order: the
universe columns, `coordinates_version` after `model_version`, then these columns and the quality
columns of the next sections, all prefixed `cif_`.

| Column | Meaning |
|---|---|
| `coordinates_version` | AlphaFold DB version of the parsed CIF file, the one its revision history ends at: `6`, or `4` for a v4 file imported with `afdb batch import --allow-v4` or downloaded when 4 is the model's version |
| `batch_id` | The batch the model was parsed in |
| `cif_file_sha256` | SHA-256 of the parsed CIF file |
| `backbone_file`, `backbone_row` | Where its backbone is: the file under the dataset directory and the row in it |

### Integrity

The dataset holds only models that parsed without warning (`PARSED_OK`); a warning is the failure
of one of these checks: `MODEL_ID_METADATA_MISMATCH`, `ACCESSION_MISMATCH`, `SEQUENCE_RANGE_MISMATCH`
(the comparison statuses), `COORDINATE_LENGTH_MISMATCH`, `INTRACHAIN_BREAKS`, `MULTICHAIN_MODEL`,
`MULTI_MODEL_CIF`, `PLDDT_OUT_OF_RANGE`, `COORDINATES_NOT_FINITE` (`cif_coordinate_nan_count` or
`cif_coordinate_inf_count` above 0) and `BACKBONE_INCOMPLETE` (`cif_n_residues_with_NCACO` below the
residues). `dataset.json` counts them (`parse_warning_codes`).

| Column | Meaning |
|---|---|
| `cif_software_names_pipe`, `cif_software_versions_pipe` | Software the CIF names and their versions (`_software`, `\|`-joined), such as `AlphaFold\|dssp` |
| `cif_n_models` | Models in the CIF file (`pdbx_PDB_model_num`) |
| `cif_n_chains` | Polymer chains summed over the models of the file |
| `cif_n_polymer_chains` | Distinct polymer chains (`label_asym_id`) |
| `cif_n_polymer_entities` | Polymer entities (`_entity`) |
| `cif_structural_scope_class` | `SINGLE_POLYMER_CHAIN`, `MULTI_POLYMER_CHAIN` or `MULTI_MODEL` |
| `cif_monomer_candidate_strict` | One model, one polymer entity and one chain (step 6 needs it) |
| `cif_model_id_comparison_status` | The ids the CIF gives the model (`_entry.id`, `_struct.entry_id`, the data block, an `AF-` code of `_database_2`) against `model_id`: `MATCH`, `MISMATCH`, `AMBIGUOUS` or `NOT_AVAILABLE` |
| `cif_accession_comparison_status` | The target accession of the CIF (`_ma_target_ref_db_details`) against `accession` |
| `cif_sequence_range_comparison_status` | The target residue range of the CIF against `model_start`-`model_end` (`NOT_EVALUABLE`: one end missing) |
| `cif_n_polymer_residues`, `cif_n_coordinate_residues` | Residues |
| `cif_coordinate_sequence_length` | Length of the one-letter sequence of the residues (the expected size of the PAE) |
| `cif_canonical_sequence_length` | Length of the sequence of the only polymer entity (`_entity_poly`); null with several or none |
| `cif_exact_coordinate_length_match` | Residues equal `model_length` |
| `cif_exact_canonical_length_match` | `cif_canonical_sequence_length` equals `model_length`; null without it |
| `cif_n_intrachain_sequence_index_gaps` | Consecutive residues of a chain whose `label_seq_id` is not the next one |
| `cif_n_intrachain_ca_ca_breaks` | Consecutive residues whose CA-CA distance is outside 2.5-4.5 A |
| `cif_n_intrachain_c_n_breaks` | Consecutive residues whose C-N peptide distance is outside 1.0-1.8 A |
| `cif_n_intrachain_breaks_union`, `cif_has_intrachain_breaks` | Consecutive residues with any of the three breaks, and whether there is one |
| `cif_fraction_in_largest_segment` | Fraction of the residues in the longest contiguous segment |
| `cif_n_residues_with_CA`, `cif_n_residues_with_NCACO` | Residues with a CA atom, and with N, CA, C and O |
| `cif_backbone_complete_fraction` | `cif_n_residues_with_NCACO` over the residues |
| `cif_coordinate_nan_count`, `cif_coordinate_inf_count` | Atom coordinates that are not a number, or infinite |

### Confidence

The per-residue pLDDT is the local pLDDT of the ModelCIF quality metrics, or the CA B-factor of a
residue without one. Tails and spans are measured per chain; a non-finite pLDDT is not low.

| Column | Meaning |
|---|---|
| `cif_qa_global_plddt` | Global pLDDT the CIF reports (`_ma_qa_metric_global`); for v4 coordinates (`coordinates_version` 4), whose value is the per-atom mean, the per-residue mean rounded to two decimals as in v6 |
| `cif_plddt_mean` | Mean per-residue pLDDT: `afdb finalize --min-model-plddt` filters on it |
| `cif_plddt_median`, `cif_plddt_min` | Median and minimum |
| `cif_plddt_q05`, `cif_plddt_q10`, `cif_plddt_q25` | 5th, 10th and 25th percentiles |
| `cif_fraction_plddt_ge_90`, `cif_fraction_plddt_70_90` | Fraction of residues with pLDDT >= 90 (very high), and 70 to 90 (confident) |
| `cif_fraction_plddt_50_70`, `cif_fraction_plddt_lt_50` | Fraction with 50 to 70 (low), and below 50 (very low) |
| `cif_plddt_values_in_range` | Finite pLDDT values, all within 0-100 |
| `cif_longest_plddt_lt_50_span`, `cif_longest_plddt_lt_70_span` | Longest run of residues below 50 (70), tails included |
| `cif_n_terminal_plddt_lt_50_tail_length`, `cif_n_terminal_plddt_lt_70_tail_length` | Residues of the run below 50 (70) at the N-terminus |
| `cif_c_terminal_plddt_lt_50_tail_length`, `cif_c_terminal_plddt_lt_70_tail_length` | The same at the C-terminus |
| `cif_internal_plddt_lt_50_span_count`, `cif_internal_plddt_lt_70_span_count` | Runs below 50 (70) that touch neither end |
| `cif_longest_internal_plddt_lt_50_span`, `cif_longest_internal_plddt_lt_70_span` | The longest of them |

### Shape and packing

Over the CA atoms with finite coordinates. A contact is two CA atoms within 8 A at a sequence
separation `s = |i - j|` of at least 3; pairs on different chains count as long range. The ranges
are those of CASP, which counts CB atoms: these CA counts are not CASP values. Densities are per
residue.

| Column | Meaning |
|---|---|
| `cif_ca_radius_of_gyration` | Radius of gyration |
| `cif_ca_rg_normalized` | Radius of gyration over `2.2 N^0.38`, that of a compact globular protein of N residues: about 1 for a compact domain |
| `cif_ca_max_pairwise_distance` | Largest CA-CA distance |
| `cif_ca_pca_extent_1`, `cif_ca_pca_extent_2`, `cif_ca_pca_extent_3` | Extent along the principal axes, by decreasing variance |
| `cif_ca_contacts_8A`, `cif_ca_contact_density` | Contacts with `s >= 3` |
| `cif_short_range_ca_contacts_8A`, `cif_short_range_contact_density` | Contacts with `6 <= s <= 11` |
| `cif_medium_range_ca_contacts_8A`, `cif_medium_range_contact_density` | Contacts with `12 <= s <= 23` |
| `cif_long_range_ca_contacts_8A`, `cif_long_range_contact_density` | Contacts with `s >= 24` |
| `cif_omega_cis_fraction` | Fraction of the peptide bonds that are cis (`\|omega\| <= 30` degrees) |
| `cif_omega_noncanonical_fraction` | Fraction that are neither cis nor trans (more than 30 degrees from 0 and 180) |

### Secondary structure

DSSP (`mkdssp` >= 4) on every parsed model. On a DSSP failure the fractions are null and the
model stays.

| Column | Meaning |
|---|---|
| `cif_dssp_fraction_helix` | Fraction of residues in a helix (DSSP H, G or I) |
| `cif_dssp_fraction_strand` | Fraction in a strand or bridge (E or B) |
| `cif_dssp_fraction_coil` | Fraction of the others |
| `cif_dssp_status` | `OK`, `DISABLED` (`--no-dssp`), `TIMEOUT`, `FAILED` or `UNALIGNED` |
| `cif_dssp_version` | Version of `mkdssp` |

## Backbones

`backbones/part-NNNNN.parquet` of `afdb finalize`, one row per selected model, in the order of
`models.parquet` (5,000 per file). Per-residue columns are lists of the same length; a missing atom
has NaN coordinates and a 0 in its mask.

| Column | Meaning |
|---|---|
| `model_id` | AlphaFold DB model id |
| `chain_ids`, `label_seq_ids`, `auth_seq_ids`, `insertion_codes` | Chain (`label_asym_id`), residue number, author residue number and insertion code of every residue |
| `residue_names_3` | Three-letter residue names |
| `residue_letters_1` | One-letter sequence, `X` for a non-standard residue (a string) |
| `plddt` | Per-residue pLDDT (float32) |
| `n_coords`, `ca_coords`, `c_coords`, `o_coords` | N, CA, C and O coordinates, `[x, y, z]` per residue (float32) |
| `atom_masks` | `[N, CA, C, O]` presence flags per residue |
| `backbone_complete_mask` | 1 for a residue with the four backbone atoms |
| `segment_ids` | Contiguous segment of every residue, from 0: a new one at every chain change and break |
| `phi`, `psi`, `omega` | Torsions in degrees: `phi(i) = C(i-1) N(i) CA(i) C(i)`, `psi(i) = N(i) CA(i) C(i) N(i+1)`, `omega(i) = CA(i-1) C(i-1) N(i) CA(i)`; NaN across a chain end, a break or a missing atom |
| `dssp_ss8` | DSSP state of every residue: H, G, I, E, B, T, S or `-` (a string; null on a DSSP failure) |

## PAE table

`pae.parquet` of `afdb pae`, one row per model of the dataset, in its order. PAE[i][j] is the
expected position error of residue j when the prediction is aligned on residue i (A; integers
in AlphaFold DB, 0 on the diagonal). A metric of an empty set is null (no long range under 25
residues). Ten metrics summarise the matrix; the PAE files themselves stay in `pae/files/`, and
`pae.json` records the run (provenance, counts by status, the sha256 of the table).

| Column | Meaning |
|---|---|
| `model_id` | The model |
| `pae_version` | AlphaFold DB version of the PAE: always that of the coordinates (`coordinates_version`) |
| `pae_status` | `OK`; `NO_PAE_FOR_COORDINATES` (v4 coordinates without an imported v4 PAE file); `NOT_STRICT_MONOMER`; `DOWNLOAD_FAILED` |
| `pae_reason` | Why the download failed: `HTTP_404`, `HTTP_410` or `CONTENT_INVALID:<check>` (a file of another size than the model, or invalid twice) |
| `pae_json_sha256` | SHA-256 of the PAE file as AlphaFold DB serves it |
| `pae_n_res` | Size of the matrix, the model's residues: it is the PAE of these coordinates |
| `pae_offdiag_mean` | Mean over the pairs i != j: the usual one-number summary of how well the model places its residues relative to each other |
| `pae_offdiag_median` | Their median: the same, robust to a few badly placed regions such as disordered tails |
| `pae_offdiag_q90` | Their 90th percentile: the error of the worst-placed tenth of the pairs, which flags flexible tails and linkers that the mean averages away |
| `fraction_offdiag_pae_le_5` | Fraction of the pairs within 5 A: how much of the model is one confidently placed body |
| `fraction_offdiag_pae_le_10` | The same within 10 A, a looser cut that still separates confident parts from unrelated ones |
| `pae_sep_6_11_mean` | Mean over `6 <= s <= 11` (short range): confidence in local structure, secondary elements and their turns |
| `pae_sep_12_23_mean` | Mean over `12 <= s <= 23` (medium range): confidence in the packing of neighbouring elements |
| `pae_long_range_mean` | Mean over `s >= 24`, the long range of the contact columns: confidence in the fold and the arrangement of domains |
| `pae_long_range_fraction_le_5` | Fraction of the long-range pairs within 5 A: a confidently packed tertiary structure |
| `pae_long_range_fraction_le_10` | The same within 10 A: separates compact folds from loosely connected domains |
