#!/usr/bin/env bash
# Run the complete pipeline (the four Phase 2 engines plus the remaining phases)
# for each of the 17 antigen-Fab complexes of the publication validation panel
# (see inputs/*.pdb), forcing PDB_CHAIN_SELECTION_STRATEGY=explicit with the
# correct antigen chain per structure.
#
# Why 'explicit' and not the default 'longest' (Settings.PDB_CHAIN_SELECTION_STRATEGY):
# in an antigen-Fab complex, 'longest' assumes the longest chain is the antigen,
# but that is false whenever the antigen is a fragment or peptide shorter than
# the Fab's heavy and light chains (about 210-230 aa each). In this panel that
# happens in at least 7 of the 17 structures -- 4XAW, 8FDD, 7RXP, 6B5M, 7STR,
# 7BEP, 5O1R -- where 'longest' would silently pick an antibody chain as though
# it were the antigen. Each row's chain was verified by residue count plus
# COMPND against the panel's already settled epitope mapping.
#
# 7RQQ (a 6 aa CSP NPNV peptide, Fab F10/L9) was replaced by 8FDD (a CSP NPNV
# peptide with 13 aa resolved, Fab Ky15.3, Thai et al. 2023 Cell Reports, PMID
# 38007690) -- 7RQQ fell below the real minimum of 9 aa the four Phase 3 engines
# require (Settings.*_WINDOW_SIZE), so it never generated any candidate region
# (0/0), a structural floor no other candidate of the L9/F10 lineage clears.
# 8FDD clears it with room to spare and keeps the same NPNV motif.
#
# Usage: ./run_validation_panel.sh [output_root]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

OUTPUT_ROOT="${1:-outputs/validation_panel}"
mkdir -p "$OUTPUT_ROOT"

declare -A ANTIGEN_CHAIN=(
    [Ctetani_ToxinFragC_7CE2.pdb]=A
    [Ctetani_ToxinLCHN_7OH1.pdb]=A
    [HIV1_gp120CD4bs_3NGB.pdb]=A
    [HIV1_gp41MPER_4XAW.pdb]=P
    [Nmeningitidis_NHBA_5O1R.pdb]=A
    [Nmeningitidis_fHbp_site1_5O14.pdb]=A
    [Nmeningitidis_fHbp_site2_8UP2.pdb]=C
    [Pfalciparum_AMA1_1F9_formA_2Q8A.pdb]=A
    [Pfalciparum_AMA1_1F9_formB_2Q8B.pdb]=A
    [Pfalciparum_AMA1_75B10_9BJG.pdb]=A
    [Pfalciparum_AMA1_75C8_9BJH.pdb]=A
    [Pfalciparum_CSP_NPNVrepeat_8FDD.pdb]=P
    [Pfalciparum_CSP_betaCT_7RXP.pdb]=A
    [Pfalciparum_CSP_junctional_6B5M.pdb]=A
    [SARSCoV2_N_site1_7STR.pdb]=C
    [SARSCoV2_N_site2_7STS.pdb]=C
    [SARSCoV2_RBD_7BEP.pdb]=E
)

for fname in "${!ANTIGEN_CHAIN[@]}"; do
    chain_id="${ANTIGEN_CHAIN[$fname]}"
    stem="${fname%.pdb}"
    out_dir="$OUTPUT_ROOT/$stem"
    echo "=== $fname (explicit antigen chain: $chain_id) -> $out_dir ==="
    PDB_CHAIN_SELECTION_STRATEGY=explicit \
    PDB_EXPLICIT_CHAIN_ID="$chain_id" \
    ./run.sh --input "inputs/$fname" --pdb-mode structure_and_sequence --output-dir "$out_dir" \
        > "$out_dir.log" 2>&1 || echo "!!! FAILED: $fname (see $out_dir.log)"
done

echo "Panel complete. Individual logs in $OUTPUT_ROOT/*.log"
