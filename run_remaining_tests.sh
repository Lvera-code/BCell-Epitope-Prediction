#!/bin/bash
# Commands for running the pending validation cases.
# Run from the root of B-Cell-Epitope-Prediction/, with the pipeline's venv active.
set -euo pipefail
cd "$(dirname "$0")"

# --- Negative controls (human proteins -- they must be rejected for autoimmunity) ---
python3 pipeline.py --input inputs/negative_controls.fasta   # GAPDH+PSMD7+PODXL+THBS2+SLC8A1, the FASTA route (fast)
python3 pipeline.py --input inputs/PSMD7_P51665_AF.pdb        # the same PSMD7, the structure route (DiscoTope+ScanNet)
python3 pipeline.py --input inputs/PODXL_O00592_AF.pdb        # likewise PODXL
python3 pipeline.py --input inputs/THBS2_P35442_AF.pdb        # likewise THBS2
python3 pipeline.py --input inputs/SLC8A1_P32418_AF.pdb       # likewise SLC8A1 (a case already confirmed where Phase 3b DOES flag candidates)

# --- Edge cases ---
python3 pipeline.py --input inputs/multi_distinct_test.fasta  # two unrelated proteins in one FASTA
python3 pipeline.py --input inputs/MonkeyPoxSequences.fasta   # six real accessions (MPXV) in one FASTA

# --- Exercising every phase ---
python3 pipeline.py --input inputs/GP120.fasta                # the full FASTA route (BepiPred+EpiDope, already validated with real bnAb hits)
python3 pipeline.py --input inputs/7c4s.pdb                   # the full structure route (BepiPred+EpiDope+DiscoTope+ScanNet at once)

# --- HIV clades ---
python3 pipeline.py --input inputs/HIV_clade_B_reference.fasta  # JR-FL, YU2, BaL, SF162 (GP120.fasta already covers HXB2/clade B)
python3 pipeline.py --input inputs/HIV_clade_C_reference.fasta  # 93IN905, DU422, CAP210, 97ZA009, CAP206
