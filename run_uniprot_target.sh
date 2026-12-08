#!/usr/bin/env bash
# Download the AlphaFold DB model (the latest version) plus the canonical FASTA
# for a UniProt accession, check that the model's coverage is complete (without
# gaps with respect to the canonical FASTA) and run the pipeline in
# structure_and_sequence mode (all four antigenicity engines: BepiPred + EpiDope
# + DiscoTope + ScanNet).
#
# Usage:
#   ./run_uniprot_target.sh P51665
#   ./run_uniprot_target.sh P51665 PSMD7
#
# The second argument (a short name, optional) is used only to name the output
# files; when omitted, the accession alone is used.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <UNIPROT_ACCESSION> [short_name]" >&2
    exit 1
fi

ACC="$1"
LABEL="${2:-$ACC}_${ACC}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PDB_FILE="inputs/${LABEL}_AF.pdb"
FASTA_FILE="inputs/${LABEL}.fasta"

echo "== Downloading the canonical UniProt FASTA (${ACC}) =="
curl -s --max-time 15 "https://rest.uniprot.org/uniprotkb/${ACC}.fasta" -o "$FASTA_FILE"
cat "$FASTA_FILE"

echo ""
echo "== Querying the latest AlphaFold DB model version for ${ACC} =="
PDB_URL=$(curl -s --max-time 15 "https://alphafold.ebi.ac.uk/api/prediction/${ACC}" \
    | python3 -c "import json,sys; print(json.load(sys.stdin)[0]['pdbUrl'])")
echo "URL: $PDB_URL"

echo ""
echo "== Downloading the AlphaFold model =="
curl -s --max-time 30 "$PDB_URL" -o "$PDB_FILE"
ls -la "$PDB_FILE"

echo ""
echo "== Checking complete coverage (residues with coordinates versus the canonical length) =="
python3 -c "
import sys

fasta_len = 0
with open('$FASTA_FILE') as f:
    for line in f:
        if not line.startswith('>'):
            fasta_len += len(line.strip())

resnums = set()
with open('$PDB_FILE') as f:
    for line in f:
        if line.startswith('ATOM'):
            resnums.add(int(line[22:26]))

print(f'Canonical FASTA length: {fasta_len} aa')
print(f'Residues with coordinates in the model: {len(resnums)} aa (min={min(resnums)}, max={max(resnums)})')
if len(resnums) != fasta_len:
    print('WARNING: the model does NOT cover the full length -- consider also running')
    print('         route 1 (FASTA) separately so the unresolved regions are not lost.')
else:
    print('Complete coverage: route 3 (structure_and_sequence) is sufficient on its own.')
"

echo ""
echo "== Running the pipeline (route 3: structure_and_sequence, all four engines) =="
./run.sh --input "$PDB_FILE" --pdb-mode structure_and_sequence
