#!/usr/bin/env bash
# A start-up wrapper for pipeline.py: for each engine with a dedicated local
# installation (BepiPred-3.0, ScanNet), if that installation exists at its
# expected location AND whoever invokes this script has not already set the
# corresponding variable themselves, it is set automatically. DiscoTope-3.0
# needs nothing here: its defaults in Settings are already paths relative to the
# project's root (.venv-discotope/, DiscoTope-3.0/), which 'cd "$SCRIPT_DIR"'
# below leaves resolved without overrides. Every argument received is forwarded
# to pipeline.py verbatim.
#
# The usage is identical to pipeline.py's, for example:
#   ./run.sh --input inputs/sequence.fasta
#   ./run.sh --input inputs/structure.pdb --pdb-mode structure_only
#   ./run.sh --input inputs/sequence.fasta --extra-allele "DRB1_1602"
#
# It does not modify PATH: blastp, tcsh and this project's Python interpreter
# must be available in the environment this script is invoked from (see
# README.md, the Installation section). If an installation is missing,
# pipeline.py stops with a clear message naming exactly what is missing and how
# to resolve it, rather than failing with an opaque traceback.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

BEPIPRED_VENV_PYTHON="$SCRIPT_DIR/.venv-bepipred/bin/python"
if [[ -z "${BEPIPRED_PYTHON_BIN:-}" && -x "$BEPIPRED_VENV_PYTHON" ]]; then
    export BEPIPRED_PYTHON_BIN="$BEPIPRED_VENV_PYTHON"
fi

# ScanNet requires Python 3.6.12 exactly: in practice that is only obtainable
# through conda (see README.md, section 7), never a plain venv. If the conda
# environment 'scannet_env' exists at SCANNET_PYTHON_BIN's default location, the
# 'venv' runtime is assumed ready for use and preferred over
# Settings.SCANNET_RUNTIME's default of 'docker' (more convenient when the
# Docker image's layout has not been validated on this machine, see README.md).
SCANNET_VENV_PYTHON="$HOME/miniconda3/envs/scannet_env/bin/python"
if [[ -z "${SCANNET_RUNTIME:-}" && -x "$SCANNET_VENV_PYTHON" ]]; then
    export SCANNET_RUNTIME="venv"
fi

exec python3 pipeline.py "$@"
