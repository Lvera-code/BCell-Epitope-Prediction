"""Tests of the BepiPred/EpiDope compatibility alphabet (src/utils/fasta_parser.py).

It covers `is_bepipred_compatible` (Route 3: the non-fatal gate for the FASTA derived
from a structure) and confirms that `load_and_sanitize` (Route 1: a FASTA uploaded by
the user) still rejects non-canonical residues fatally, without any change of
behaviour -- the alternative of relaxing CANONICAL_AMINOACIDS was dropped after
confirming empirically that BepiPred-3.0 still rejects 'X' (exit code 1) in its real
local installation.
"""

import pytest

from src.utils.exceptions import FastaFormatError
from src.utils.fasta_parser import CANONICAL_AMINOACIDS, is_bepipred_compatible, load_and_sanitize


@pytest.mark.parametrize("residue", ["X", "B", "Z", "U", "O", "J", "-", "*"])
def test_non_canonical_residues_mark_it_incompatible_with_bepipred(residue):
    compatible, invalid = is_bepipred_compatible(f"MKT{residue}AYIAKQ")
    assert compatible is False
    assert invalid == [residue]


def test_a_100pct_canonical_sequence_is_compatible():
    compatible, invalid = is_bepipred_compatible("MKTAYIAKQRQISFVKSHFSRQ")
    assert compatible is True
    assert invalid == []


def test_it_reports_every_non_canonical_residue_unique_and_sorted():
    compatible, invalid = is_bepipred_compatible("MXKTBXAYU")
    assert compatible is False
    assert invalid == sorted({"X", "B", "U"})


def test_canonical_amino_acids_were_not_relaxed():
    # CANONICAL_AMINOACIDS must go on being exactly the 20 standard ones: the
    # alternative of widening it to extended IUPAC (X/B/Z/U/O) was dropped because
    # BepiPred-3.0 rejects them all the same (see the module docstring).
    assert CANONICAL_AMINOACIDS == set("ACDEFGHIKLMNPQRSTVWY")


def test_load_and_sanitize_is_still_fatal_on_non_canonical_residues(tmp_path):
    # Route 1 (a FASTA uploaded by the user) does not change behaviour.
    fasta_path = tmp_path / "bad.fasta"
    fasta_path.write_text(">ACC1\nMKTXAYIAKQ\n")

    with pytest.raises(FastaFormatError):
        load_and_sanitize(fasta_path)
