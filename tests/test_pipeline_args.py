"""Tests of parse_args (pipeline.py): early validation of --extra-allele and --pdb-mode.

It runs no phase of the pipeline, only the parsing of arguments through argparse.
"""

import pytest

from pipeline import parse_args
from src.config.settings import Settings


def test_an_absent_extra_allele_does_not_fail():
    args = parse_args(["--input", "x.fasta"])
    assert args.extra_allele is None


def test_a_valid_extra_allele_is_kept_as_is():
    args = parse_args(["--input", "x.fasta", "--extra-allele", "DRB1_1602"])
    assert args.extra_allele == "DRB1_1602"


def test_extra_allele_with_a_space_fails_at_parse_time(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--input", "x.fasta", "--extra-allele", "DRB1_1602, DRB1_1301"])
    err = capsys.readouterr().err
    assert "--extra-allele" in err
    assert "spaces" in err.lower()


def test_extra_allele_with_an_invalid_format_fails_at_parse_time(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--input", "x.fasta", "--extra-allele", "DRB1_16O2"])
    err = capsys.readouterr().err
    assert "--extra-allele" in err
    assert "invalid format" in err.lower()


def test_pdb_mode_absent_defaults_to_none():
    # None -> _resolve_active_engines_and_inputs cae a Settings.PDB_PROCESSING_MODE.
    args = parse_args(["--input", "x.pdb"])
    assert args.pdb_mode is None


def test_pdb_mode_accepts_structure_only():
    args = parse_args(["--input", "x.pdb", "--pdb-mode", "structure_only"])
    assert args.pdb_mode == "structure_only"


def test_pdb_mode_accepts_structure_and_sequence():
    args = parse_args(["--input", "x.pdb", "--pdb-mode", "structure_and_sequence"])
    assert args.pdb_mode == "structure_and_sequence"


def test_pdb_mode_with_an_invalid_value_fails_at_parse_time(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--input", "x.pdb", "--pdb-mode", "made_up_mode"])
    err = capsys.readouterr().err
    assert "--pdb-mode" in err


def test_discotope_threshold_default_is_the_official_value():
    args = parse_args(["--input", "x.pdb"])
    assert args.discotope_threshold == Settings.DISCOTOPE_THRESHOLD == 0.90


def test_discotope_threshold_y_min_length_configurables():
    args = parse_args(["--input", "x.pdb", "--discotope-threshold", "0.40", "--discotope-min-length", "12"])
    assert args.discotope_threshold == 0.40
    assert args.discotope_min_length == 12


def test_scannet_threshold_absent_defaults_to_none():
    # None -> extract_epitopes uses the ADAPTIVE percentile threshold, not a
    # fixed number (ScanNet publishes no official absolute threshold).
    args = parse_args(["--input", "x.pdb"])
    assert args.scannet_threshold is None


def test_an_explicit_scannet_threshold_turns_off_adaptive_mode():
    args = parse_args(["--input", "x.pdb", "--scannet-threshold", "0.15"])
    assert args.scannet_threshold == 0.15


def test_scannet_min_length_configurable():
    args = parse_args(["--input", "x.pdb", "--scannet-min-length", "10"])
    assert args.scannet_min_length == 10
