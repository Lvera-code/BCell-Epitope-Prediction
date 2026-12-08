"""Tests of ``_load_raw_scores`` (src/engines/discotope_engine.py).

Minimal synthetic CSVs built here (``_load_raw_scores`` only reads a CSV from disk,
without subprocess or network) -- the same criterion as ``test_structure_parser.py``.
"""

import pandas as pd

from src.engines.discotope_engine import (
    ACCESSION_COLUMN,
    ALPHAFOLD_STRUC_FLAG_COLUMN,
    DiscoTopeEngine,
    PLDDT_COLUMN,
    RESIDUE_COLUMN,
    RSA_COLUMN,
    SCORE_COLUMN,
)


def _write_csv(tmp_path, name, content):
    p = tmp_path / name
    p.write_text(content)
    return p


def test_it_keeps_rsa_plddt_and_the_alphafold_flag_from_the_real_csv(tmp_path):
    """Reproduce the real schema confirmed empirically (see the module's ADR):
    'pdb,chain,res_id,residue,DiscoTope-3.0_score,calibrated_score,epitope,
    rsa,pLDDTs,length,alphafold_struc_flag'."""
    _write_csv(
        tmp_path, "demo_A_discotope3.csv",
        "pdb,chain,res_id,residue,DiscoTope-3.0_score,calibrated_score,epitope,"
        "rsa,pLDDTs,length,alphafold_struc_flag\n"
        "demo_A,A,1,M,0.10,0.42,False,0.64,100,845,0\n"
        "demo_A,A,2,P,0.20,1.55,True,0.05,100,845,0\n",
    )

    df = DiscoTopeEngine._load_raw_scores(tmp_path, accession="demo")

    assert list(df.columns) == [
        ACCESSION_COLUMN, RESIDUE_COLUMN, SCORE_COLUMN,
        RSA_COLUMN, PLDDT_COLUMN, ALPHAFOLD_STRUC_FLAG_COLUMN,
    ]
    assert df[SCORE_COLUMN].tolist() == [0.42, 1.55]  # calibrated_score, NOT the raw one
    assert df[RSA_COLUMN].tolist() == [0.64, 0.05]
    assert df[PLDDT_COLUMN].tolist() == [100, 100]
    assert df[ALPHAFOLD_STRUC_FLAG_COLUMN].tolist() == [0, 0]
    assert (df[ACCESSION_COLUMN] == "demo").all()


def test_degrades_to_na_without_breaking_if_the_csv_lacks_the_new_columns(tmp_path):
    """Real robustness: if a future version (or another installation) of
    DiscoTope-3.0 does not emit rsa/pLDDTs/alphafold_struc_flag, it must not fail --
    no Project 1 consumer required them before they existed, and they must not become
    a new point of failure."""
    _write_csv(
        tmp_path, "demo_A_discotope3.csv",
        "residue,calibrated_score\nM,0.42\nP,1.55\n",
    )

    df = DiscoTopeEngine._load_raw_scores(tmp_path, accession="demo")

    assert df[SCORE_COLUMN].tolist() == [0.42, 1.55]
    assert df[RSA_COLUMN].isna().all()
    assert df[PLDDT_COLUMN].isna().all()
    assert df[ALPHAFOLD_STRUC_FLAG_COLUMN].isna().all()
