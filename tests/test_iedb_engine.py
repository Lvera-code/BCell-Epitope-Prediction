"""Tests of Phase 6c (src/engines/iedb_engine.py): cross-referencing B-cell candidates
against IEDB epitopes with documented protection or neutralization.

As with test_lanl_catnap_engine.py (the twin engine): pure pandas over a local CSV,
tested end to end with a synthetic ``bcell_protective_epitopes.csv`` written in
``tmp_path``, replicating the already filtered format (7 flat columns, not the
two-level header of IEDB's raw bulk export -- that filtering is the SETUP step's
responsibility, not this engine's).
"""

import pandas as pd
import pytest

from src.engines.iedb_engine import query_iedb_crossref

_IEDB_COLUMNS = [
    "epitope_sequence", "source_organism", "response_measured",
    "qualitative_measure", "method", "host", "pmid",
]


def _write_iedb_csv(path, rows):
    """Write a synthetic ``bcell_protective_epitopes.csv``. ``rows`` is a list of
    dicts with the columns the engine uses; the rest of ``_IEDB_COLUMNS`` is left empty."""
    df = pd.DataFrame([{col: row.get(col, "") for col in _IEDB_COLUMNS} for row in rows])
    df.to_csv(path, index=False)


# --- query_iedb_crossref: end-to-end integration ---------------------------------------


def test_an_empty_query_loads_nothing(tmp_path):
    result = query_iedb_crossref([], tmp_path / "no_existe.csv")
    assert result.empty


def test_an_exact_match_reports_the_full_length(tmp_path):
    csv_path = tmp_path / "bcell_protective_epitopes.csv"
    _write_iedb_csv(csv_path, [{
        "epitope_sequence": "NWFDISNWLWYIK", "source_organism": "Human immunodeficiency virus 1",
        "response_measured": "neutralization", "qualitative_measure": "Positive",
    }])

    result = query_iedb_crossref(["NWFDISNWLWYIK"], csv_path, min_overlap=6)

    assert len(result) == 1
    assert result.iloc[0]["source_organism"] == "Human immunodeficiency virus 1"
    assert result.iloc[0]["match_length"] == 13


def test_a_partial_overlap_above_the_threshold_matches(tmp_path):
    csv_path = tmp_path / "bcell_protective_epitopes.csv"
    _write_iedb_csv(csv_path, [{"epitope_sequence": "GELDRWEKIRLRPGG"}])

    result = query_iedb_crossref(["XXXWEKIRLRPGGXXX"], csv_path, min_overlap=6)

    assert len(result) == 1
    assert result.iloc[0]["match_length"] == 10


def test_an_overlap_below_the_threshold_does_not_match(tmp_path):
    csv_path = tmp_path / "bcell_protective_epitopes.csv"
    _write_iedb_csv(csv_path, [{"epitope_sequence": "GELDRWEKIRLRPGG"}])

    # It shares 'RWE' (3 residues) with the epitope, far below min_overlap=6.
    result = query_iedb_crossref(["ZZZRWEZZZ"], csv_path, min_overlap=6)

    assert result.empty


def test_reference_epitope_shorter_than_the_threshold_demands_a_full_match(tmp_path):
    csv_path = tmp_path / "bcell_protective_epitopes.csv"
    _write_iedb_csv(csv_path, [{"epitope_sequence": "EKIRLR"}])  # 6 aa

    # It holds the complete 6 aa epitope -> it matches even with min_overlap=10 (laxer than the epitope itself).
    result = query_iedb_crossref(["XXXEKIRLRXXX"], csv_path, min_overlap=10)

    assert len(result) == 1
    assert result.iloc[0]["match_length"] == 6


def test_unrelated_noise_does_not_match(tmp_path):
    csv_path = tmp_path / "bcell_protective_epitopes.csv"
    _write_iedb_csv(csv_path, [{"epitope_sequence": "GELDRWEKIRLRPGG"}])

    result = query_iedb_crossref(["AAAAAAAAAAAAAAAA"], csv_path, min_overlap=6)

    assert result.empty


def test_several_candidates_references_and_organisms(tmp_path):
    # Unlike LANL/CATNAP (HIV-specific), this engine does not filter by organism:
    # candidates from different pathogens match their own references in the same
    # CSV without cross-interference.
    csv_path = tmp_path / "bcell_protective_epitopes.csv"
    _write_iedb_csv(csv_path, [
        {"epitope_sequence": "GELDRWEKIRLRPGG", "source_organism": "Influenza A virus"},
        {"epitope_sequence": "NWFDISNWLWYIK", "source_organism": "Plasmodium falciparum"},
    ])

    result = query_iedb_crossref(
        ["GELDRWEKIRLRPGG", "AAAAAAAAAAAAAAAA", "NWFDISNWLWYIK"], csv_path, min_overlap=6
    )

    assert set(result["sequence"]) == {"GELDRWEKIRLRPGG", "NWFDISNWLWYIK"}
    assert set(result["source_organism"]) == {"Influenza A virus", "Plasmodium falciparum"}
    assert len(result) == 2


def test_missing_columns_raise_value_error(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("col1,col2\nval1,val2\n")

    with pytest.raises(ValueError, match="missing"):
        query_iedb_crossref(["AAAAAAAAA"], csv_path)


def test_reference_epitope_is_normalized_to_upper_case(tmp_path):
    csv_path = tmp_path / "bcell_protective_epitopes.csv"
    _write_iedb_csv(csv_path, [{"epitope_sequence": "geldrwekirlrpgg"}])  # minusculas en el CSV

    result = query_iedb_crossref(["GELDRWEKIRLRPGG"], csv_path, min_overlap=6)

    assert len(result) == 1
    assert result.iloc[0]["epitope_sequence"] == "GELDRWEKIRLRPGG"


def test_the_real_reference_db_loads_without_error():
    # An integration guardrail: the real CSV distributed with the repo (not a
    # synthetic fixture) must go on holding the schema this engine expects.
    from pathlib import Path
    real_path = Path(__file__).resolve().parent.parent / "reference_db" / "iedb" / "bcell_protective_epitopes.csv"

    result = query_iedb_crossref(["NANPNANPNANP"], real_path, min_overlap=6)  # a real repetitive motif of P. falciparum

    assert not result.empty
    assert "Plasmodium falciparum" in set(result["source_organism"].dropna())
