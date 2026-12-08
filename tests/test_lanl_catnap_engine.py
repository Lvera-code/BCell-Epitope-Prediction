"""Tests of Phase 6 (src/engines/lanl_catnap_engine.py): cross-referencing candidates
against known bnAb linear epitopes (LANL Immunology DB) and neutralization potency
(CATNAP).

Unlike the other new engines, this one invokes NO subprocess (pure pandas over local
CSVs, see the module docstring): it is tested end to end with synthetic
``ab_all.csv``/``abs_*.txt`` files written in ``tmp_path``, replicating the real format
(LANL's header with 613 'Note N' columns, CATNAP's tab-separated format).
"""

import csv

import pandas as pd
import pytest

from src.engines.lanl_catnap_engine import (
    _load_bnab_epitopes,
    _load_catnap_potency,
    _longest_common_substring_len,
    query_bnab_crossref,
)

_LANL_HEADER = [
    "Antibody record #", "Table", "Antibody name (alias)", "Epitope", "Epitope name",
    "HXB2 protein location", "Author location (strain)", "HXB2 DNA location", "Subtype",
    "Research contact", "Binding region", "Modified from", "Neutralizing",
    "ADCC effector function", "Antibody type", "Species", "Isotype",
]


def _write_lanl_csv(path, rows):
    """Write a synthetic ``ab_all.csv``. ``rows`` is a list of dicts with the
    columns the engine uses; the rest of ``_LANL_HEADER`` is left empty."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(_LANL_HEADER)
        for row in rows:
            writer.writerow([row.get(col, "") for col in _LANL_HEADER])


def _write_catnap_abs(path, rows):
    """Write a synthetic ``abs_*.txt`` (tab separated, a subset of the real columns)."""
    df = pd.DataFrame(rows, columns=["Name", "Mean panel IC50", "# of viruses tested"])
    df.to_csv(path, sep="\t", index=False)


# --- _longest_common_substring_len -------------------------------------------------------


def test_lcs_full_substring():
    assert _longest_common_substring_len("ABCDEF", "ABCDEF") == 6


def test_lcs_without_overlap():
    assert _longest_common_substring_len("AAAA", "BBBB") == 0


def test_lcs_partial_substring():
    assert _longest_common_substring_len("XXXWEKIRLRPGGXXX", "GELDRWEKIRLRPGG") == 10  # 'WEKIRLRPGG'


def test_lcs_empty_string():
    assert _longest_common_substring_len("", "ABC") == 0
    assert _longest_common_substring_len("ABC", "") == 0


# --- _load_bnab_epitopes: filtering usable linear epitopes -----------------------------


def test_load_bnab_epitopes_skips_conformational_and_composite_entries(tmp_path):
    csv_path = tmp_path / "ab_all.csv"
    _write_lanl_csv(
        csv_path,
        [
            {"Antibody name (alias)": "Ab1", "Epitope": "GELDRWEKIRLRPGG"},  # linear, valid
            {"Antibody name (alias)": "Ab2", "Epitope": ""},  # empty, so it is skipped
            {"Antibody name (alias)": "Ab3", "Epitope": "ELDRWEKI + ALDKIE"},  # composite, skipped
            {"Antibody name (alias)": "Ab4", "Epitope": "conformational epitope, discontinuous"},  # it holds spaces/a comma
        ],
    )

    result = _load_bnab_epitopes(csv_path)

    assert list(result["antibody_name"]) == ["Ab1"]
    assert result.iloc[0]["epitope_sequence"] == "GELDRWEKIRLRPGG"


def test_load_bnab_epitopes_demands_an_all_upper_case_epitope():
    # The validation regex (_AA_ONLY) is case-sensitive by design: ab_all.csv's real
    # data always arrives uppercase, so a lowercase entry (an unexpected format) is
    # discarded like any other epitope that does not match the 'AA residues only'
    # pattern, rather than being normalized by force.
    from src.engines.lanl_catnap_engine import _AA_ONLY

    assert _AA_ONLY.fullmatch("GELDRWEKIRLRPGG")
    assert not _AA_ONLY.fullmatch("geldrwekirlrpgg")


def test_load_bnab_epitopes_missing_columns_raise_value_error(tmp_path):
    csv_path = tmp_path / "bad.csv"
    with csv_path.open("w") as fh:
        fh.write("col1,col2\nval1,val2\n")

    with pytest.raises(ValueError, match="missing"):
        _load_bnab_epitopes(csv_path)


# --- _load_catnap_potency ------------------------------------------------------------------


def test_load_catnap_potency_normalizes_the_name_and_parses_the_numbers(tmp_path):
    abs_path = tmp_path / "abs.txt"
    _write_catnap_abs(abs_path, [{"Name": "10E8", "Mean panel IC50": "0.506", "# of viruses tested": "1321"}])

    result = _load_catnap_potency(abs_path)

    row = result[result["antibody_name_norm"] == "10E8"].iloc[0]
    assert row["catnap_mean_ic50"] == pytest.approx(0.506)
    assert row["catnap_n_viruses"] == 1321


def test_load_catnap_potency_valores_no_numericos_quedan_nan(tmp_path):
    abs_path = tmp_path / "abs.txt"
    _write_catnap_abs(abs_path, [{"Name": "AbX", "Mean panel IC50": ">150", "# of viruses tested": "5"}])

    result = _load_catnap_potency(abs_path)

    assert pd.isna(result.iloc[0]["catnap_mean_ic50"])


# --- query_bnab_crossref: end-to-end integration ---------------------------------------


def test_an_empty_query_loads_nothing(tmp_path):
    result = query_bnab_crossref([], tmp_path / "no_existe.csv")
    assert result.empty


def test_an_exact_match_reports_the_full_length(tmp_path):
    csv_path = tmp_path / "ab_all.csv"
    _write_lanl_csv(csv_path, [{"Antibody name (alias)": "10E8", "Epitope": "NWFDISNWLWYIK", "Neutralizing": "yes"}])

    result = query_bnab_crossref(["NWFDISNWLWYIK"], csv_path, min_overlap=6)

    assert len(result) == 1
    assert result.iloc[0]["antibody_name"] == "10E8"
    assert result.iloc[0]["match_length"] == 13


def test_a_partial_overlap_above_the_threshold_matches(tmp_path):
    csv_path = tmp_path / "ab_all.csv"
    _write_lanl_csv(csv_path, [{"Antibody name (alias)": "Ab1", "Epitope": "GELDRWEKIRLRPGG"}])

    result = query_bnab_crossref(["XXXWEKIRLRPGGXXX"], csv_path, min_overlap=6)

    assert len(result) == 1
    assert result.iloc[0]["match_length"] == 10


def test_an_overlap_below_the_threshold_does_not_match(tmp_path):
    csv_path = tmp_path / "ab_all.csv"
    _write_lanl_csv(csv_path, [{"Antibody name (alias)": "Ab1", "Epitope": "GELDRWEKIRLRPGG"}])

    # It shares 'RWE' (3 residues) with the epitope, far below min_overlap=6.
    result = query_bnab_crossref(["ZZZRWEZZZ"], csv_path, min_overlap=6)

    assert result.empty


def test_reference_epitope_shorter_than_the_threshold_demands_a_full_match(tmp_path):
    csv_path = tmp_path / "ab_all.csv"
    _write_lanl_csv(csv_path, [{"Antibody name (alias)": "Ab1", "Epitope": "EKIRLR"}])  # 6 aa, == min_overlap

    # It holds the complete 6 aa epitope -> it matches even with min_overlap=10 (laxer than the epitope itself).
    result = query_bnab_crossref(["XXXEKIRLRXXX"], csv_path, min_overlap=10)

    assert len(result) == 1
    assert result.iloc[0]["match_length"] == 6


def test_unrelated_noise_does_not_match(tmp_path):
    csv_path = tmp_path / "ab_all.csv"
    _write_lanl_csv(csv_path, [{"Antibody name (alias)": "Ab1", "Epitope": "GELDRWEKIRLRPGG"}])

    result = query_bnab_crossref(["AAAAAAAAAAAAAAAA"], csv_path, min_overlap=6)

    assert result.empty


def test_catnap_potency_is_appended_when_the_name_matches(tmp_path):
    ab_all_path = tmp_path / "ab_all.csv"
    abs_path = tmp_path / "abs.txt"
    _write_lanl_csv(ab_all_path, [{"Antibody name (alias)": "10E8", "Epitope": "NWFDISNWLWYIK", "Neutralizing": "yes"}])
    _write_catnap_abs(abs_path, [{"Name": "10E8", "Mean panel IC50": "0.506", "# of viruses tested": "1321"}])

    result = query_bnab_crossref(["NWFDISNWLWYIK"], ab_all_path, catnap_abs_path=abs_path, min_overlap=6)

    assert result.iloc[0]["catnap_mean_ic50"] == pytest.approx(0.506)
    assert result.iloc[0]["catnap_n_viruses"] == 1321


def test_without_catnap_abs_path_the_columns_stay_na(tmp_path):
    ab_all_path = tmp_path / "ab_all.csv"
    _write_lanl_csv(ab_all_path, [{"Antibody name (alias)": "10E8", "Epitope": "NWFDISNWLWYIK"}])

    result = query_bnab_crossref(["NWFDISNWLWYIK"], ab_all_path, catnap_abs_path=None, min_overlap=6)

    assert pd.isna(result.iloc[0]["catnap_mean_ic50"])


def test_several_candidates_several_references(tmp_path):
    csv_path = tmp_path / "ab_all.csv"
    _write_lanl_csv(
        csv_path,
        [
            {"Antibody name (alias)": "Ab1", "Epitope": "GELDRWEKIRLRPGG"},
            {"Antibody name (alias)": "Ab2", "Epitope": "NWFDISNWLWYIK"},
        ],
    )

    result = query_bnab_crossref(["GELDRWEKIRLRPGG", "AAAAAAAAAAAAAAAA", "NWFDISNWLWYIK"], csv_path, min_overlap=6)

    assert set(result["sequence"]) == {"GELDRWEKIRLRPGG", "NWFDISNWLWYIK"}
    assert len(result) == 2
