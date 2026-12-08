"""Tests of the real population coverage computation (src/engines/population_coverage.py).

Entirely pure logic (pandas, no subprocess), the formula of Bui et al. 2006 (the same
basis as IEDB's Population Coverage tool). The tests use SYNTHETIC frequency tables
(not AFND's real CSV) in order to verify the formula itself rather than the concrete
biological numbers.
"""

import math

import pandas as pd
import pytest

from src.engines.population_coverage import (
    annotate_population_coverage,
    combined_population_coverage,
    load_allele_frequencies,
    phenotypic_frequency,
    population_coverage_for_alleles,
)


# --- phenotypic_frequency: the Hardy-Weinberg formula ----------------------------------


def test_phenotypic_frequency_of_a_single_allele():
    # P(at least one of two independent alleles falls on an allele of frequency f)
    # = 1 - (1-f)^2.
    assert phenotypic_frequency([0.5]) == pytest.approx(1 - 0.5**2)


def test_phenotypic_frequency_allele_of_frequency_zero():
    assert phenotypic_frequency([0.0]) == pytest.approx(0.0)


def test_phenotypic_frequency_allele_of_frequency_one():
    assert phenotypic_frequency([1.0]) == pytest.approx(1.0)


def test_phenotypic_frequency_several_alleles_add_up():
    # Two alleles of 0.2 each -> a sum of 0.4 -> 1 - 0.6^2 = 0.64.
    assert phenotypic_frequency([0.2, 0.2]) == pytest.approx(1 - 0.6**2)


def test_phenotypic_frequency_caps_a_sum_above_one():
    # A sum above 1 (only possible through noise or rounding in the source data) is
    # clipped to 1.0 before the formula is applied, and never yields a "probability" above 1.
    assert phenotypic_frequency([0.7, 0.7]) == pytest.approx(1 - 0.0**2)


# --- combined_population_coverage: combining across loci (independence) ---------------


def test_combined_coverage_of_a_single_locus():
    assert combined_population_coverage([0.5]) == pytest.approx(0.5)


def test_combined_coverage_varios_loci_independientes():
    # 1 - (1-0.5)*(1-0.5) = 0.75
    assert combined_population_coverage([0.5, 0.5]) == pytest.approx(0.75)


def test_combined_coverage_of_an_empty_list_is_zero():
    assert combined_population_coverage([]) == pytest.approx(0.0)


def test_combined_coverage_full_coverage_at_any_locus_gives_full_coverage():
    assert combined_population_coverage([1.0, 0.1]) == pytest.approx(1.0)


# --- load_allele_frequencies ------------------------------------------------------------


def test_load_allele_frequencies_returns_empty_for_a_nonexistent_file():
    result = load_allele_frequencies("/does/not/exist/at/all.csv")
    assert result.empty


def test_load_allele_frequencies_reads_the_expected_columns(tmp_path):
    csv_path = tmp_path / "freqs.csv"
    csv_path.write_text("panel_allele,locus,frequency,n_total,n_studies,method\nHLA-A01:01,A,0.1,100,5,x\n")

    result = load_allele_frequencies(str(csv_path))

    assert list(result.columns) == ["locus", "frequency"]
    assert result.loc["HLA-A01:01", "frequency"] == pytest.approx(0.1)


# --- population_coverage_for_alleles: per candidate -------------------------------------


def _freq_table(rows):
    """rows: a list of (panel_allele, locus, frequency) tuples."""
    df = pd.DataFrame(rows, columns=["panel_allele", "locus", "frequency"])
    return df.set_index("panel_allele")


def test_population_coverage_one_locus_two_alleles():
    table = _freq_table([("A1", "A", 0.2), ("A2", "A", 0.3)])

    coverage, excluded = population_coverage_for_alleles(["A1", "A2"], table)

    assert coverage == pytest.approx(round(phenotypic_frequency([0.2, 0.3]) * 100, 2))
    assert excluded == []


def test_population_coverage_combina_dos_loci():
    table = _freq_table([("A1", "A", 0.5), ("B1", "B", 0.5)])

    coverage, excluded = population_coverage_for_alleles(["A1", "B1"], table)

    # Each locus separately: phenotypic_frequency([0.5]) = 0.75. Combined:
    # combined_population_coverage([0.75, 0.75]) = 1 - 0.25*0.25 = 0.9375.
    assert coverage == pytest.approx(93.75)
    assert excluded == []


def test_population_coverage_excludes_alleles_with_no_known_frequency():
    table = _freq_table([("A1", "A", 0.5)])

    coverage, excluded = population_coverage_for_alleles(["A1", "UNKNOWN_ALLELE"], table)

    assert coverage == pytest.approx(phenotypic_frequency([0.5]) * 100)
    assert excluded == ["UNKNOWN_ALLELE"]


def test_population_coverage_returns_none_when_no_allele_is_known():
    table = _freq_table([("A1", "A", 0.5)])

    coverage, excluded = population_coverage_for_alleles(["UNKNOWN_ALLELE"], table)

    assert coverage is None
    assert excluded == ["UNKNOWN_ALLELE"]


def test_population_coverage_of_an_empty_list_returns_none():
    table = _freq_table([("A1", "A", 0.5)])

    coverage, excluded = population_coverage_for_alleles([], table)

    assert coverage is None
    assert excluded == []


def test_population_coverage_of_an_empty_table_returns_none():
    coverage, excluded = population_coverage_for_alleles(["A1"], pd.DataFrame(columns=["locus", "frequency"]))

    assert coverage is None
    assert excluded == ["A1"]


# --- annotate_population_coverage: integration over a DataFrame of candidates ---------


def test_annotate_population_coverage_annotates_row_by_row():
    table = _freq_table([("A1", "A", 0.5), ("B1", "B", 0.5), ("A2", "A", 0.1)])
    df = pd.DataFrame({
        "sequence_f5": ["PEP1", "PEP2"],
        "promiscuous_alleles": ["A1,B1", "A2"],
    })

    result = annotate_population_coverage(df, freq_table=table)

    assert result.loc[0, "population_coverage_pct"] == pytest.approx(93.75)
    assert result.loc[1, "population_coverage_pct"] == pytest.approx(round(phenotypic_frequency([0.1]) * 100, 2))


def test_annotate_population_coverage_without_table_leaves_nan_without_breaking():
    df = pd.DataFrame({"sequence_f5": ["PEP1"], "promiscuous_alleles": ["A1,A2"]})

    result = annotate_population_coverage(df, freq_table=pd.DataFrame(columns=["locus", "frequency"]))

    assert pd.isna(result.loc[0, "population_coverage_pct"])


def test_annotate_population_coverage_df_vacio():
    result = annotate_population_coverage(pd.DataFrame(columns=["sequence_f5", "promiscuous_alleles"]))
    assert result.empty
    assert "population_coverage_pct" in result.columns


def test_annotate_population_coverage_alelos_vacios_no_rompe():
    table = _freq_table([("A1", "A", 0.5)])
    df = pd.DataFrame({"sequence_f5": ["PEP1"], "promiscuous_alleles": [""]})

    result = annotate_population_coverage(df, freq_table=table)

    assert pd.isna(result.loc[0, "population_coverage_pct"])
