"""Tests of Phase 4: dynamic task/E-value selection and BLASTp's coverage filter
(src/engines/blast_engine.py).

It covers the pure functions: routing by length (``_select_task``,
``_select_evalue``) and the computation of maximum identity with the coverage filter
(``_max_identity_by_query``). ``run_blastp_filter`` itself depends on the real
'blastp' binary and an indexed database, outside the scope of a unit test (see
README.md, the tests section, for the justification). ``filter_self_tolerant`` IS
tested (its column remapping and ordering logic is pure), mocking
``run_blastp_filter`` through monkeypatch so as not to depend on real BLASTp.
"""

import pandas as pd

import src.engines.blast_engine as blast_engine_module
from src.config.settings import Settings
from src.engines.blast_engine import _max_identity_by_query, _select_evalue, _select_task, filter_self_tolerant


def test_select_task_short_peptide_uses_blastp_short():
    assert _select_task(9) == "blastp-short"
    assert _select_task(Settings.BLAST_SHORT_PEPTIDE_MAX_LEN) == "blastp-short"  # limite inclusive


def test_select_task_long_peptide_uses_blastp():
    assert _select_task(Settings.BLAST_SHORT_PEPTIDE_MAX_LEN + 1) == "blastp"
    assert _select_task(200) == "blastp"


def test_select_evalue_short_range():
    assert _select_evalue(9) == Settings.BLAST_EVALUE_SHORT
    assert _select_evalue(Settings.BLAST_SHORT_PEPTIDE_MAX_LEN) == Settings.BLAST_EVALUE_SHORT


def test_select_evalue_middle_range():
    assert _select_evalue(Settings.BLAST_SHORT_PEPTIDE_MAX_LEN + 1) == Settings.BLAST_EVALUE_MEDIUM
    assert _select_evalue(Settings.BLAST_MEDIUM_PEPTIDE_MAX_LEN) == Settings.BLAST_EVALUE_MEDIUM  # limite inclusive


def test_select_evalue_long_range():
    assert _select_evalue(Settings.BLAST_MEDIUM_PEPTIDE_MAX_LEN + 1) == Settings.BLAST_EVALUE_LONG
    assert _select_evalue(500) == Settings.BLAST_EVALUE_LONG


# --- _max_identity_by_query: the query coverage filter ------------------------------

def _hit(qidx, pident, length):
    return {
        "qseqid": f"peptide_{qidx}", "sseqid": "sp|X|FAKE_HUMAN", "pident": pident,
        "length": length, "mismatch": 0, "gapopen": 0, "qstart": 1, "qend": length,
        "sstart": 1, "send": length, "evalue": 1.0, "bitscore": 10.0,
    }


def test_an_empty_hit_returns_an_empty_series():
    result = _max_identity_by_query(pd.DataFrame(), pd.Series(dtype=int), min_query_coverage=0.9)
    assert result.empty


def test_a_tiny_100pct_identical_fragment_does_not_count_without_enough_coverage():
    # A regression: a 5 aa hit at 100% identity inside a 14 aa peptide (coverage
    # about 36%) is statistically expected by chance against a full proteome and
    # is NOT a real homology -- it must not count towards max_pident.
    hits = pd.DataFrame([_hit(0, pident=100.0, length=5)])
    query_lengths = pd.Series({0: 14})

    result = _max_identity_by_query(hits, query_lengths, min_query_coverage=0.9)

    assert result.empty  # the only hit does not reach 90% coverage (5/14 ~ 0.36)


def test_a_full_length_hit_does_count():
    hits = pd.DataFrame([_hit(0, pident=100.0, length=14)])
    query_lengths = pd.Series({0: 14})

    result = _max_identity_by_query(hits, query_lengths, min_query_coverage=0.9)

    assert result["peptide_0"] == 100.0


def test_it_takes_the_maximum_only_among_hits_with_enough_coverage():
    hits = pd.DataFrame([
        _hit(0, pident=100.0, length=5),   # insufficient coverage (5/20), ignored
        _hit(0, pident=60.0, length=19),   # sufficient coverage (19/20 = 0.95), it counts
        _hit(0, pident=40.0, length=20),   # full coverage, it counts, but a lower pident
    ])
    query_lengths = pd.Series({0: 20})

    result = _max_identity_by_query(hits, query_lengths, min_query_coverage=0.9)

    assert result["peptide_0"] == 60.0  # the 100% one is discarded on coverage


def test_the_coverage_threshold_is_configurable():
    hits = pd.DataFrame([_hit(0, pident=100.0, length=5)])
    query_lengths = pd.Series({0: 14})

    # With a laxer threshold, the same short hit does count.
    result = _max_identity_by_query(hits, query_lengths, min_query_coverage=0.3)

    assert result["peptide_0"] == 100.0


def test_multiples_queries_independientes():
    hits = pd.DataFrame([
        _hit(0, pident=95.0, length=10),
        _hit(1, pident=100.0, length=3),  # insufficient coverage for query 1
    ])
    query_lengths = pd.Series({0: 10, 1: 15})

    result = _max_identity_by_query(hits, query_lengths, min_query_coverage=0.9)

    assert result["peptide_0"] == 95.0
    assert "peptide_1" not in result.index


# --- filter_self_tolerant: a recheck over the FINAL sequence at its real length -------


def _fake_run_blastp_filter(status_by_sequence, pident_by_sequence=None):
    """A mock of 'run_blastp_filter': it assigns 'status'/'max_pident' per the dicts given.

    It ALWAYS includes 'blast_task'/'blast_evalue'/'max_pident' (besides
    'status'), as the real function does -- a mock returning 'status' alone
    would not reproduce the real contract and would let the stale 'max_pident'
    bug 'filter_self_tolerant' corrected pass undetected (see the tests of that
    function below).
    """
    pident_by_sequence = pident_by_sequence or {}

    def _fake(epitopes_df, db_path=None, identity_threshold=None):
        result = epitopes_df.copy()
        result["status"] = result["sequence"].map(status_by_sequence)
        result["blast_task"] = "blastp-short"
        result["blast_evalue"] = 50.0
        result["max_pident"] = result["sequence"].map(pident_by_sequence).fillna(0.0)
        return result
    return _fake


def test_filter_self_tolerant_drops_only_the_rows_flagged_autoimmunity(monkeypatch):
    monkeypatch.setattr(
        blast_engine_module, "run_blastp_filter",
        _fake_run_blastp_filter({"AAAKKKAAA": "Safe", "DANGEROUS": "Autoimmunity"}),
    )
    df = pd.DataFrame({
        "accession": ["P1", "P1"],
        "sequence_f5": ["AAAKKKAAA", "DANGEROUS"],
        "n_alleles_promiscuous": [5, 8],
    })

    result = filter_self_tolerant(df, "sequence_f5")

    assert list(result["sequence_f5"]) == ["AAAKKKAAA"]
    assert list(result["n_alleles_promiscuous"]) == [5]  # the remaining columns are preserved


def test_filter_self_tolerant_keeps_every_column_when_nothing_is_dropped(monkeypatch):
    monkeypatch.setattr(
        blast_engine_module, "run_blastp_filter",
        _fake_run_blastp_filter({"AAAKKKAAA": "Safe", "BBBCCCBBB": "Safe"}),
    )
    df = pd.DataFrame({"sequence": ["AAAKKKAAA", "BBBCCCBBB"], "extra_col": [1, 2]})

    result = filter_self_tolerant(df, "sequence")

    assert list(result["sequence"]) == ["AAAKKKAAA", "BBBCCCBBB"]
    assert list(result["extra_col"]) == [1, 2]


def test_filter_self_tolerant_df_vacio_no_invoca_blast(monkeypatch):
    calls = []
    monkeypatch.setattr(
        blast_engine_module, "run_blastp_filter", lambda *a, **k: calls.append(1)
    )

    result = filter_self_tolerant(pd.DataFrame(columns=["sequence"]), "sequence")

    assert result.empty
    assert not calls


def test_filter_self_tolerant_overwrites_the_stale_max_pident_of_the_parent_region(monkeypatch):
    """A regression of the real bug corrected (see the docstring of 'filter_self_tolerant').

    'df' already carries 'max_pident'/'blast_task'/'blast_evalue' computed over
    the wider PARENT region (as really happens in the pipeline: 'safe_df'
    inherits these columns from Phase 4). The internal recheck over the FINAL
    sequence computes a different 'max_pident' (57.9, simulating the real case
    found with BLAST against the human proteome) -- that fresh value must
    replace the old one (0.0) in the result, neither coexisting with it nor
    being discarded.
    """
    monkeypatch.setattr(
        blast_engine_module, "run_blastp_filter",
        _fake_run_blastp_filter(
            status_by_sequence={"VENTANAFINAL": "Safe"},
            pident_by_sequence={"VENTANAFINAL": 57.9},
        ),
    )
    df = pd.DataFrame({
        "accession": ["P1"],
        "sequence": ["VENTANAFINAL"],
        # STALE values from Phase 4's parent region (wider, already trimmed to
        # 'sequence' before arriving here -- the same scenario as a real 'safe_df').
        "blast_task": ["blastp"],
        "blast_evalue": [0.05],
        "max_pident": [0.0],
    })

    result = filter_self_tolerant(df, "sequence")

    assert result["max_pident"].iloc[0] == 57.9  # fresh, NOT the stale 0.0 of the parent region
    assert result["blast_task"].iloc[0] == "blastp-short"  # refreshed as well
    assert result["blast_evalue"].iloc[0] == 50.0  # refreshed as well


def test_filter_self_tolerant_adds_max_pident_when_the_df_lacks_it(monkeypatch):
    """The HTL/CTL route (Phases 5/5b): 'df' does not come from an earlier BLAST and
    does not carry these columns yet -- they must appear as new ones (there is no
    stale value to overwrite, but before the fix they were lost all the same because
    only 'status' was used)."""
    monkeypatch.setattr(
        blast_engine_module, "run_blastp_filter",
        _fake_run_blastp_filter(
            status_by_sequence={"AAAKKKAAA": "Safe"},
            pident_by_sequence={"AAAKKKAAA": 12.3},
        ),
    )
    df = pd.DataFrame({"accession": ["P1"], "sequence_f5": ["AAAKKKAAA"], "n_alleles_promiscuous": [5]})

    result = filter_self_tolerant(df, "sequence_f5")

    assert result["max_pident"].iloc[0] == 12.3
    assert result["n_alleles_promiscuous"].iloc[0] == 5  # the rest of the original columns are preserved
