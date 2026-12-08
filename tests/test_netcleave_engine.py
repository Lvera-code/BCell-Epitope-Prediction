"""Tests of the Phase 5b annotation (src/engines/netcleave_engine.py): the match of an
exact C-terminal proteasomal cut between an MHC-I/II traceback and NetCleave's output.

It covers ``annotate_cterm_cleavage`` (a pure function, no subprocess): given a
candidate and one or more candidate cut windows, it verifies that a match counts only
when ``cleavage_position`` falls EXACTLY one residue after the candidate's last
residue inside its source sequence -- not "there is some cut in the region" in a lax
sense. ``predict_cleavage`` itself depends on the real binary (a dedicated venv),
outside the scope of a unit test.
"""

import pandas as pd

from src.engines.netcleave_engine import annotate_cterm_cleavage


def _traceback(sequence_f5):
    return pd.DataFrame({"accession": ["ACC1"], "sequence_f5": [sequence_f5]})


def _cleavage_row(source_sequence, cleavage_position, cleavage_score=0.5):
    return {
        "sequence_window": "XXX|XXX",
        "cleavage_position": cleavage_position,
        "cleavage_residue": "A",
        "cleavage_score": cleavage_score,
        "source_sequence": source_sequence,
    }


def test_an_empty_traceback_returns_the_new_columns_with_no_matches():
    result = annotate_cterm_cleavage(pd.DataFrame(columns=["accession", "sequence_f5"]), pd.DataFrame())

    assert list(result.columns) == ["accession", "sequence_f5", "netcleave_c_term_match", "netcleave_c_term_score"]
    assert result.empty


def test_an_empty_cleavage_matches_nothing():
    traceback_df = _traceback("DEFGHIJK")

    result = annotate_cterm_cleavage(traceback_df, pd.DataFrame())

    assert result.iloc[0]["netcleave_c_term_match"] == False  # noqa: E712 (numpy bool, no Python bool)
    assert pd.isna(result.iloc[0]["netcleave_c_term_score"])


def test_exact_cleavage_at_the_c_terminal_boundary_matches():
    # source_sequence = 'ABCDEFGHIJKLMNOP'; the candidate 'DEFGHIJK' ends at
    # offset 3 (0-indexed) + len 8 = 11 (0-indexed exclusive) -> the 1-indexed cut
    # IMMEDIATELY AFTER falls at position 3 + 8 + 1 = 12.
    traceback_df = _traceback("DEFGHIJK")
    cleavage_df = pd.DataFrame([_cleavage_row("ABCDEFGHIJKLMNOP", cleavage_position=12, cleavage_score=0.87)])

    result = annotate_cterm_cleavage(traceback_df, cleavage_df)

    assert result.iloc[0]["netcleave_c_term_match"] == True  # noqa: E712 (numpy bool, no Python bool)
    assert result.iloc[0]["netcleave_c_term_score"] == 0.87


def test_cleavage_shifted_by_one_residue_does_not_match():
    traceback_df = _traceback("DEFGHIJK")
    # One residue before (11) and one after (13) the exact boundary (12): neither counts.
    cleavage_df = pd.DataFrame(
        [
            _cleavage_row("ABCDEFGHIJKLMNOP", cleavage_position=11),
            _cleavage_row("ABCDEFGHIJKLMNOP", cleavage_position=13),
        ]
    )

    result = annotate_cterm_cleavage(traceback_df, cleavage_df)

    assert result.iloc[0]["netcleave_c_term_match"] == False  # noqa: E712 (numpy bool, no Python bool)


def test_candidate_without_a_matching_origin_sequence_does_not_match():
    traceback_df = _traceback("ZZZZZZZZ")  # not a substring of any source_sequence
    cleavage_df = pd.DataFrame([_cleavage_row("ABCDEFGHIJKLMNOP", cleavage_position=12)])

    result = annotate_cterm_cleavage(traceback_df, cleavage_df)

    assert result.iloc[0]["netcleave_c_term_match"] == False  # noqa: E712 (numpy bool, no Python bool)


def test_it_takes_the_best_score_among_several_exact_matches():
    traceback_df = _traceback("DEFGHIJK")
    # Two different source sequences, both holding the candidate with an exact cut
    # at the boundary -- the higher score must be kept.
    cleavage_df = pd.DataFrame(
        [
            _cleavage_row("ABCDEFGHIJKLMNOP", cleavage_position=12, cleavage_score=0.30),
            # 'DEFGHIJK' starts at offset 2 of 'XXDEFGHIJKYYY' -> the exact boundary = 2+8+1 = 11.
            _cleavage_row("XXDEFGHIJKYYY", cleavage_position=11, cleavage_score=0.95),
        ]
    )

    result = annotate_cterm_cleavage(traceback_df, cleavage_df)

    assert result.iloc[0]["netcleave_c_term_match"] == True  # noqa: E712 (numpy bool, no Python bool)
    assert result.iloc[0]["netcleave_c_term_score"] == 0.95


def test_multiples_candidatos_independientes():
    traceback_df = pd.DataFrame(
        {"accession": ["ACC1", "ACC2"], "sequence_f5": ["DEFGHIJK", "NOMATCH"]}
    )
    cleavage_df = pd.DataFrame([_cleavage_row("ABCDEFGHIJKLMNOP", cleavage_position=12, cleavage_score=0.87)])

    result = annotate_cterm_cleavage(traceback_df, cleavage_df)

    assert result.iloc[0]["netcleave_c_term_match"] == True  # noqa: E712 (numpy bool, no Python bool)
    assert result.iloc[1]["netcleave_c_term_match"] == False  # noqa: E712 (numpy bool, no Python bool)
    assert result.iloc[0]["accession"] == "ACC1"
    assert result.iloc[1]["accession"] == "ACC2"


def test_it_does_not_mutate_the_original_traceback():
    traceback_df = _traceback("DEFGHIJK")
    original_columns = list(traceback_df.columns)

    annotate_cterm_cleavage(traceback_df, pd.DataFrame())

    assert list(traceback_df.columns) == original_columns
