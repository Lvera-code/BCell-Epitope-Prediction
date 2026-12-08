"""Tests of Phase 3: the annotated logical union of N engines (src/engines/consensus.py).

Entirely pure logic (pandas), without subprocess or external binaries. It covers the
three scenarios of contributing engines the pipeline supports: sequence engines alone
(Route 1: bepipred+epidope), structural engines alone (Route 2: discotope+scannet),
and all four together (Route 3).
"""

import pandas as pd
import pytest

from src.engines.consensus import (
    MIN_FINAL_PEPTIDE_LENGTH,
    _origin_label,
    accession_id,
    build_annotated_union_table,
)


def _epitope_row(accession, start, end, mean_score=0.5):
    return {"accession": accession, "start": start, "end": end, "mean_score": mean_score}


def _epitope_df(rows):
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["accession", "start", "end", "mean_score"])


FULL_SEQ = "M" * 30 + "ABCDEFGHIJKLMNOPQRSTUVWXYZ" + "M" * 50  # positions 31-56 = A..Z


def test_accession_id_normalizes_to_the_first_token():
    assert accession_id("P03377 env polyprotein [HIV]") == "P03377"
    assert accession_id("P03377") == "P03377"
    assert accession_id("") == ""


def test_an_empty_engine_dfs_raises_value_error():
    with pytest.raises(ValueError):
        build_annotated_union_table({}, {})


# --- Scenario 1: sequence engines alone (Route 1: bepipred + epidope) ---

def test_route1_bepipred_only_region_is_labelled_as_such():
    engine_dfs = {
        "bepipred": _epitope_df([_epitope_row("ACC1", 31, 45)]),  # 15 aa >= min_length
        "epidope": _epitope_df([]),
    }
    lookup = {"ACC1": FULL_SEQ}

    result = build_annotated_union_table(engine_dfs, lookup)

    assert len(result) == 1
    assert result.loc[0, "origin"] == "Bp"
    assert result.loc[0, "bepipred_score"] == 0.5
    assert pd.isna(result.loc[0, "epidope_score"])
    assert result.loc[0, "sequence"] == FULL_SEQ[30:45]


def test_route1_overlapping_regions_merge_and_list_both_engines():
    engine_dfs = {
        "bepipred": _epitope_df([_epitope_row("ACC1", 31, 45, mean_score=0.6)]),
        "epidope": _epitope_df([_epitope_row("ACC1", 40, 56, mean_score=0.9)]),
    }
    lookup = {"ACC1": FULL_SEQ}

    result = build_annotated_union_table(engine_dfs, lookup)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["start"] == 31 and row["end"] == 56  # min start, max end (a merge, not an intersection)
    assert row["origin"] == "Bp+Ed"
    assert row["bepipred_score"] == 0.6
    assert row["epidope_score"] == 0.9
    assert row["sequence"] == FULL_SEQ[30:56]


def test_route1_non_overlapping_regions_stay_separate():
    engine_dfs = {
        "bepipred": _epitope_df([_epitope_row("ACC1", 31, 45)]),
        "epidope": _epitope_df([_epitope_row("ACC1", 47, 56)]),  # a 1-residue gap, so no overlap
    }
    lookup = {"ACC1": FULL_SEQ}

    result = build_annotated_union_table(engine_dfs, lookup)

    assert len(result) == 2
    assert list(result["origin"]) == ["Bp", "Ed"]


def test_route1_minimum_length_filter_drops_short_regions():
    engine_dfs = {
        "bepipred": _epitope_df([_epitope_row("ACC1", 31, 35)]),  # 5 aa < 9
        "epidope": _epitope_df([]),
    }
    lookup = {"ACC1": FULL_SEQ}

    result = build_annotated_union_table(engine_dfs, lookup, min_length=MIN_FINAL_PEPTIDE_LENGTH)

    assert result.empty


# --- Scenario 2: structural engines alone (Route 2: discotope + scannet) ---

def test_route2_structural_only_assumes_no_sequence_engine():
    engine_dfs = {
        "discotope": _epitope_df([_epitope_row("PDB1", 31, 45, mean_score=0.92)]),
        "scannet": _epitope_df([_epitope_row("PDB1", 40, 56, mean_score=0.75)]),
    }
    lookup = {"PDB1": FULL_SEQ}

    result = build_annotated_union_table(engine_dfs, lookup)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["origin"] == "Dt+Sn"
    assert row["discotope_score"] == 0.92
    assert row["scannet_score"] == 0.75
    assert "bepipred_score" not in result.columns
    assert "epidope_score" not in result.columns


def test_route2_discotope_only_region():
    engine_dfs = {
        "discotope": _epitope_df([_epitope_row("PDB1", 31, 45, mean_score=0.95)]),
        "scannet": _epitope_df([]),
    }
    lookup = {"PDB1": FULL_SEQ}

    result = build_annotated_union_table(engine_dfs, lookup)

    assert len(result) == 1
    assert result.loc[0, "origin"] == "Dt"
    assert pd.isna(result.loc[0, "scannet_score"])


def test_route2_checks_bounds_against_position_mapping_without_raising(caplog):
    # position_mapping is used only as a check (see the module ADR): with
    # coordinates within range, it must neither alter the result nor fail.
    engine_dfs = {
        "discotope": _epitope_df([_epitope_row("PDB1", 31, 45, mean_score=0.92)]),
        "scannet": _epitope_df([]),
    }
    lookup = {"PDB1": FULL_SEQ}
    position_mapping = pd.DataFrame({
        "accession": ["PDB1"] * len(FULL_SEQ),
        "fasta_position": range(1, len(FULL_SEQ) + 1),
    })

    result = build_annotated_union_table(engine_dfs, lookup, position_mapping=position_mapping)

    assert len(result) == 1
    assert not any("beyond the length" in msg for msg in caplog.messages)


def test_route2_out_of_range_coordinates_log_a_warning(caplog):
    engine_dfs = {
        "discotope": _epitope_df([_epitope_row("PDB1", 1, 9, mean_score=0.92)]),
        "scannet": _epitope_df([]),
    }
    short_seq = "M" * 5  # shorter than the 'end'=9 reported by discotope
    lookup = {"PDB1": short_seq}
    position_mapping = pd.DataFrame({"accession": ["PDB1"] * 5, "fasta_position": range(1, 6)})

    build_annotated_union_table(engine_dfs, lookup, position_mapping=position_mapping)

    assert any("beyond the length" in msg for msg in caplog.messages)


# --- Scenario 3: all four engines together (Route 3) ---

def test_route3_all_4_engines_contribute_to_one_merged_region():
    engine_dfs = {
        "bepipred": _epitope_df([_epitope_row("PDB1", 31, 40, mean_score=0.2)]),
        "epidope": _epitope_df([_epitope_row("PDB1", 38, 46, mean_score=0.85)]),
        "discotope": _epitope_df([_epitope_row("PDB1", 44, 50, mean_score=0.93)]),
        "scannet": _epitope_df([_epitope_row("PDB1", 48, 56, mean_score=0.6)]),
    }
    lookup = {"PDB1": FULL_SEQ}

    result = build_annotated_union_table(engine_dfs, lookup)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["start"] == 31 and row["end"] == 56  # transitive merge of the 4 chained intervals
    assert row["origin"] == "Full consensus"
    for key in ("bepipred", "epidope", "discotope", "scannet"):
        assert result.loc[0, f"{key}_score"] == engine_dfs[key].iloc[0]["mean_score"]


def test_route3_engine_missing_for_one_accession_does_not_break_the_others():
    engine_dfs = {
        "bepipred": _epitope_df([_epitope_row("ACC1", 31, 45), _epitope_row("ACC2", 31, 45)]),
        "epidope": _epitope_df([_epitope_row("ACC1", 31, 45)]),  # it did not run (or found nothing) for ACC2
        "discotope": _epitope_df([]),
        "scannet": _epitope_df([]),
    }
    lookup = {"ACC1": FULL_SEQ, "ACC2": FULL_SEQ}

    result = build_annotated_union_table(engine_dfs, lookup)

    acc1_row = result[result["accession"] == "ACC1"].iloc[0]
    acc2_row = result[result["accession"] == "ACC2"].iloc[0]
    assert acc1_row["origin"] == "Bp+Ed"
    assert acc2_row["origin"] == "Bp"


def test_output_columns_include_score_and_region_for_every_engine_in_engine_dfs():
    engine_dfs = {
        "bepipred": _epitope_df([_epitope_row("ACC1", 31, 45)]),
        "discotope": _epitope_df([]),
    }
    result = build_annotated_union_table(engine_dfs, {"ACC1": FULL_SEQ})

    for key in ("bepipred", "discotope"):
        assert f"{key}_score" in result.columns
        assert f"{key}_region" in result.columns


# --- 'origin' labels: two-letter abbreviations plus 'Full consensus' ----------------

def test_origin_label_single_engine_is_just_the_abbreviation():
    assert _origin_label(["bepipred"]) == "Bp"
    assert _origin_label(["epidope"]) == "Ed"
    assert _origin_label(["discotope"]) == "Dt"
    assert _origin_label(["scannet"]) == "Sn"


def test_origin_label_two_engines_abbreviations_joined_by_a_plus():
    assert _origin_label(["bepipred", "epidope"]) == "Bp+Ed"
    assert _origin_label(["discotope", "scannet"]) == "Dt+Sn"
    # Any combination, not merely the "natural" pairs -- this is precisely what
    # allows them to be told apart unambiguously.
    assert _origin_label(["bepipred", "discotope"]) == "Bp+Dt"
    assert _origin_label(["epidope", "scannet"]) == "Ed+Sn"
    assert _origin_label(["bepipred", "scannet"]) == "Bp+Sn"
    assert _origin_label(["epidope", "discotope"]) == "Ed+Dt"


def test_origin_label_order_follows_that_of_contributing_keys():
    assert _origin_label(["epidope", "bepipred"]) == "Ed+Bp"
    assert _origin_label(["scannet", "discotope"]) == "Sn+Dt"


def test_origin_label_three_engines_abbreviations_joined_by_a_plus():
    assert _origin_label(["bepipred", "epidope", "discotope"]) == "Bp+Ed+Dt"
    assert _origin_label(["bepipred", "discotope", "scannet"]) == "Bp+Dt+Sn"


def test_origin_label_all_4_engines_is_full_consensus():
    assert _origin_label(["bepipred", "epidope", "discotope", "scannet"]) == "Full consensus"
    # The order of the keys does not change the result: always exactly the four.
    assert _origin_label(["scannet", "bepipred", "discotope", "epidope"]) == "Full consensus"


def test_route3_partial_combination_of_3_engines_is_not_full_consensus(caplog):
    # An end-to-end fusion where three of the four engines contribute (scannet is
    # missing): it must NOT be labelled 'Full consensus' (reserved for all four exactly).
    engine_dfs = {
        "bepipred": _epitope_df([_epitope_row("PDB1", 31, 45, mean_score=0.2)]),
        "epidope": _epitope_df([_epitope_row("PDB1", 40, 56, mean_score=0.85)]),
        "discotope": _epitope_df([_epitope_row("PDB1", 44, 56, mean_score=0.93)]),
        "scannet": _epitope_df([]),
    }
    lookup = {"PDB1": FULL_SEQ}

    result = build_annotated_union_table(engine_dfs, lookup)

    assert len(result) == 1
    assert result.loc[0, "origin"] == "Bp+Ed+Dt"
