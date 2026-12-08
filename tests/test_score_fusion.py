"""Tests of Phase 3 (src/engines/score_fusion.py): the continuous fusion of scores and
the top-up mechanism to ``TARGET_CANDIDATES`` plus the lazy reserve.

Pure logic (no subprocess), tested end to end with synthetic DataFrames of raw
per-residue scores (two engines, the bepipred+epidope combination unless stated
otherwise), controlling each residue's normalized score so as to produce predictable
threshold patterns.
"""

import pandas as pd
import pytest

from src.engines import bepipred_engine, discotope_engine, epidope_engine, scannet_engine
from src.engines.score_fusion import (
    FALLBACK_WINDOW,
    FUSION_BOUNDS,
    RESERVE_EXTRA,
    TARGET_CANDIDATES,
    fuse_and_extract_regions,
)

ACCESSION = "TEST_PROT"


def _raw_for_norm(engine: str, norm: float) -> float:
    """The raw score that, once normalized with ``FUSION_BOUNDS[engine]``, gives exactly ``norm``."""
    lo, hi = FUSION_BOUNDS[engine]
    return lo + norm * (hi - lo)


def _engine_df(engine: str, norms):
    accession_col = {"bepipred": bepipred_engine.ACCESSION_COLUMN, "epidope": epidope_engine.ACCESSION_COLUMN,
                      "discotope": discotope_engine.ACCESSION_COLUMN, "scannet": scannet_engine.ACCESSION_COLUMN}[engine]
    score_col = {"bepipred": bepipred_engine.SCORE_COLUMN, "epidope": epidope_engine.SCORE_COLUMN,
                 "discotope": discotope_engine.SCORE_COLUMN, "scannet": scannet_engine.SCORE_COLUMN}[engine]
    residue_col = {"bepipred": "Residue", "epidope": epidope_engine.RESIDUE_COLUMN,
                   "discotope": discotope_engine.RESIDUE_COLUMN, "scannet": scannet_engine.RESIDUE_COLUMN}[engine]
    return pd.DataFrame({
        accession_col: [ACCESSION] * len(norms),
        residue_col: ["A"] * len(norms),
        score_col: [_raw_for_norm(engine, n) for n in norms],
    })


def _fuse_two_engines(engine_a: str, engine_b: str, norms_a, norms_b):
    raw_dfs = {engine_a: _engine_df(engine_a, norms_a), engine_b: _engine_df(engine_b, norms_b)}
    sequence_lookup = {ACCESSION: "A" * len(norms_a)}
    return fuse_and_extract_regions(raw_dfs, sequence_lookup)


def _regions(df: pd.DataFrame):
    """A list of 1-indexed (start, end) pairs, to check overlap between the result's rows."""
    return list(zip(df["start"], df["end"]))


def _overlaps(a, b) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _assert_no_overlaps(df: pd.DataFrame):
    regions = _regions(df)
    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            assert not _overlaps(regions[i], regions[j]), f"overlapping regions: {regions[i]} and {regions[j]}"


class TestWithoutTopUp:
    """Antigens that ALREADY reach TARGET_CANDIDATES by threshold: no top_up, no reserve."""

    def test_three_regions_above_threshold_trigger_no_top_up(self):
        n = 40
        norms_a = [0.0] * n
        norms_b = [0.0] * n
        for start in (0, 15, 30):
            for i in range(start, start + 9):
                norms_a[i] = 1.0
                norms_b[i] = 1.0
        df = _fuse_two_engines("bepipred", "epidope", norms_a, norms_b)

        assert len(df) == 3
        assert set(df["candidate_source"]) == {"threshold"}
        assert not df["fallback"].any()
        _assert_no_overlaps(df)


class TestCompletadoYReserva:
    """Antigens with fewer than TARGET_CANDIDATES regions above the threshold: top-up plus reserve."""

    def test_one_region_above_threshold_tops_up_to_target_and_adds_reserve(self):
        n = 100
        norms_a = [0.3] * n
        norms_b = [0.3] * n  # fused=0.6 everywhere, below 1.164683
        for i in range(0, 9):
            norms_a[i] = 1.0
            norms_b[i] = 1.0  # fused=2.0, the only region above the threshold
        df = _fuse_two_engines("bepipred", "epidope", norms_a, norms_b)

        assert len(df) == TARGET_CANDIDATES + RESERVE_EXTRA  # 1 threshold + 2 top_up + 3 reserve
        counts = df["candidate_source"].value_counts()
        assert counts.get("threshold", 0) == 1
        assert counts.get("top_up", 0) == TARGET_CANDIDATES - 1
        assert counts.get("reserve", 0) == RESERVE_EXTRA
        assert df.loc[df["candidate_source"] == "threshold", "fallback"].eq(False).all()
        assert df.loc[df["candidate_source"] != "threshold", "fallback"].eq(True).all()
        assert (df["length"] == FALLBACK_WINDOW).all()
        _assert_no_overlaps(df)

    def test_zero_regions_above_threshold_with_room_gives_target_plus_reserve(self):
        n = 100
        norms_a = [0.1] * n
        norms_b = [0.1] * n  # fused=0.2 everywhere, no region above the threshold
        df = _fuse_two_engines("bepipred", "epidope", norms_a, norms_b)

        assert len(df) == TARGET_CANDIDATES + RESERVE_EXTRA
        counts = df["candidate_source"].value_counts()
        assert counts.get("threshold", 0) == 0
        assert counts.get("top_up", 0) == TARGET_CANDIDATES
        assert counts.get("reserve", 0) == RESERVE_EXTRA
        assert df["fallback"].all()
        _assert_no_overlaps(df)

    def test_a_short_protein_with_no_room_for_a_second_window_gives_one_candidate(self):
        # 13 residues (as in 8FDD/6B5M): two windows of 9 do not fit without overlap.
        n = 13
        norms_a = [0.1] * n
        norms_b = [0.1] * n
        df = _fuse_two_engines("bepipred", "epidope", norms_a, norms_b)

        assert len(df) == 1
        assert df.iloc[0]["candidate_source"] == "top_up"
        assert bool(df.iloc[0]["fallback"]) is True
        assert df.iloc[0]["length"] == FALLBACK_WINDOW  # 9 of 13 residues; a second window does not fit without overlap


class TestCombinacionesDeMotores:
    """The three supported engine combinations still resolve a valid threshold."""

    def test_discotope_scannet_combination(self):
        n = 30
        norms_dt = [0.0] * n
        norms_sn = [0.0] * n
        for i in range(0, 9):
            norms_dt[i] = 1.0
            norms_sn[i] = 1.0
        df = _fuse_two_engines("discotope", "scannet", norms_dt, norms_sn)
        assert not df.empty
        assert "discotope_score" in df.columns and "scannet_score" in df.columns

    def test_uncalibrated_combination_raises_value_error(self):
        raw_dfs = {"bepipred": _engine_df("bepipred", [0.5] * 20)}
        with pytest.raises(ValueError):
            fuse_and_extract_regions(raw_dfs, {ACCESSION: "A" * 20})
