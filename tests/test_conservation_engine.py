"""Tests of Phase 6b (src/engines/conservation_engine.py): breadth of conservation.

It covers the pure functions: breadth per query (``_panel_breadth_by_query``,
analogous to blast_engine's ``_max_identity_by_query`` but counting the DISTINCT
panel sequences matched rather than the best hit alone), the count of panel
sequences (``_count_panel_sequences``) and the content-based cache hash
(``_panel_cache_dir``). ``ensure_panel_db``/``run_conservation_filter`` themselves
depend on the real 'makeblastdb'/'blastp' binaries, outside the scope of a unit
test (the same criterion as ``run_blastp_filter`` in test_blast_engine.py).
"""

from pathlib import Path

import pandas as pd
import pytest

import numpy as np

import src.engines.conservation_engine as conservation_engine_module
from src.engines.conservation_engine import (
    _count_panel_sequences,
    _detect_terminal_trim,
    _panel_breadth_by_query,
    _panel_cache_dir,
    _query_position_coverage,
    run_conservation_filter,
)


# --- _panel_breadth_by_query: breadth (distinct panel sequences) ---------------------


def _hit(qidx, sseqid, pident, length):
    return {
        "qseqid": f"peptide_{qidx}", "sseqid": sseqid, "pident": pident,
        "length": length, "mismatch": 0, "gapopen": 0, "qstart": 1, "qend": length,
        "sstart": 1, "send": length, "evalue": 1.0, "bitscore": 10.0,
    }


def test_empty_hits_return_an_empty_series():
    result = _panel_breadth_by_query(pd.DataFrame(), pd.Series(dtype=int), identity_threshold=90.0, min_query_coverage=0.9)
    assert result.empty


def test_counts_distinct_sequences_not_just_the_best_hit():
    # Three panel strains match the same candidate (the same qseqid), each with a
    # different sseqid -- unlike max_pident, what matters here is HOW MANY
    # distinct strains match, not merely the best.
    hits = pd.DataFrame([
        _hit(0, "strain_A", pident=95.0, length=20),
        _hit(0, "strain_B", pident=92.0, length=20),
        _hit(0, "strain_C", pident=100.0, length=20),
    ])
    query_lengths = pd.Series({0: 20})

    result = _panel_breadth_by_query(hits, query_lengths, identity_threshold=90.0, min_query_coverage=0.9)

    assert result["peptide_0"] == 3


def test_hits_below_the_identity_threshold_do_not_count():
    hits = pd.DataFrame([
        _hit(0, "strain_A", pident=95.0, length=20),
        _hit(0, "strain_B", pident=50.0, length=20),  # below the threshold, it does not count
    ])
    query_lengths = pd.Series({0: 20})

    result = _panel_breadth_by_query(hits, query_lengths, identity_threshold=90.0, min_query_coverage=0.9)

    assert result["peptide_0"] == 1


def test_hits_with_insufficient_coverage_do_not_count():
    # The same anti-noise criterion as _max_identity_by_query: a minuscule
    # fragment at 100% identity does not count if it does not cover enough of the candidate.
    hits = pd.DataFrame([_hit(0, "strain_A", pident=100.0, length=5)])
    query_lengths = pd.Series({0: 20})  # coverage 5/20 = 0.25

    result = _panel_breadth_by_query(hits, query_lengths, identity_threshold=90.0, min_query_coverage=0.9)

    assert result.empty


def test_the_same_repeated_sseqid_counts_only_once():
    # Two different alignments against the SAME panel sequence (two local
    # regions, say) must not inflate the breadth.
    hits = pd.DataFrame([
        _hit(0, "strain_A", pident=95.0, length=20),
        _hit(0, "strain_A", pident=98.0, length=20),
    ])
    query_lengths = pd.Series({0: 20})

    result = _panel_breadth_by_query(hits, query_lengths, identity_threshold=90.0, min_query_coverage=0.9)

    assert result["peptide_0"] == 1


def test_multiples_queries_independientes():
    hits = pd.DataFrame([
        _hit(0, "strain_A", pident=95.0, length=10),
        _hit(0, "strain_B", pident=91.0, length=10),
        _hit(1, "strain_A", pident=100.0, length=3),  # insufficient coverage for query 1
    ])
    query_lengths = pd.Series({0: 10, 1: 15})

    result = _panel_breadth_by_query(hits, query_lengths, identity_threshold=90.0, min_query_coverage=0.9)

    assert result["peptide_0"] == 2
    assert "peptide_1" not in result.index


# --- _count_panel_sequences -----------------------------------------------------------


def test_count_panel_sequences(tmp_path):
    panel = tmp_path / "panel.fasta"
    panel.write_text(">strain_A\nMKV\n>strain_B\nMKL\n>strain_C\nMKT\n")

    assert _count_panel_sequences(panel) == 3


def test_count_panel_sequences_vacio(tmp_path):
    panel = tmp_path / "vacio.fasta"
    panel.write_text("")

    assert _count_panel_sequences(panel) == 0


# --- _panel_cache_dir: a hash by CONTENT, not by path --------------------------------


def test_same_content_same_cache_dir(tmp_path):
    panel_a = tmp_path / "a.fasta"
    panel_b = tmp_path / "b.fasta"
    panel_a.write_text(">strain_A\nMKV\n")
    panel_b.write_text(">strain_A\nMKV\n")  # same content, different path

    assert _panel_cache_dir(panel_a) == _panel_cache_dir(panel_b)


def test_different_content_different_cache_dir(tmp_path):
    panel_a = tmp_path / "a.fasta"
    panel_b = tmp_path / "b.fasta"
    panel_a.write_text(">strain_A\nMKV\n")
    panel_b.write_text(">strain_A\nMKW\n")  # one residue different

    assert _panel_cache_dir(panel_a) != _panel_cache_dir(panel_b)


# --- _query_position_coverage / _detect_terminal_trim: terminal coverage cliff ----------


def test_query_position_coverage_computes_the_fraction_per_position():
    # 2 hits: one covers it all (0-13), the other leaves the last 2 residues out (0-11).
    hits = pd.DataFrame([_hit(0, "strain_A", pident=95.0, length=14), _hit(0, "strain_B", pident=95.0, length=14)])
    hits.loc[1, "qend"] = 12  # 1-indexed inclusive -> covers 0-indexed 0-11

    coverage = _query_position_coverage(hits, length=14)

    assert coverage[:12] == pytest.approx(np.ones(12))
    assert coverage[12] == pytest.approx(0.5)
    assert coverage[13] == pytest.approx(0.5)


def test_detect_terminal_trim_spots_a_non_native_tail():
    # A solid core (12 residues at 100%) plus a tail of 2 residues with almost no
    # coverage, exactly the real pattern verified in 4XAW (gp41 MPER plus a crystallization tail).
    coverage = np.array([1.0] * 12 + [0.01, 0.0])

    trim = _detect_terminal_trim(coverage)

    assert trim == (0, 11)


def test_detect_terminal_trim_ignores_a_gradual_decline_with_no_cliff():
    # A gradual decline (the normal variability of a real strain panel), without a
    # clean cliff: it must not fire.
    coverage = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.6, 0.4, 0.3, 0.2])

    assert _detect_terminal_trim(coverage) is None


def test_detect_terminal_trim_ignores_a_single_noisy_residue():
    # A single residue with low coverage at the end is not enough (a contiguous
    # stretch of at least 2 is required), so as not to over-fire on spot noise.
    coverage = np.array([1.0] * 10 + [0.0])

    assert _detect_terminal_trim(coverage) is None


def test_detect_terminal_trim_ignora_nucleo_interior_mediocre():
    # An end with a real drop, but the "core" does not have high coverage either:
    # this is not the non-native tail pattern, it is a weak signal in general.
    coverage = np.array([0.5] * 10 + [0.0, 0.0])

    assert _detect_terminal_trim(coverage) is None


def test_run_conservation_filter_detect_terminal_trim_is_opt_in(tmp_path, monkeypatch):
    # The same coverage pattern as test_detect_terminal_trim_spots_a_non_native_tail
    # (a solid core of 12 plus a tail of 2 residues without coverage), but end to
    # end through run_conservation_filter: by default (detect_terminal_trim=False,
    # the value the HTL/CTL blocks use in pipeline.py) it must annotate NOTHING,
    # even though the pattern would fire. Only detect_terminal_trim=True (the
    # B-cell block) must populate the columns.
    seq = "WFDITNWLWYIKKK"  # 14 aa
    # 19 hits cover the core alone (0-11); a single hit covers the tail as well
    # (residual noise, as in 4XAW's real pattern) -- coverage in the tail =
    # 1/20 = 5%, below _TERMINAL_TRIM_LOW_COVERAGE.
    hits = pd.DataFrame([_hit(0, f"strain_{i}", pident=95.0, length=12 if i < 19 else 14) for i in range(20)])
    hits.loc[hits.index < 19, "qend"] = 12
    hits.loc[hits.index >= 19, "qend"] = 14

    monkeypatch.setattr(conservation_engine_module, "ensure_panel_db", lambda path: (Path("fake_db"), 2994))
    monkeypatch.setattr(conservation_engine_module, "_run_blastp_batch", lambda *a, **k: hits.copy())

    candidates = pd.DataFrame({"sequence": [seq]})

    default_result = run_conservation_filter(candidates, "fake_panel.fasta")
    assert default_result["conservation_query_trim_start"].isna().all()
    assert default_result["conservation_pct_native_core"].isna().all()

    trimmed_result = run_conservation_filter(candidates, "fake_panel.fasta", detect_terminal_trim=True)
    assert trimmed_result.loc[0, "conservation_query_trim_start"] == 1
    assert trimmed_result.loc[0, "conservation_query_trim_end"] == 12
    assert trimmed_result.loc[0, "conservation_pct_native_core"] > trimmed_result.loc[0, "conservation_pct"]


def test_detect_terminal_trim_does_not_fire_on_a_native_candidate():
    # A real negative control from the panel (a native B-cell candidate of gp120):
    # uniformly high coverage across the whole candidate.
    coverage = np.array([0.95] * 13)

    assert _detect_terminal_trim(coverage) is None


def test_detect_terminal_trim_ignores_a_long_hypervariable_region():
    # A real regression found while checking against the LANL/CATNAP panel:
    # the native candidate 312-324 of gp120 (3NGB), a hypervariable region of the
    # CD4bs. Five nearly universal residues plus eight with uniformly low coverage
    # (about 5-6%, not about 0%): a low-coverage stretch LONGER than
    # _TERMINAL_TRIM_MAX_RUN is real biological variability, not a short
    # crystallization/cloning tail, and must not be trimmed.
    coverage = np.array([0.99, 0.99, 0.99, 0.99, 0.99, 0.05, 0.06, 0.06, 0.06, 0.06, 0.06, 0.05, 0.05])

    assert _detect_terminal_trim(coverage) is None


def test_detect_terminal_trim_respects_the_upper_cap_at_the_right_end():
    # A low-coverage tail of exactly _TERMINAL_TRIM_MAX_RUN (5) DOES count (the
    # limit is inclusive), but one residue more no longer does.
    coverage_ok = np.array([1.0] * 10 + [0.0] * 5)
    assert _detect_terminal_trim(coverage_ok) == (0, 9)

    coverage_too_long = np.array([1.0] * 10 + [0.0] * 6)
    assert _detect_terminal_trim(coverage_too_long) is None
