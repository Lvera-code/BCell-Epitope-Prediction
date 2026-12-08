"""Tests of Phase 7 (src/engines/construct_assembly.py): top-N selection per class,
deduplication by binding core, and assembly with linkers.

The logic is ALMOST entirely pure (no subprocess), and is tested end to end with
synthetic DataFrames replicating the real format of
safe_df/algpred_df/stackgly_df/htl_df/ctl_df. There are two exceptions, both mocked
by default through monkeypatch (autouse):
``predict_allergenicity``/``predict_nglycosylation`` (invoked by
``_pad_short_bcell_candidates``) and ``filter_self_tolerant`` (invoked at the end of
``_select_bcell_candidates``, which DOES run real BLASTp against the human proteome in
production -- unmocked, short synthetic sequences such as poly-A can match by chance
and break tests that are not out to prove THIS mechanism specifically). The tests
dedicated to each of those two mechanisms override the default mock.
"""

import pandas as pd
import pytest

import src.engines.construct_assembly as construct_assembly_module
from src.engines.construct_assembly import assemble_construct
from src.config.settings import Settings


@pytest.fixture(autouse=True)
def _bypass_self_tolerance_reblast(monkeypatch):
    """By default, 'filter_self_tolerant' is a pass-through (nothing is discarded).

    This keeps ALL the tests exercising `_select_bcell_candidates` with real
    output_dir/input_stem from invoking BLASTp for real -- slow and not
    deterministic (it depends on the real human proteome). The tests that DO want
    to exercise the self-tolerance recheck (see the dedicated section below)
    override this mock with one that discards specific sequences.
    """
    monkeypatch.setattr(
        construct_assembly_module, "filter_self_tolerant", lambda df, sequence_col, **kwargs: df
    )


@pytest.fixture(autouse=True)
def _bypass_padding_predictors(monkeypatch):
    """By default, the two predictors invoked by '_pad_short_bcell_candidates' are
    mocked: nothing is an allergen and nothing is glycosylated.

    Without this, any test reaching the padding path invokes AlgPred2 and
    StackGlyEmbed for real, so the result depends on an external installation that
    a fresh clone does not have (EngineExecutionError instead of a verdict on
    Phase 7). The tests dedicated to those two mechanisms override the mock.
    """
    monkeypatch.setattr(
        construct_assembly_module, "predict_allergenicity", _mock_predict_allergenicity(set())
    )
    monkeypatch.setattr(
        construct_assembly_module, "predict_nglycosylation", _mock_predict_nglycosylation(set())
    )


def _safe_df(rows):
    """rows: a list of dicts with at least accession/start/end/sequence plus '{engine}_score' columns."""
    return pd.DataFrame(rows)


def _algpred_df(rows):
    return pd.DataFrame(rows, columns=["sequence", "algpred_score", "algpred_verdict"])


def _stackgly_df(rows):
    return pd.DataFrame(rows, columns=["sequence", "sequon_position", "stackglyembed_verdict", "stackglyembed_score"])


def _conservation_df(rows):
    """rows: a list of dicts with 'sequence'/'conservation_pct' (the same format as Phase 6b)."""
    return pd.DataFrame(rows, columns=["sequence", "conservation_pct"])


def _iedb_df(sequences):
    """rows: a list of sequences with at least one IEDB match (the same minimum format as Phase 6c)."""
    return pd.DataFrame({"sequence": sequences, "source_organism": ["X"] * len(sequences)})


def _htl_ctl_row(accession, sequence_f5, core_9aa, start, end, n_prom, min_rank, netcleave_match=None, netcleave_score=None):
    row = {
        "accession": accession, "sequence_f5": sequence_f5, "core_9aa": core_9aa,
        "start": start, "end": end, "origin": "Ed",
        "n_alleles_promiscuous": n_prom, "n_alleles_evaluated": 27, "min_rank_el": min_rank,
    }
    if netcleave_match is not None:
        row["netcleave_c_term_match"] = netcleave_match
        row["netcleave_c_term_score"] = netcleave_score
    return row


# --- Empty case ----------------------------------------------------------------------


def test_everything_empty_assembles_nothing():
    empty = pd.DataFrame()
    seq, meta = assemble_construct(empty, empty, empty, empty, empty)
    assert seq == ""
    assert meta.empty


# --- B-cell selection: it no longer filters on Allergen/glyco, only annotates --------


def test_bcell_does_not_exclude_allergen_but_annotates_it():
    # The publication validation found that AlgPred2 flagged 7 of the 9
    # candidates evaluated as 'Allergen' with no real clinical correlate -- it
    # stopped excluding them, the same treatment as glycosylation.
    safe = _safe_df([
        {"accession": "A", "start": 1, "end": 10, "sequence": "AAAAAAAAAA", "bepipred_score": 0.9},
        {"accession": "A", "start": 20, "end": 29, "sequence": "BBBBBBBBBB", "bepipred_score": 0.8},
    ])
    algpred = _algpred_df([
        ["AAAAAAAAAA", 0.9, "Allergen"],
        ["BBBBBBBBBB", 0.2, "Non-Allergen"],
    ])
    stackgly = _stackgly_df([])

    seq, meta = assemble_construct(safe, algpred, stackgly, pd.DataFrame(), pd.DataFrame())

    bcell_rows = meta[meta["block"] == "B-cell"]
    assert set(bcell_rows["sequence"]) == {"AAAAAAAAAA", "BBBBBBBBBB"}
    allergen_row = bcell_rows[bcell_rows["sequence"] == "AAAAAAAAAA"].iloc[0]
    non_allergen_row = bcell_rows[bcell_rows["sequence"] == "BBBBBBBBBB"].iloc[0]
    assert "allergen=True" in allergen_row["source_score_note"]
    assert "allergen=False" in non_allergen_row["source_score_note"]


def test_bcell_does_not_exclude_a_glycosylated_sequon_but_annotates_it():
    # Antibodies against glycosylated regions are described -- nothing is
    # discarded for this any longer, it is only annotated.
    safe = _safe_df([
        {"accession": "A", "start": 1, "end": 10, "sequence": "AAAAAAAAAA", "bepipred_score": 0.9},
        {"accession": "A", "start": 20, "end": 29, "sequence": "BBBBBBBBBB", "bepipred_score": 0.8},
    ])
    algpred = _algpred_df([
        ["AAAAAAAAAA", 0.1, "Non-Allergen"],
        ["BBBBBBBBBB", 0.1, "Non-Allergen"],
    ])
    stackgly = _stackgly_df([["AAAAAAAAAA", 3, "Glycosylated", 0.8]])

    seq, meta = assemble_construct(safe, algpred, stackgly, pd.DataFrame(), pd.DataFrame())

    bcell_rows = meta[meta["block"] == "B-cell"]
    assert set(bcell_rows["sequence"]) == {"AAAAAAAAAA", "BBBBBBBBBB"}
    glyco_row = bcell_rows[bcell_rows["sequence"] == "AAAAAAAAAA"].iloc[0]
    non_glyco_row = bcell_rows[bcell_rows["sequence"] == "BBBBBBBBBB"].iloc[0]
    assert "glycosylated=True" in glyco_row["source_score_note"]
    assert "glycosylated=False" in non_glyco_row["source_score_note"]


def test_bcell_with_no_sequon_at_all_is_not_excluded():
    # A peptide that NEVER appears in stackgly_df (0 sequons) must not be treated
    # as risky -- Phase 4c produces rows for real sequons alone.
    safe = _safe_df([{"accession": "A", "start": 1, "end": 10, "sequence": "AAAAAAAAAA", "bepipred_score": 0.9}])
    algpred = _algpred_df([["AAAAAAAAAA", 0.1, "Non-Allergen"]])
    stackgly = _stackgly_df([])  # empty: no peptide had a sequon

    seq, meta = assemble_construct(safe, algpred, stackgly, pd.DataFrame(), pd.DataFrame())

    assert seq == "AAAAAAAAAA"


def test_bcell_ranks_by_best_available_score_and_respects_top_n():
    rows = []
    algpred_rows = []
    for i, score in enumerate([0.9, 0.5, 0.7, 0.3]):
        seq = f"{'X' * i}SEQUENCE{i}"
        rows.append({"accession": "A", "start": i * 10, "end": i * 10 + 9, "sequence": seq, "bepipred_score": score})
        algpred_rows.append([seq, 0.1, "Non-Allergen"])
    safe = _safe_df(rows)
    algpred = _algpred_df(algpred_rows)

    seq, meta = assemble_construct(safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(), top_n_per_class=2)

    bcell_rows = meta[meta["block"] == "B-cell"]
    assert len(bcell_rows) == 2
    # The two with the highest bepipred_score (0.9 and 0.7) must be the ones chosen, in that order.
    assert list(bcell_rows["sequence"]) == ["SEQUENCE0", "XXSEQUENCE2"]


# --- Conservation (Phase 6b, OPTIONAL): it annotates, and neither filters nor ranks ---


def test_bcell_annotates_conservation_when_provided():
    safe = _safe_df([{"accession": "A", "start": 1, "end": 10, "sequence": "AAAAAAAAAA", "bepipred_score": 0.9}])
    algpred = _algpred_df([["AAAAAAAAAA", 0.1, "Non-Allergen"]])
    conservation = _conservation_df([["AAAAAAAAAA", 66.67]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(), conservation_df=conservation
    )

    assert "conservation_pct=66.67" in meta.iloc[0]["source_score_note"]


def test_htl_ctl_annotates_conservation_by_sequence_f5():
    htl = pd.DataFrame([_htl_ctl_row("A", "W1", "HTLCORE", 20, 28, 5, 0.5)])
    ctl = pd.DataFrame([_htl_ctl_row("A", "W2", "CTLCORE", 30, 38, 4, 0.3, netcleave_match=True, netcleave_score=0.9)])
    conservation = _conservation_df([["W1", 100.0], ["W2", 33.33]])

    seq, meta = assemble_construct(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), htl, ctl, conservation_df=conservation
    )

    htl_row = meta[meta["block"] == "HTL"].iloc[0]
    ctl_row = meta[meta["block"] == "CTL"].iloc[0]
    assert "conservation_pct=100.0" in htl_row["source_score_note"]
    assert "conservation_pct=33.33" in ctl_row["source_score_note"]


def test_without_a_conservation_panel_no_column_or_note_is_added():
    # conservation_df=None (the default): behaviour identical to before this
    # parameter existed, without any trace of 'conservation_pct' in the note.
    safe = _safe_df([{"accession": "A", "start": 1, "end": 10, "sequence": "AAAAAAAAAA", "bepipred_score": 0.9}])
    algpred = _algpred_df([["AAAAAAAAAA", 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame())

    assert "conservation_pct" not in meta.iloc[0]["source_score_note"]


# --- Documented regions (Phase 6c, IEDB): annotates, neither filters nor ranks -- B-cell only --


def test_bcell_annotates_documented_region_when_there_is_a_match():
    safe = _safe_df([
        {"accession": "A", "start": 1, "end": 10, "sequence": "AAAAAAAAAA", "bepipred_score": 0.9},
        {"accession": "A", "start": 20, "end": 29, "sequence": "BBBBBBBBBB", "bepipred_score": 0.8},
    ])
    algpred = _algpred_df([
        ["AAAAAAAAAA", 0.1, "Non-Allergen"],
        ["BBBBBBBBBB", 0.1, "Non-Allergen"],
    ])
    iedb = _iedb_df(["AAAAAAAAAA"])  # only AAAAAAAAAA has a documented match

    seq, meta = assemble_construct(safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(), iedb_df=iedb)

    bcell_rows = meta[meta["block"] == "B-cell"]
    matched_row = bcell_rows[bcell_rows["sequence"] == "AAAAAAAAAA"].iloc[0]
    unmatched_row = bcell_rows[bcell_rows["sequence"] == "BBBBBBBBBB"].iloc[0]
    assert "documented_region=True" in matched_row["source_score_note"]
    assert "documented_region=False" in unmatched_row["source_score_note"]


def test_without_an_iedb_df_no_column_or_note_is_added():
    # iedb_df=None (the default): behaviour identical to before this parameter
    # existed, without any trace of 'documented_region' in the note.
    safe = _safe_df([{"accession": "A", "start": 1, "end": 10, "sequence": "AAAAAAAAAA", "bepipred_score": 0.9}])
    algpred = _algpred_df([["AAAAAAAAAA", 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame())

    assert "documented_region" not in meta.iloc[0]["source_score_note"]


def test_an_empty_iedb_df_is_treated_like_none():
    safe = _safe_df([{"accession": "A", "start": 1, "end": 10, "sequence": "AAAAAAAAAA", "bepipred_score": 0.9}])
    algpred = _algpred_df([["AAAAAAAAAA", 0.1, "Non-Allergen"]])
    iedb_empty = pd.DataFrame(columns=["sequence", "source_organism"])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(), iedb_df=iedb_empty
    )

    assert "documented_region" not in meta.iloc[0]["source_score_note"]


def test_documented_region_is_not_annotated_on_htl_ctl():
    # IEDB (Phase 6c) is specifically B-cell assays -- it does not apply to the
    # MHC recognition mechanism of HTL/CTL (see the docstring of iedb_engine),
    # unlike conservation_pct, which does cover all three classes.
    htl = pd.DataFrame([_htl_ctl_row("A", "W1", "HTLCORE", 20, 28, 5, 0.5)])
    iedb = _iedb_df(["W1"])  # even if it "matches" by chance, it must not be annotated on HTL

    seq, meta = assemble_construct(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), htl, pd.DataFrame(), iedb_df=iedb
    )

    htl_row = meta[meta["block"] == "HTL"].iloc[0]
    assert "documented_region" not in htl_row["source_score_note"]


# --- HTL/CTL selection: dedup by core_9aa plus top N ---------------------------------


def test_htl_dedup_by_core_keeps_the_best_row():
    htl = pd.DataFrame([
        _htl_ctl_row("A", "WINDOW1XXXXXXX", "CORE9AAXX", 100, 114, 3, 2.0),
        _htl_ctl_row("A", "WINDOW2XXXXXXX", "CORE9AAXX", 101, 115, 5, 0.5),  # same core, better promiscuity
    ])

    seq, meta = assemble_construct(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), htl, pd.DataFrame())

    htl_rows = meta[meta["block"] == "HTL"]
    assert len(htl_rows) == 1
    # sequence_f5 (the full window with flanks) of the winning row, not the core.
    assert htl_rows.iloc[0]["sequence"] == "WINDOW2XXXXXXX"
    assert "n_alleles_promiscuous=5" in htl_rows.iloc[0]["source_score_note"]
    assert "glycosylated=False" in htl_rows.iloc[0]["source_score_note"]


def test_ctl_prioritizes_a_netcleave_match_over_promiscuity():
    ctl = pd.DataFrame([
        _htl_ctl_row("A", "W1", "COREAAAAA", 1, 9, 10, 0.1, netcleave_match=False, netcleave_score=None),
        _htl_ctl_row("A", "W2", "COREBBBBB", 1, 9, 3, 2.0, netcleave_match=True, netcleave_score=0.5),
    ])

    seq, meta = assemble_construct(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), ctl, top_n_per_class=1
    )

    ctl_rows = meta[meta["block"] == "CTL"]
    assert len(ctl_rows) == 1
    # W2/COREBBBBB has worse promiscuity/%Rank but DOES have a confirmed cut -> it wins.
    # The sequence inserted is sequence_f5 (W2), not the core.
    assert ctl_rows.iloc[0]["sequence"] == "W2"


# --- Linkers and block order ----------------------------------------------------------


def test_intra_and_inter_block_linkers_are_right():
    safe = _safe_df([
        {"accession": "A", "start": 1, "end": 3, "sequence": "BCL1", "bepipred_score": 0.9},
        {"accession": "A", "start": 10, "end": 13, "sequence": "BCL2", "bepipred_score": 0.8},
    ])
    algpred = _algpred_df([["BCL1", 0.1, "Non-Allergen"], ["BCL2", 0.1, "Non-Allergen"]])
    htl = pd.DataFrame([_htl_ctl_row("A", "W1", "HTLCORE", 20, 28, 5, 0.5)])
    ctl = pd.DataFrame([_htl_ctl_row("A", "W2", "CTLCORE", 30, 38, 4, 0.3, netcleave_match=True, netcleave_score=0.9)])

    seq, meta = assemble_construct(safe, algpred, _stackgly_df([]), htl, ctl)

    # The HTL/CTL blocks insert sequence_f5 (the full window with flanks:
    # "W1"/"W2"), not core_9aa.
    expected = (
        "BCL1" + Settings.CONSTRUCT_LINKER_BCELL + "BCL2"
        + Settings.CONSTRUCT_LINKER_INTERBLOCK
        + "W1"
        + Settings.CONSTRUCT_LINKER_INTERBLOCK
        + "W2"
    )
    assert seq == expected


def test_empty_class_is_skipped_with_no_dangling_linker():
    # Without HTL: B-cell must join CTL directly through a single inter-block
    # linker, not two (one "towards" an empty HTL and another "from" it).
    safe = _safe_df([{"accession": "A", "start": 1, "end": 3, "sequence": "BCL1", "bepipred_score": 0.9}])
    algpred = _algpred_df([["BCL1", 0.1, "Non-Allergen"]])
    ctl = pd.DataFrame([_htl_ctl_row("A", "W2", "CTLCORE", 30, 38, 4, 0.3, netcleave_match=True, netcleave_score=0.9)])

    seq, meta = assemble_construct(safe, algpred, _stackgly_df([]), pd.DataFrame(), ctl)

    assert seq == "BCL1" + Settings.CONSTRUCT_LINKER_INTERBLOCK + "W2"
    assert "HTL" not in set(meta["block"])


def test_htl_and_ctl_only_without_bcell():
    # A real case observed with a PDB (7c4s): 0 B-cell candidates survive but
    # HTL/CTL do. The construct must start straight away with HTL, without any
    # linker or gap where the B-cell block "should" go.
    htl = pd.DataFrame([_htl_ctl_row("A", "W1", "HTLCORE", 20, 28, 5, 0.5)])
    ctl = pd.DataFrame([_htl_ctl_row("A", "W2", "CTLCORE", 30, 38, 4, 0.3, netcleave_match=True, netcleave_score=0.9)])

    seq, meta = assemble_construct(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), htl, ctl)

    assert seq == "W1" + Settings.CONSTRUCT_LINKER_INTERBLOCK + "W2"
    assert meta.iloc[0]["block"] == "HTL"
    assert "B-cell" not in set(meta["block"])


def test_a_single_class_with_one_candidate_has_no_intra_linker():
    # A single B-cell candidate, without HTL/CTL: it must insert no intra-block
    # linker (there is no "next" candidate to join).
    safe = _safe_df([{"accession": "A", "start": 1, "end": 3, "sequence": "SINGLE", "bepipred_score": 0.9}])
    algpred = _algpred_df([["SINGLE", 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame())

    assert seq == "SINGLE"
    assert len(meta) == 1


def test_optional_adjuvant_prepended_with_rigid_linker():
    safe = _safe_df([{"accession": "A", "start": 1, "end": 3, "sequence": "BCL1", "bepipred_score": 0.9}])
    algpred = _algpred_df([["BCL1", 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(), adjuvant_sequence="ADJUVANT"
    )

    assert seq == "ADJUVANT" + Settings.CONSTRUCT_LINKER_ADJUVANT + "BCL1"
    assert meta.iloc[0]["block"] == "Adjuvante"


# --- Traceability invariant -----------------------------------------------------------


def test_metadata_always_reconstructs_the_exact_sequence():
    safe = _safe_df([
        {"accession": "A", "start": 1, "end": 3, "sequence": "BCL1", "bepipred_score": 0.9},
        {"accession": "A", "start": 10, "end": 13, "sequence": "BCL2", "bepipred_score": 0.8},
    ])
    algpred = _algpred_df([["BCL1", 0.1, "Non-Allergen"], ["BCL2", 0.1, "Non-Allergen"]])
    htl = pd.DataFrame([
        _htl_ctl_row("A", "W1", "HTLCORE1", 20, 28, 5, 0.5),
        _htl_ctl_row("A", "W2", "HTLCORE2", 40, 48, 4, 0.6),
    ])
    ctl = pd.DataFrame([_htl_ctl_row("A", "W3", "CTLCORE", 30, 38, 4, 0.3, netcleave_match=True, netcleave_score=0.9)])

    seq, meta = assemble_construct(safe, algpred, _stackgly_df([]), htl, ctl)

    assert "".join(meta["sequence"]) == seq
    # Each segment's start/end must be contiguous and consistent with its length.
    for row in meta.itertuples(index=False):
        assert row.end - row.start + 1 == len(row.sequence)
    for i in range(1, len(meta)):
        assert meta.iloc[i]["start"] == meta.iloc[i - 1]["end"] + 1


# --- B-cell ranking by consensus, not by one engine's scale --------------------------


def test_bcell_ranks_by_consensus_not_by_a_single_engine_scale():
    """DiscoTope-3.0 is a calibrated score that may exceed 1 (unlike
    BepiPred/EpiDope/ScanNet, which are bounded to [0,1]). Before the fix, max() of
    the raw scores let that larger scale dominate the ranking. The fix uses each
    candidate's percentile WITHIN its own column, averaged across engines: the
    candidate strong in BOTH engines (SEQC) beats the one dominating in only one by
    pure scale (SEQB), even though SEQB has the highest raw score in the whole table.
    """
    rows = [
        {"accession": "A", "start": 1, "end": 4, "sequence": "SEQA", "bepipred_score": 0.95, "discotope_score": 0.1},
        {"accession": "A", "start": 10, "end": 13, "sequence": "SEQB", "bepipred_score": 0.30, "discotope_score": 45.0},
        {"accession": "A", "start": 20, "end": 23, "sequence": "SEQC", "bepipred_score": 0.60, "discotope_score": 20.0},
        {"accession": "A", "start": 30, "end": 33, "sequence": "SEQD", "bepipred_score": 0.50, "discotope_score": 10.0},
    ]
    safe = _safe_df(rows)
    algpred = _algpred_df([[r["sequence"], 0.1, "Non-Allergen"] for r in rows])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(), top_n_per_class=1
    )

    assert seq == "SEQC"


# --- Trimming long B-cell candidates to their best sub-window (Settings.CONSTRUCT_BCELL_MAX_LENGTH) ---


def test_short_bcell_candidate_is_not_trimmed(tmp_path):
    safe = _safe_df([{"accession": "A", "start": 1, "end": 10, "sequence": "SHORTSEQAA", "bepipred_score": 0.9}])
    algpred = _algpred_df([["SHORTSEQAA", 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(),
        output_dir=tmp_path, input_stem="X", bcell_max_length=20,
    )

    assert seq == "SHORTSEQAA"
    note = meta.loc[meta["block"] == "B-cell", "source_score_note"].iloc[0]
    assert "trimmed_from_length" not in note


def test_long_bcell_candidate_is_trimmed_to_the_best_subwindow(tmp_path):
    # A merged region of 30 aa; the stretch with the highest per-residue score
    # (BepiPred) is at positions 11-15 (1-indexed, absolute) -- 5 residues scoring
    # 0.9, the rest 0.1.
    full_sequence = "A" * 30
    per_residue_scores = [0.1] * 30
    for pos in range(11, 16):
        per_residue_scores[pos - 1] = 0.9

    raw_df = pd.DataFrame({
        "Accession": ["P1"] * 30,
        "Residue": list(full_sequence),
        "BepiPred-3.0 score": per_residue_scores,
    })
    raw_df.to_csv(tmp_path / "GP1_bepipred_raw.csv", index=False)

    safe = _safe_df([{"accession": "P1", "start": 1, "end": 30, "sequence": full_sequence, "bepipred_score": 0.5}])
    algpred = _algpred_df([[full_sequence, 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(),
        output_dir=tmp_path, input_stem="GP1", bcell_max_length=5,
    )

    bcell_row = meta[meta["block"] == "B-cell"].iloc[0]
    assert len(seq) == 5
    assert bcell_row["source_start"] == 11
    assert bcell_row["source_end"] == 15
    assert "trimmed_from_length=30" in bcell_row["source_score_note"]


def test_bcell_without_cached_raw_trims_centred_as_a_fallback(tmp_path):
    full_sequence = "A" * 10
    safe = _safe_df([{"accession": "P1", "start": 1, "end": 10, "sequence": full_sequence, "bepipred_score": 0.5}])
    algpred = _algpred_df([[full_sequence, 0.1, "Non-Allergen"]])

    # output_dir exists but without any cached '{input_stem}_{motor}_raw.csv'.
    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(),
        output_dir=tmp_path, input_stem="NOCACHE", bcell_max_length=4,
    )

    assert len(seq) == 4
    bcell_row = meta[meta["block"] == "B-cell"].iloc[0]
    # centred trim as the fallback: offset = (10-4)//2 = 3 -> positions 4-7 (1-indexed)
    assert bcell_row["source_start"] == 4
    assert bcell_row["source_end"] == 7


# --- Native flank padding on short B-cell candidates (Settings.CONSTRUCT_BCELL_FLANK_THRESHOLD) ---


def _write_bepipred_raw(tmp_path, input_stem, accession, full_sequence):
    """Write a minimal raw CSV (Accession/Residue/score) -- enough for
    '_load_native_residues'; the score itself does not matter in these padding tests."""
    raw_df = pd.DataFrame({
        "Accession": [accession] * len(full_sequence),
        "Residue": list(full_sequence),
        "BepiPred-3.0 score": [0.5] * len(full_sequence),
    })
    raw_df.to_csv(tmp_path / f"{input_stem}_bepipred_raw.csv", index=False)


def _mock_predict_allergenicity(allergen_seqs):
    def _fake(sequences, output_dir, filename_prefix=""):
        return pd.DataFrame({
            "sequence": sequences,
            "algpred_score": [0.9 if s in allergen_seqs else 0.1 for s in sequences],
            "algpred_verdict": ["Allergen" if s in allergen_seqs else "Non-Allergen" for s in sequences],
        })
    return _fake


def _mock_predict_nglycosylation(glyco_seqs):
    def _fake(sequences, output_dir, filename_prefix=""):
        rows = [s for s in sequences if s in glyco_seqs]
        return pd.DataFrame({
            "sequence": rows,
            "sequon_position": [1] * len(rows),
            "stackglyembed_verdict": ["Glycosylated"] * len(rows),
            "stackglyembed_score": [0.9] * len(rows),
        })
    return _fake


def test_short_bcell_candidate_is_extended_with_native_flanks(monkeypatch, tmp_path):
    # A protein of 20 aa; the short candidate occupies positions 9-12 (1-indexed, "SHRT").
    full_sequence = "AAAAAAAASHRTAAAAAAAA"
    assert len(full_sequence) == 20
    _write_bepipred_raw(tmp_path, "GP1", "P1", full_sequence)

    monkeypatch.setattr(construct_assembly_module, "predict_allergenicity", _mock_predict_allergenicity(set()))
    monkeypatch.setattr(construct_assembly_module, "predict_nglycosylation", _mock_predict_nglycosylation(set()))

    safe = _safe_df([{"accession": "P1", "start": 9, "end": 12, "sequence": "SHRT", "bepipred_score": 0.5}])
    algpred = _algpred_df([["SHRT", 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(),
        output_dir=tmp_path, input_stem="GP1", bcell_flank_threshold=15, bcell_flank_padding=3,
    )

    bcell_row = meta[meta["block"] == "B-cell"].iloc[0]
    assert seq == "AAASHRTAAA"  # 3 native aa of margin on each side
    assert bcell_row["source_start"] == 6
    assert bcell_row["source_end"] == 15
    assert "flanked_from_length=4" in bcell_row["source_score_note"]


def test_bcell_candidate_at_the_protein_edge_extends_inwards_only(monkeypatch, tmp_path):
    # The candidate already starts at position 1 -- there is nowhere to extend to the left.
    full_sequence = "SHRTAAAAAAAAAAAAAAAA"
    assert len(full_sequence) == 20
    _write_bepipred_raw(tmp_path, "GP1", "P1", full_sequence)

    monkeypatch.setattr(construct_assembly_module, "predict_allergenicity", _mock_predict_allergenicity(set()))
    monkeypatch.setattr(construct_assembly_module, "predict_nglycosylation", _mock_predict_nglycosylation(set()))

    safe = _safe_df([{"accession": "P1", "start": 1, "end": 4, "sequence": "SHRT", "bepipred_score": 0.5}])
    algpred = _algpred_df([["SHRT", 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(),
        output_dir=tmp_path, input_stem="GP1", bcell_flank_threshold=15, bcell_flank_padding=3,
    )

    bcell_row = meta[meta["block"] == "B-cell"].iloc[0]
    assert seq == "SHRTAAA"  # no margin on the left (already at position 1), 3 aa on the right
    assert bcell_row["source_start"] == 1
    assert bcell_row["source_end"] == 7


def test_bcell_padding_still_applies_if_the_extended_version_is_an_allergen_but_annotates_it(monkeypatch, tmp_path):
    full_sequence = "AAAAAAAASHRTAAAAAAAA"
    _write_bepipred_raw(tmp_path, "GP1", "P1", full_sequence)

    # The extended version "AAASHRTAAA" is allergenic according to the (mocked)
    # engine -- the padding is NO LONGER discarded for that, it is applied all the
    # same and the allergenicity verdict of the ALREADY extended version is
    # annotated in 'allergen' (the same treatment as glycosylation).
    monkeypatch.setattr(
        construct_assembly_module, "predict_allergenicity", _mock_predict_allergenicity({"AAASHRTAAA"})
    )
    monkeypatch.setattr(construct_assembly_module, "predict_nglycosylation", _mock_predict_nglycosylation(set()))

    safe = _safe_df([{"accession": "P1", "start": 9, "end": 12, "sequence": "SHRT", "bepipred_score": 0.5}])
    algpred = _algpred_df([["SHRT", 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(),
        output_dir=tmp_path, input_stem="GP1", bcell_flank_threshold=15, bcell_flank_padding=3,
    )

    bcell_row = meta[meta["block"] == "B-cell"].iloc[0]
    assert seq == "AAASHRTAAA"  # the padding is applied all the same
    assert bcell_row["source_start"] == 9 - 3
    assert bcell_row["source_end"] == 12 + 3
    assert "allergen=True" in bcell_row["source_score_note"]
    assert "flanked_from_length=4" in bcell_row["source_score_note"]


def test_already_long_bcell_candidate_is_not_extended(monkeypatch, tmp_path):
    full_sequence = "A" * 30
    _write_bepipred_raw(tmp_path, "GP1", "P1", full_sequence)

    calls = []
    monkeypatch.setattr(
        construct_assembly_module, "predict_allergenicity",
        lambda *a, **k: calls.append(1) or pd.DataFrame(columns=["sequence", "algpred_score", "algpred_verdict"]),
    )

    long_sequence = "A" * 16  # >= threshold (15), it should not trigger padding
    safe = _safe_df([{"accession": "P1", "start": 1, "end": 16, "sequence": long_sequence, "bepipred_score": 0.5}])
    algpred = _algpred_df([[long_sequence, 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(),
        output_dir=tmp_path, input_stem="GP1", bcell_flank_threshold=15, bcell_flank_padding=3,
    )

    assert seq == long_sequence
    assert not calls  # predict_allergenicity should never be invoked


# --- Self-tolerance recheck over the FINAL sequence (filter_self_tolerant) ------------


def test_final_bcell_candidate_with_human_homology_is_excluded(monkeypatch, tmp_path):
    """Phase 4 runs over the parent region (potentially longer than 20 aa), so a
    short, dangerous motif buried inside can pass its coverage filter undetected.
    '_select_bcell_candidates' must recheck the FINAL sequence (already
    trimmed/extended) and discard the one that really does turn out homologous to
    the human proteome at that scale."""
    monkeypatch.setattr(
        construct_assembly_module, "filter_self_tolerant",
        lambda df, sequence_col, **kwargs: df[df[sequence_col] != "DANGEROUS"],
    )

    safe = _safe_df([
        {"accession": "P1", "start": 1, "end": 9, "sequence": "DANGEROUS", "bepipred_score": 0.9},
        {"accession": "P1", "start": 20, "end": 28, "sequence": "HARMLESSAA", "bepipred_score": 0.5},
    ])
    algpred = _algpred_df([["DANGEROUS", 0.1, "Non-Allergen"], ["HARMLESSAA", 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(),
        output_dir=tmp_path, input_stem="GP1",
    )

    bcell_rows = meta[meta["block"] == "B-cell"]
    assert list(bcell_rows["sequence"]) == ["HARMLESSAA"]
    assert "DANGEROUS" not in seq


def test_bcell_all_candidates_with_human_homology_leaves_an_empty_block(monkeypatch, tmp_path):
    monkeypatch.setattr(
        construct_assembly_module, "filter_self_tolerant",
        lambda df, sequence_col, **kwargs: df.iloc[0:0],
    )

    safe = _safe_df([{"accession": "P1", "start": 1, "end": 9, "sequence": "DANGEROUS", "bepipred_score": 0.9}])
    algpred = _algpred_df([["DANGEROUS", 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(),
        output_dir=tmp_path, input_stem="GP1",
    )

    assert seq == ""
    assert meta.empty


# --- Coverage of the real conformational patch (Dt/Sn) inside the synthesized window -

def test_bcell_annotates_conformational_coverage_for_a_discotope_candidate(tmp_path):
    """DiscoTope-3.0 and ScanNet score conformational epitopes potentially
    discontinuous in linear sequence (Section 3.2 of the paper); collapsing them into
    a contiguous, synthesizable window is a deliberate design decision rather than a
    real biological property. This test fixes the contract of the transparency
    annotation: of the 10 real residues of the protein DiscoTope-3.0 scored above its
    production threshold (positions 1-10, score 0.95 >= Settings.DISCOTOPE_THRESHOLD
    = 0.90), only 6 (5-10) fall inside the window finally synthesized (5-14) --
    coverage = 6/10 = 60%."""
    full_sequence = "A" * 20
    per_residue_scores = [0.95] * 10 + [0.50] * 10  # only 1-10 above the 0.90 threshold

    raw_df = pd.DataFrame({
        "Accession": ["P1"] * 20,
        "Residue": list(full_sequence),
        "DiscoTope-3.0 calibrated score": per_residue_scores,
    })
    raw_df.to_csv(tmp_path / "GP1_discotope_raw.csv", index=False)

    candidate_sequence = full_sequence[4:14]  # positions 5-14 (1-indexed)
    safe = _safe_df([{
        "accession": "P1", "start": 5, "end": 14, "sequence": candidate_sequence,
        "discotope_score": 0.95, "origin": "Dt",
    }])
    algpred = _algpred_df([[candidate_sequence, 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(),
        # flank_threshold=1 (not 0: '0 or Settings...' would be falsy and fall back
        # to the default 15) disables flank padding for this 10 aa candidate, so as
        # to isolate the annotation under test.
        output_dir=tmp_path, input_stem="GP1", bcell_flank_threshold=1,
    )

    bcell_row = meta[meta["block"] == "B-cell"].iloc[0]
    assert seq == candidate_sequence
    assert "conformational_coverage_pct=60.0" in bcell_row["source_score_note"]


def test_bcell_candidate_without_structural_engine_annotates_no_coverage(tmp_path):
    """A candidate whose 'origin' is purely sequence-based (Bp/Ed) has no
    conformational patch to lose -- no coverage must be annotated, not even with a
    DiscoTope raw CSV present for ANOTHER region of the same accession."""
    full_sequence = "A" * 20
    raw_df = pd.DataFrame({
        "Accession": ["P1"] * 20,
        "Residue": list(full_sequence),
        "DiscoTope-3.0 calibrated score": [0.95] * 10 + [0.50] * 10,
    })
    raw_df.to_csv(tmp_path / "GP1_discotope_raw.csv", index=False)

    candidate_sequence = full_sequence[4:14]
    safe = _safe_df([{
        "accession": "P1", "start": 5, "end": 14, "sequence": candidate_sequence,
        "bepipred_score": 0.5, "origin": "Bp",
    }])
    algpred = _algpred_df([[candidate_sequence, 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(),
        output_dir=tmp_path, input_stem="GP1",
    )

    bcell_row = meta[meta["block"] == "B-cell"].iloc[0]
    assert "conformational_coverage_pct" not in bcell_row["source_score_note"]


def test_bcell_without_cached_structural_raw_neither_fails_nor_annotates(tmp_path):
    """If the candidate comes from DiscoTope/ScanNet ('origin' holding 'Dt'/'Sn')
    but there is no cached raw CSV for that accession (which should not happen in
    production, where Phase 2 always runs before Phase 7), the annotation is skipped
    rather than failing -- the same principle of graceful degradation as
    '_best_subwindow' with its centred trim."""
    candidate_sequence = "A" * 10
    safe = _safe_df([{
        "accession": "P1", "start": 5, "end": 14, "sequence": candidate_sequence,
        "discotope_score": 0.95, "origin": "Dt",
    }])
    algpred = _algpred_df([[candidate_sequence, 0.1, "Non-Allergen"]])

    seq, meta = assemble_construct(
        safe, algpred, _stackgly_df([]), pd.DataFrame(), pd.DataFrame(),
        output_dir=tmp_path, input_stem="NOCACHE",
    )

    bcell_row = meta[meta["block"] == "B-cell"].iloc[0]
    assert "conformational_coverage_pct" not in bcell_row["source_score_note"]


# --- Cross-class deduplication (B-cell -> HTL -> CTL) ----------------------------------


def test_htl_overlapping_bcell_is_excluded_and_the_next_best_comes_in():
    """Reproduces the real pattern found in the validation panel (5O14, 9BJG and
    9BJH, for instance): an HTL candidate that overlaps exactly the B-cell block
    already selected must be excluded even though it scores better than the rest --
    and the next best NON-overlapping HTL candidate must take its place (rather than
    leaving the class with fewer than top_n blocks)."""
    safe = _safe_df([{"accession": "A", "start": 20, "end": 34, "sequence": "B" * 15, "bepipred_score": 0.9}])
    algpred = _algpred_df([["B" * 15, 0.1, "Non-Allergen"]])
    htl = pd.DataFrame([
        # It overlaps the B-cell block (20-34) and scores BETTER (a higher n_prom) --
        # without cross-class dedup, this would be the one selected.
        _htl_ctl_row("A", "OVERLAP", "OVLCORE", 20, 34, n_prom=10, min_rank=0.1),
        # It does not overlap and scores worse -- it must be the one selected once the previous is excluded.
        _htl_ctl_row("A", "NOOVERLAP", "NOVCORE", 50, 64, n_prom=3, min_rank=0.8),
    ])

    seq, meta = assemble_construct(safe, algpred, _stackgly_df([]), htl, pd.DataFrame(), top_n_per_class=1)

    htl_rows = meta[meta["block"] == "HTL"]
    assert len(htl_rows) == 1
    assert htl_rows.iloc[0]["sequence"] == "NOOVERLAP"


def test_ctl_overlapping_bcell_or_htl_is_excluded():
    """The same mechanism as the previous test, for CTL against the B-cell AND HTL
    blocks already selected (the assembly order B-cell -> HTL -> CTL)."""
    safe = _safe_df([{"accession": "A", "start": 1, "end": 10, "sequence": "B" * 10, "bepipred_score": 0.9}])
    algpred = _algpred_df([["B" * 10, 0.1, "Non-Allergen"]])
    htl = pd.DataFrame([_htl_ctl_row("A", "W1", "HTLCORE", 20, 34, n_prom=5, min_rank=0.5)])
    ctl = pd.DataFrame([
        # It overlaps the B-cell block.
        _htl_ctl_row("A", "OVERLAP_BCELL", "OVBCORE", 1, 10, n_prom=10, min_rank=0.1, netcleave_match=True, netcleave_score=0.9),
        # It overlaps the HTL block.
        _htl_ctl_row("A", "OVERLAP_HTL", "OVHCORE", 25, 34, n_prom=9, min_rank=0.2, netcleave_match=True, netcleave_score=0.9),
        # It overlaps neither of the two.
        _htl_ctl_row("A", "CLEAN", "CLNCORE", 50, 59, n_prom=2, min_rank=0.9, netcleave_match=False, netcleave_score=0.1),
    ])

    seq, meta = assemble_construct(safe, algpred, _stackgly_df([]), htl, ctl, top_n_per_class=1)

    ctl_rows = meta[meta["block"] == "CTL"]
    assert len(ctl_rows) == 1
    assert ctl_rows.iloc[0]["sequence"] == "CLEAN"


def test_htl_without_overlap_is_unaffected():
    """The base case: if no HTL candidate overlaps the B-cell block, the selection is
    unchanged with respect to the behaviour before cross-class deduplication."""
    safe = _safe_df([{"accession": "A", "start": 1, "end": 10, "sequence": "B" * 10, "bepipred_score": 0.9}])
    algpred = _algpred_df([["B" * 10, 0.1, "Non-Allergen"]])
    htl = pd.DataFrame([_htl_ctl_row("A", "W1", "HTLCORE", 20, 34, n_prom=5, min_rank=0.5)])

    seq, meta = assemble_construct(safe, algpred, _stackgly_df([]), htl, pd.DataFrame())

    assert meta[meta["block"] == "HTL"].iloc[0]["sequence"] == "W1"


def test_an_overlap_on_another_accession_does_not_exclude():
    """Cross-class overlap applies only within the SAME accession -- an HTL
    candidate in a different accession with the same range of positions must not be
    excluded."""
    safe = _safe_df([{"accession": "A", "start": 20, "end": 34, "sequence": "B" * 15, "bepipred_score": 0.9}])
    algpred = _algpred_df([["B" * 15, 0.1, "Non-Allergen"]])
    htl = pd.DataFrame([_htl_ctl_row("OTHER_ACCESSION", "W1", "HTLCORE", 20, 34, n_prom=5, min_rank=0.5)])

    seq, meta = assemble_construct(safe, algpred, _stackgly_df([]), htl, pd.DataFrame())

    assert meta[meta["block"] == "HTL"].iloc[0]["sequence"] == "W1"
