"""A light integration test of the three input routes (pipeline.py), with mocked engines.

It verifies that `_resolve_active_engines_and_inputs` + `phase_2_antigenicity` +
`phase_3_mapping_and_union` invoke exactly the subset of engines expected per route, and
that the rest of the flow (epitope extraction, the annotated union) composes without
errors with those mocked engines. No real external binary
(BepiPred/EpiDope/DiscoTope-3.0/ScanNet) is run: each engine class's `run` method is
monkeypatched.
"""

import pathlib

import pandas as pd
import pytest

from pipeline import (
    _cached_raw_scores,
    _cached_structural_raw_scores,
    _resolve_active_engines_and_inputs,
    phase_2_antigenicity,
    phase_3_mapping_and_union,
)
from src.engines.bepipred_engine import BepiPredEngine
from src.engines.discotope_engine import DiscoTopeEngine
from src.engines.discotope_engine import SCORE_COLUMN as DISCOTOPE_SCORE_COLUMN
from src.engines.epidope_engine import EpidopeEngine
from src.engines.scannet_engine import ScanNetEngine

FASTA_CONTENT = ">ACC1 test protein\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNL\n"

PDB_CONTENT = (
    "HEADER    TEST\n"
    "ATOM      1  N   MET A   1      11.104  13.207   2.100  1.00 20.00           N\n"
    "ATOM      2  CA  MET A   1      12.560  13.207   2.100  1.00 20.00           C\n"
    "ATOM      3  C   MET A   1      13.100  14.600   2.100  1.00 20.00           C\n"
    "ATOM      4  N   ALA A   2      14.500  14.700   2.100  1.00 20.00           N\n"
    "ATOM      5  CA  ALA A   2      15.000  15.700   2.100  1.00 20.00           C\n"
    "ATOM      6  C   ALA A   2      15.500  16.700   2.100  1.00 20.00           C\n"
    "ATOM      7  N   GLY A   3      18.500  18.700   2.100  1.00 20.00           N\n"
    "ATOM      8  CA  GLY A   3      19.000  19.700   2.100  1.00 20.00           C\n"
    "ATOM      9  C   GLY A   3      19.500  20.700   2.100  1.00 20.00           C\n"
    "END\n"
)

# It holds 'ZZZ', a residue code the CCD does not recognize (not mappable ->
# 'X' in Phase 1.5), to exercise Route 3's non-fatal gate.
PDB_CONTENT_UNMAPPABLE = (
    "HEADER    TEST\n"
    "ATOM      1  N   MET A   1      11.104  13.207   2.100  1.00 20.00           N\n"
    "ATOM      2  CA  MET A   1      12.560  13.207   2.100  1.00 20.00           C\n"
    "ATOM      3  C   MET A   1      13.100  14.600   2.100  1.00 20.00           C\n"
    "ATOM      4  N   ZZZ A   2      14.500  14.700   2.100  1.00 20.00           N\n"
    "ATOM      5  CA  ZZZ A   2      15.000  15.700   2.100  1.00 20.00           C\n"
    "ATOM      6  C   ZZZ A   2      15.500  16.700   2.100  1.00 20.00           C\n"
    "ATOM      7  N   GLY A   3      18.500  18.700   2.100  1.00 20.00           N\n"
    "ATOM      8  CA  GLY A   3      19.000  19.700   2.100  1.00 20.00           C\n"
    "ATOM      9  C   GLY A   3      19.500  20.700   2.100  1.00 20.00           C\n"
    "END\n"
)


def _fake_run_fasta(accession_col, residue_col, score_col, n=20):
    def _run(self, items, output_dir=None):
        results = []
        for item in items:
            # The same criterion as real BepiPred/EpiDope: the accession comes
            # from the header of the FASTA it was passed rather than from a
            # fixed value (in Route 3 the derived FASTA's header is
            # structure_record.accession, not Route 1's accession).
            header = pathlib.Path(item).read_text().splitlines()[0]
            accession = header.lstrip(">").split()[0]
            results.append(pd.DataFrame({
                accession_col: [accession] * n,
                residue_col: ["M"] * n,
                score_col: [1.0] * n,
            }))
        return results
    return _run


def _fake_run_pdb(accession_col, residue_col, score_col, n=20):
    def _run(self, items, output_dir=None):
        return [
            pd.DataFrame({
                accession_col: [pathlib.Path(item).stem] * n,
                residue_col: ["M"] * n,
                score_col: [1.0] * n,
            })
            for item in items
        ]
    return _run


@pytest.fixture
def mock_all_engines(monkeypatch):
    monkeypatch.setattr(BepiPredEngine, "run", _fake_run_fasta("Accession", "Residue", "BepiPred-3.0 score"))
    monkeypatch.setattr(EpidopeEngine, "run", _fake_run_fasta("Accession", "Residue", "EpiDope score"))
    monkeypatch.setattr(DiscoTopeEngine, "run", _fake_run_pdb("Accession", "Residue", DISCOTOPE_SCORE_COLUMN))
    monkeypatch.setattr(ScanNetEngine, "run", _fake_run_pdb("Accession", "Residue", "ScanNet score"))


def test_route1_fasta_invokes_only_bepipred_and_epidope(tmp_path, mock_all_engines):
    fasta_path = tmp_path / "seq.fasta"
    fasta_path.write_text(FASTA_CONTENT)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    active_engines, clean_fasta, structure_record = _resolve_active_engines_and_inputs(
        fasta_path, output_dir, pdb_mode_override=None
    )
    assert active_engines == ["bepipred", "epidope"]
    assert structure_record is None
    assert clean_fasta is not None

    raw_dfs = phase_2_antigenicity(active_engines, fasta_path.stem, clean_fasta, structure_record, output_dir)
    assert set(raw_dfs.keys()) == {"bepipred", "epidope"}

    union_df = phase_3_mapping_and_union(raw_dfs, structure_record, 0.5, 9, 0.5, 9, output_dir, fasta_path.stem)
    assert not union_df.empty
    assert set(union_df["origin"]) == {"Bp+Ed"}


def test_route2_structure_only_invokes_structural_engines_only(tmp_path, mock_all_engines):
    pdb_path = tmp_path / "structure.pdb"
    pdb_path.write_text(PDB_CONTENT)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    active_engines, clean_fasta, structure_record = _resolve_active_engines_and_inputs(
        pdb_path, output_dir, pdb_mode_override="structure_only"
    )
    assert active_engines == ["discotope", "scannet"]
    assert clean_fasta is None
    assert structure_record is not None

    raw_dfs = phase_2_antigenicity(active_engines, pdb_path.stem, clean_fasta, structure_record, output_dir)
    assert set(raw_dfs.keys()) == {"discotope", "scannet"}
    # BepiPred/EpiDope are NEVER invoked on this route (see the mock: had they
    # been called, their key would appear in raw_dfs).
    assert "bepipred" not in raw_dfs
    assert "epidope" not in raw_dfs

    union_df = phase_3_mapping_and_union(raw_dfs, structure_record, 0.5, 9, 0.5, 9, output_dir, pdb_path.stem)
    assert not union_df.empty
    assert set(union_df["origin"]) == {"Dt+Sn"}
    assert "bepipred_score" not in union_df.columns
    assert "epidope_score" not in union_df.columns


def test_route3_structure_and_sequence_invokes_all_4_engines(tmp_path, mock_all_engines):
    pdb_path = tmp_path / "structure.pdb"
    pdb_path.write_text(PDB_CONTENT)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    active_engines, clean_fasta, structure_record = _resolve_active_engines_and_inputs(
        pdb_path, output_dir, pdb_mode_override="structure_and_sequence"
    )
    assert active_engines == ["bepipred", "epidope", "discotope", "scannet"]
    assert clean_fasta == structure_record.fasta_path

    raw_dfs = phase_2_antigenicity(active_engines, pdb_path.stem, clean_fasta, structure_record, output_dir)
    assert set(raw_dfs.keys()) == {"bepipred", "epidope", "discotope", "scannet"}

    union_df = phase_3_mapping_and_union(raw_dfs, structure_record, 0.5, 9, 0.5, 9, output_dir, pdb_path.stem)
    assert not union_df.empty
    # Phase 3 fuses the four engines' scores BEFORE thresholding (see
    # src.engines.score_fusion): every active engine always contributes to each
    # region's fused signal, not only those passing their own isolated threshold
    # -- there is no longer a special case of "all in agreement".
    assert set(union_df["origin"]) == {"Bp+Ed+Dt+Sn"}

    # The positions of the structural and sequence engines agree: both come from
    # the same sequence_lookup (StructureRecord.sequence), which in turn agrees
    # with position_mapping.fasta_position (see the ADR of consensus.py).
    assert len(structure_record.sequence) == len(structure_record.position_mapping)


def test_route3_with_an_unmappable_residue_excludes_bepipred_epidope(tmp_path, mock_all_engines, caplog):
    pdb_path = tmp_path / "structure_unmappable.pdb"
    pdb_path.write_text(PDB_CONTENT_UNMAPPABLE)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    active_engines, clean_fasta, structure_record = _resolve_active_engines_and_inputs(
        pdb_path, output_dir, pdb_mode_override="structure_and_sequence"
    )

    assert "X" in structure_record.sequence  # ZZZ could not be mapped
    assert active_engines == ["discotope", "scannet"]  # bepipred/epidope excluded
    assert clean_fasta is None
    assert any("non-canonical" in msg for msg in caplog.messages)

    raw_dfs = phase_2_antigenicity(active_engines, pdb_path.stem, clean_fasta, structure_record, output_dir)
    assert set(raw_dfs.keys()) == {"discotope", "scannet"}


def test_structural_engine_row_mismatch_is_logged(tmp_path, monkeypatch, caplog):
    # It reproduces a real case (a synthetic PDB with a non-mappable residue):
    # DiscoTope-3.0 silently discarded 1 of 3 residues (two output rows instead
    # of three). _cached_structural_raw_scores must detect that mismatch as soon
    # as it receives the raw scores, without depending on an epitope region
    # being extracted at all.
    pdb_path = tmp_path / "structure.pdb"
    pdb_path.write_text(PDB_CONTENT)  # 3 residues: M, A, G
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    _, _, structure_record = _resolve_active_engines_and_inputs(pdb_path, output_dir, pdb_mode_override="structure_only")
    assert len(structure_record.sequence) == 3

    def _short_run(self, items, output_dir=None):
        # It simulates the engine returning one row fewer than expected.
        return [pd.DataFrame({
            "Accession": ["whatever"] * 2,
            "Residue": ["M", "G"],
            DISCOTOPE_SCORE_COLUMN: [0.5, 0.5],
        })]

    monkeypatch.setattr(DiscoTopeEngine, "run", _short_run)

    df = _cached_structural_raw_scores(
        engine_name="DiscoTope-3.0",
        cache_path=output_dir / "raw.csv",
        raw_artifacts_dir=output_dir / "_raw",
        structure_record=structure_record,
        engine=DiscoTopeEngine(),
    )

    assert len(df) == 2
    assert any("possible" in msg.lower() and "misalignment" in msg.lower() for msg in caplog.messages) or any(
        "returned" in msg for msg in caplog.messages
    )


def test_cache_is_invalidated_when_the_input_content_changes(tmp_path, monkeypatch):
    # A real regression (a multi-chain PDB run first with the 'longest' strategy
    # -- which picks the antibody's Fab -- and then with 'explicit' -- which picks
    # the real antigen): the earlier cache (keyed on input_stem alone, without
    # looking at the real content of the FASTA/PDB) was reused silently even
    # though the real input had changed chain, mixing one chain's data with
    # results that claimed to be another's.
    call_count = {"n": 0}

    def _counting_run(self, items, output_dir=None):
        call_count["n"] += 1
        text = pathlib.Path(items[0]).read_text()
        return [pd.DataFrame({
            "Accession": ["acc"], "Residue": ["M"], "BepiPred-3.0 score": [float(len(text))],
        })]

    monkeypatch.setattr(BepiPredEngine, "run", _counting_run)

    fasta_v1 = tmp_path / "input.fasta"
    fasta_v1.write_text(">acc\nMKTAY\n")
    cache_path = tmp_path / "raw.csv"

    df1 = _cached_raw_scores("BepiPred-3.0", cache_path, tmp_path / "_raw", fasta_v1, BepiPredEngine())
    assert call_count["n"] == 1

    # The same cache_path, but the input's CONTENT changed (simulating a rerun
    # with a different chain or selection strategy under the same input_stem):
    # it must re-run, NOT serve the old cache.
    fasta_v1.write_text(">acc\nMKTAYIAKQRQISFVKSHFSRQ\n")
    df2 = _cached_raw_scores("BepiPred-3.0", cache_path, tmp_path / "_raw", fasta_v1, BepiPredEngine())

    assert call_count["n"] == 2
    assert df1["BepiPred-3.0 score"].iloc[0] != df2["BepiPred-3.0 score"].iloc[0]

    # Without a change of content, the third call MUST serve the cache.
    df3 = _cached_raw_scores("BepiPred-3.0", cache_path, tmp_path / "_raw", fasta_v1, BepiPredEngine())
    assert call_count["n"] == 2
    assert df3["BepiPred-3.0 score"].iloc[0] == df2["BepiPred-3.0 score"].iloc[0]
