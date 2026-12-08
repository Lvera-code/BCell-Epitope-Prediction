"""Tests of Phase 3b (src/engines/tmbed_engine.py): parsing the three-lines-per-protein
format of 'tmbed predict --out-format 1', collapsing classes (including 'i',
intracellular) into topological risk regions, annotating overlap against the annotated
union (which NO LONGER excludes rows, see the module docstring)
-- including the validation cases PSMD7 (the negative control, a 100% cytoplasmic
protein, which must end up flagged yet still present) and THBS2 (the positive control,
secreted, which must end up unflagged) --, and propagation of subprocess errors.
"""

import subprocess

import pandas as pd
import pytest

from src.config.settings import Settings
from src.engines.tmbed_engine import annotate_overlapping_regions, predict_tm_signal_regions
from src.utils.exceptions import EngineExecutionError


@pytest.fixture(autouse=True)
def _fake_binary(monkeypatch, tmp_path):
    fake_bin_dir = tmp_path / "fake_venv" / "bin"
    fake_bin_dir.mkdir(parents=True)
    (fake_bin_dir / "python").write_text("fake")
    (fake_bin_dir / Settings.TMBED_BINARY_NAME).write_text("fake")

    model_dir = tmp_path / "tmbed_models" / "t5"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}")

    monkeypatch.setattr(Settings, "TMBED_PYTHON_BIN", str(fake_bin_dir / "python"))
    monkeypatch.setattr(Settings, "TMBED_MODEL_DIR", str(model_dir))


def _mock_run_writing(records):
    """records: a list of (header, sequence, classes) tuples."""

    def _fake_run(cmd, **kwargs):
        pred_path = cmd[cmd.index("--predictions") + 1]
        with open(pred_path, "w") as f:
            for header, sequence, classes in records:
                f.write(f">{header}\n{sequence}\n{classes}\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return _fake_run


def test_sequences_vacio_no_invoca_subprocess(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(1))

    result = predict_tm_signal_regions({}, tmp_path)

    assert result.empty
    assert called == []


def test_with_no_region_at_all_it_returns_an_empty_dataframe(monkeypatch, tmp_path):
    # A protein entirely 'o' (non-membrane, outside): nothing to mask.
    monkeypatch.setattr(subprocess, "run", _mock_run_writing([("acc1", "MKTAY", "ooooo")]))

    result = predict_tm_signal_regions({"acc1": "MKTAY"}, tmp_path)

    assert result.empty


def test_consecutive_residues_of_the_same_class_collapse_into_one_region(monkeypatch, tmp_path):
    # 'S' (signal) at 1-3, 'i' (intracellular) at 4-5, 'H' (TM helix) at 6-9.
    monkeypatch.setattr(subprocess, "run", _mock_run_writing([("acc1", "MKTAYIAKQ", "SSSiiHHHH")]))

    result = predict_tm_signal_regions({"acc1": "MKTAYIAKQ"}, tmp_path)

    rows = {(r.accession, r.start, r.end, r.type) for r in result.itertuples(index=False)}
    assert rows == {
        ("acc1", 1, 3, "signal_peptide"),
        ("acc1", 4, 5, "intracellular"),
        ("acc1", 6, 9, "TM_alpha_helix"),
    }


def test_multiple_accessions_are_reported_separately(monkeypatch, tmp_path):
    monkeypatch.setattr(
        subprocess,
        "run",
        _mock_run_writing([("acc1", "MKTAY", "BBBBB"), ("acc2", "IAKQR", "ooooo")]),
    )

    result = predict_tm_signal_regions({"acc1": "MKTAY", "acc2": "IAKQR"}, tmp_path)

    assert set(result["accession"]) == {"acc1"}
    assert result.iloc[0]["type"] == "TM_beta_strand"


def test_region_minima_descarta_regiones_cortas(monkeypatch, tmp_path):
    monkeypatch.setattr(Settings, "TMBED_MIN_REGION_LENGTH", 5)
    # An 'H' region of only 3 residues (< 5): it is discarded.
    monkeypatch.setattr(subprocess, "run", _mock_run_writing([("acc1", "MKTAYIAKQ", "iiHHHiiii")]))

    result = predict_tm_signal_regions({"acc1": "MKTAYIAKQ"}, tmp_path)

    assert result.empty


def test_intracellular_psmd7_with_no_tm_or_signal_is_flagged_but_not_excluded(monkeypatch, tmp_path):
    # The negative control (a 26S proteasome subunit, see outputs/PSMD7_P51665_AF_tmbed_raw.pred):
    # no signal peptide, no TM, class 'i' end to end -- 100% cytoplasmic.
    sequence = "MPELAVQKVVVHPLVLLSVVDHFNRIGKVGN"
    classes = "i" * len(sequence)
    monkeypatch.setattr(subprocess, "run", _mock_run_writing([("PSMD7_P51665_AF", sequence, classes)]))

    regions = predict_tm_signal_regions({"PSMD7_P51665_AF": sequence}, tmp_path)

    assert list(regions.itertuples(index=False)) == [
        ("PSMD7_P51665_AF", 1, len(sequence), "intracellular"),
    ]

    # A candidate region (BepiPred+ScanNet, say) falling inside that protein: it is flagged, not discarded.
    union_df = pd.DataFrame({
        "accession": ["PSMD7_P51665_AF"],
        "start": [5],
        "end": [20],
        "sequence": [sequence[4:20]],
    })
    annotated, overlap = annotate_overlapping_regions(union_df, regions)

    assert len(annotated) == 1
    assert list(annotated["tmbed_masked"]) == [True]
    assert list(annotated["tmbed_mask_type"]) == ["intracellular"]
    assert list(overlap["type"]) == ["intracellular"]


def test_secreted_thbs2_passes_unflagged(monkeypatch, tmp_path):
    # The positive control (thrombospondin-2, secreted, see outputs/THBS2_P35442_AF_tmbed_raw.pred):
    # an N-terminal signal peptide (1-18) followed by class 'o' (extracellular) for the rest -- no TM.
    sequence = "MVWRLVLLALWVWPSTQAGHQDKDTTFDLFSISNINRKTIGAKQFRGPDPGVPAYRFVRFDYIPPVNADD"
    classes = "S" * 18 + "o" * (len(sequence) - 18)
    monkeypatch.setattr(subprocess, "run", _mock_run_writing([("THBS2_P35442_AF", sequence, classes)]))

    regions = predict_tm_signal_regions({"THBS2_P35442_AF": sequence}, tmp_path)

    assert set(regions["type"]) == {"signal_peptide"}

    # A candidate region in the mature protein (outside the signal peptide): it must not be flagged.
    union_df = pd.DataFrame({
        "accession": ["THBS2_P35442_AF"],
        "start": [30],
        "end": [50],
        "sequence": [sequence[29:50]],
    })
    annotated, overlap = annotate_overlapping_regions(union_df, regions)

    assert len(annotated) == 1
    assert list(annotated["tmbed_masked"]) == [False]
    assert overlap.empty


def test_sequence_prediction_mismatch_raises_error(monkeypatch, tmp_path):
    def _fake_run(cmd, **kwargs):
        pred_path = cmd[cmd.index("--predictions") + 1]
        with open(pred_path, "w") as f:
            f.write(">acc1\nMKTAY\nSSS\n")  # 5 residues, 3 class letters
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(EngineExecutionError, match="Sequence/prediction mismatch"):
        predict_tm_signal_regions({"acc1": "MKTAY"}, tmp_path)


def test_a_nonzero_exit_code_propagates_engine_execution_error(monkeypatch, tmp_path):
    def _fake_run(cmd, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=cmd, stderr="boom")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(EngineExecutionError, match="exit code 1"):
        predict_tm_signal_regions({"acc1": "MKTAY"}, tmp_path)


def test_missing_weights_raise_an_actionable_error(monkeypatch, tmp_path):
    empty_model_dir = tmp_path / "sin_pesos"
    empty_model_dir.mkdir()
    monkeypatch.setattr(Settings, "TMBED_MODEL_DIR", str(empty_model_dir))

    with pytest.raises(EngineExecutionError, match="config.json"):
        predict_tm_signal_regions({"acc1": "MKTAY"}, tmp_path)


def test_annotate_overlapping_regions_flags_only_overlapping_rows():
    union_df = pd.DataFrame({
        "accession": ["acc1", "acc1", "acc2"],
        "start": [1, 20, 5],
        "end": [9, 28, 13],
        "sequence": ["AAAAAAAAA", "BBBBBBBBB", "CCCCCCCCC"],
    })
    regions_df = pd.DataFrame({
        "accession": ["acc1"],
        "start": [5],
        "end": [15],
        "type": ["TM_alpha_helix"],
    })

    annotated, overlap = annotate_overlapping_regions(union_df, regions_df)

    assert len(overlap) == 1
    assert list(overlap["accession"]) == ["acc1"]
    assert list(overlap["start"]) == [1]
    assert list(overlap["type"]) == ["TM_alpha_helix"]
    # no row is lost: all three are still present, in the same order
    assert list(annotated["accession"]) == ["acc1", "acc1", "acc2"]
    assert list(annotated["start"]) == [1, 20, 5]
    assert list(annotated["tmbed_masked"]) == [True, False, False]
    assert annotated["tmbed_mask_type"].tolist()[0] == "TM_alpha_helix"
    assert pd.isna(annotated["tmbed_mask_type"].tolist()[1])


def test_annotate_overlapping_regions_with_no_regions_flags_nothing():
    union_df = pd.DataFrame({"accession": ["acc1"], "start": [1], "end": [9], "sequence": ["AAAAAAAAA"]})

    annotated, overlap = annotate_overlapping_regions(union_df, pd.DataFrame(columns=["accession", "start", "end", "type"]))

    assert overlap.empty
    assert list(annotated["tmbed_masked"]) == [False]
    assert len(annotated) == 1
