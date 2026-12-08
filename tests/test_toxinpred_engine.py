"""Tests of Phase 8a (src/engines/toxinpred_engine.py): the workaround for the
batch-size-of-1 bug (the NORMAL route in Phase 8, which evaluates a single construct
per run) and propagation of subprocess errors. The same criterion as
``test_algpred_engine.py``: it mocks ``subprocess.run`` instead of invoking the real venv.
"""

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from src.config.settings import Settings
from src.engines.toxinpred_engine import predict_toxicity
from src.utils.exceptions import EngineExecutionError


@pytest.fixture(autouse=True)
def _fake_binary(monkeypatch, tmp_path):
    fake_bin_dir = tmp_path / "fake_venv" / "bin"
    fake_bin_dir.mkdir(parents=True)
    (fake_bin_dir / "python").write_text("fake")
    (fake_bin_dir / Settings.TOXINPRED2_BINARY_NAME).write_text("fake")

    monkeypatch.setattr(Settings, "TOXINPRED2_PYTHON_BIN", str(fake_bin_dir / "python"))


def _mock_run_writing(raw_csv_rows):
    def _fake_run(cmd, **kwargs):
        out_path = cmd[cmd.index("-o") + 1]
        pd.DataFrame(raw_csv_rows).to_csv(out_path, index=False)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return _fake_run


def test_sequences_vacio_no_invoca_subprocess(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(1))

    result = predict_toxicity([], tmp_path)

    assert result.empty
    assert called == []


def test_single_sequence_batch_duplicates_and_drops_the_extra_row(monkeypatch, tmp_path):
    # A bug verified empirically: the ONNX model expects rank 2, and with batch=1
    # the feature pipeline produces rank 1 and blows up -- the workaround: duplicate.
    rows = [
        {"Sequence": "SOLA", "ML_Score": 0.24, "Prediction": "Non-Toxin"},
        {"Sequence": "SOLA", "ML_Score": 0.24, "Prediction": "Non-Toxin"},
    ]
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    result = predict_toxicity(["SOLA"], tmp_path)

    assert len(result) == 1
    assert result.iloc[0]["sequence"] == "SOLA"
    assert result.iloc[0]["toxinpred_verdict"] == "Non-Toxin"


def test_a_normal_batch_does_not_duplicate_sequences(monkeypatch, tmp_path):
    rows = [
        {"Sequence": "AAAA", "ML_Score": 0.1, "Prediction": "Non-Toxin"},
        {"Sequence": "BBBB", "ML_Score": 0.9, "Prediction": "Toxin"},
    ]
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    result = predict_toxicity(["AAAA", "BBBB"], tmp_path, filename_prefix="x_")

    assert len(result) == 2
    assert (tmp_path / "x_toxinpred_raw.csv").is_file()


def test_a_nonzero_exit_code_propagates_engine_execution_error(monkeypatch, tmp_path):
    def _fake_run(cmd, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=cmd, stderr="boom")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(EngineExecutionError, match="exit code 1"):
        predict_toxicity(["AAAA", "BBBB"], tmp_path)


def test_a_relative_output_dir_resolves_to_an_absolute_path(monkeypatch, tmp_path):
    # A real regression (see the same test in test_algpred_engine.py):
    # ToxinPred2's subprocess runs with 'cwd=tmp' (the batch's temporary
    # directory), so a relative 'output_dir' would resolve against THAT directory
    # rather than pipeline.py's, were it not resolved to absolute first.
    monkeypatch.chdir(tmp_path)
    rows = [{"Sequence": "AAAA", "ML_Score": 0.1, "Prediction": "Non-Toxin"},
            {"Sequence": "BBBB", "ML_Score": 0.9, "Prediction": "Toxin"}]
    captured = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        out_path = cmd[cmd.index("-o") + 1]
        pd.DataFrame(rows).to_csv(out_path, index=False)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    predict_toxicity(["AAAA", "BBBB"], Path("relative_out_dir"))

    out_arg = captured["cmd"][captured["cmd"].index("-o") + 1]
    assert Path(out_arg).is_absolute()


def test_a_missing_binary_raises_an_actionable_error(tmp_path, monkeypatch):
    monkeypatch.setattr(Settings, "TOXINPRED2_PYTHON_BIN", str(tmp_path / "no_existe"))

    with pytest.raises(EngineExecutionError, match="Python interpreter of the"):
        predict_toxicity(["AAAA"], tmp_path)


def _mock_run_capturing(raw_csv_rows, captured):
    def _fake_run(cmd, **kwargs):
        captured.append(cmd)
        out_path = cmd[cmd.index("-o") + 1]
        pd.DataFrame(raw_csv_rows).to_csv(out_path, index=False)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return _fake_run


def test_model_2_invokes_the_shim_and_exposes_the_evidence_columns(monkeypatch, tmp_path):
    # The hybrid mode is invoked not through the venv's executable but through the
    # interpreter against the shim, which fixes upstream's NameError.
    rows = [
        {"Subject": "candidate_0", "ML Score": 0.609, "MERCI Score": 0, "BLAST Score": 0.0,
         "Hybrid Score": 0.609, "Prediction": "Toxin"},
        {"Subject": "candidate_1", "ML Score": 0.567, "MERCI Score": 0, "BLAST Score": 0.0,
         "Hybrid Score": 0.567, "Prediction": "Non-Toxin"},
    ]
    captured = []
    monkeypatch.setattr(subprocess, "run", _mock_run_capturing(rows, captured))

    result = predict_toxicity(["AAAA", "BBBB"], tmp_path, model=2)

    assert captured[0][1].endswith("toxinpred2_hybrid_shim.py")
    assert captured[0][-2:] == ["-m", "2"]
    assert list(result.columns) == [
        "sequence", "toxinpred_score", "toxinpred_verdict",
        "toxinpred_ml_score", "toxinpred_merci_score", "toxinpred_blast_score",
    ]
    # In model 2 the score exposed is the Hybrid Score, not the ML one.
    assert result.iloc[0]["toxinpred_score"] == 0.609
    assert result.iloc[0]["sequence"] == "AAAA"
    assert result.iloc[1]["toxinpred_verdict"] == "Non-Toxin"


def test_model_2_with_a_single_sequence_duplicates_and_drops(monkeypatch, tmp_path):
    rows = [
        {"Subject": "candidate_0", "ML Score": 0.824, "MERCI Score": 0, "BLAST Score": 0.0,
         "Hybrid Score": 0.824, "Prediction": "Toxin"},
        {"Subject": "candidate_1", "ML Score": 0.824, "MERCI Score": 0, "BLAST Score": 0.0,
         "Hybrid Score": 0.824, "Prediction": "Toxin"},
    ]
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    result = predict_toxicity(["SOLA"], tmp_path, model=2)

    assert len(result) == 1
    assert result.iloc[0]["sequence"] == "SOLA"
    assert result.iloc[0]["toxinpred_ml_score"] == 0.824


def test_model_2_rejects_misaligned_identifiers(monkeypatch, tmp_path):
    # A mismatch of order would assign one sequence's verdict to another: it has to
    # fail rather than map by position blindly.
    rows = [
        {"Subject": "candidate_1", "ML Score": 0.1, "MERCI Score": 0, "BLAST Score": 0.0,
         "Hybrid Score": 0.1, "Prediction": "Non-Toxin"},
        {"Subject": "candidate_0", "ML Score": 0.9, "MERCI Score": 0, "BLAST Score": 0.0,
         "Hybrid Score": 0.9, "Prediction": "Toxin"},
    ]
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    with pytest.raises(EngineExecutionError, match="do not match the ones sent"):
        predict_toxicity(["AAAA", "BBBB"], tmp_path, model=2)


def test_an_unsupported_model_fails_before_invoking_anything(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(1))

    with pytest.raises(EngineExecutionError, match="Unsupported ToxinPred2 model"):
        predict_toxicity(["AAAA"], tmp_path, model=3)

    assert called == []
