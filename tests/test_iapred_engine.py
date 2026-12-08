"""Tests of Phase 8b (src/engines/iapred_engine.py): validation of the output format
and propagation of subprocess errors. It mocks ``subprocess.run`` (the same criterion
as ``test_algpred_engine.py``): IApred itself does not have the batch-of-1 bug
AlgPred2/ToxinPred2 do, so there is no need to test that case here.
"""

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from src.config.settings import Settings
from src.engines.iapred_engine import predict_intrinsic_antigenicity
from src.utils.exceptions import EngineExecutionError


@pytest.fixture(autouse=True)
def _fake_binary(monkeypatch, tmp_path):
    home = tmp_path / "IApred"
    (home / "models").mkdir(parents=True)
    (home / Settings.IAPRED_SCRIPT_NAME).write_text("fake")

    monkeypatch.setattr(Settings, "IAPRED_PYTHON_BIN", __file__)
    monkeypatch.setattr(Settings, "IAPRED_HOME", str(home))


def _mock_run_writing(raw_csv_rows):
    def _fake_run(cmd, **kwargs):
        out_path = cmd[3]  # [python, script, fasta, output_csv, "-v"]
        pd.DataFrame(raw_csv_rows).to_csv(out_path, index=False)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return _fake_run


def test_sequences_vacio_no_invoca_subprocess(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(1))

    result = predict_intrinsic_antigenicity([], tmp_path)

    assert result.empty
    assert called == []


def test_a_sequence_under_20aa_does_not_break_and_returns_nan_not_a_string(monkeypatch, tmp_path):
    # A real bug verified empirically (IApred.py, line about 116): for sequences
    # of FEWER than 20 aa, IApred writes the literal text 'Sequence too short' in
    # the score column (rather than a number) and 'N/A' in the category column
    # (which pandas already reads as NaN, an NA token by default). Without the
    # coercion, a consumer that assumes 'iapred_score' is always numeric
    # (print_iapred_report formats with ':.4f') blows up with TypeError.
    rows = [
        {"Header": "candidate_0", "Sequence_Length": 3, "Intrinsic_Antigenicity_Score": "Sequence too short", "Antigenicity_Category": "N/A"},
    ]
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    result = predict_intrinsic_antigenicity(["ACD"], tmp_path)

    assert pd.isna(result.iloc[0]["iapred_score"])
    assert pd.api.types.is_float_dtype(result["iapred_score"])  # it never leaves a string mixed into the column
    assert result.iloc[0]["iapred_category"] == "Not evaluated (sequence < 20 aa)"


def test_a_mixed_batch_of_short_and_normal_sequences(monkeypatch, tmp_path):
    rows = [
        {"Header": "candidate_0", "Sequence_Length": 3, "Intrinsic_Antigenicity_Score": "Sequence too short", "Antigenicity_Category": "N/A"},
        {"Header": "candidate_1", "Sequence_Length": 30, "Intrinsic_Antigenicity_Score": -1.02, "Antigenicity_Category": "Low"},
    ]
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    result = predict_intrinsic_antigenicity(["ACD", "M" * 30], tmp_path)

    assert pd.isna(result.iloc[0]["iapred_score"])
    assert result.iloc[1]["iapred_score"] == pytest.approx(-1.02)
    assert result.iloc[1]["iapred_category"] == "Low"


def test_batch_normal(monkeypatch, tmp_path):
    rows = [
        {"Header": "candidate_0", "Sequence_Length": 4, "Intrinsic_Antigenicity_Score": 0.12, "Antigenicity_Category": "Moderate"},
    ]
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    result = predict_intrinsic_antigenicity(["AAAA"], tmp_path, filename_prefix="x_")

    assert len(result) == 1
    assert result.iloc[0]["sequence"] == "AAAA"
    assert result.iloc[0]["iapred_score"] == 0.12
    assert result.iloc[0]["iapred_category"] == "Moderate"
    assert (tmp_path / "x_iapred_raw.csv").is_file()


def test_a_row_count_mismatch_raises_error(monkeypatch, tmp_path):
    rows = [
        {"Header": "candidate_0", "Sequence_Length": 4, "Intrinsic_Antigenicity_Score": 0.12, "Antigenicity_Category": "Moderate"},
    ]
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    with pytest.raises(EngineExecutionError, match="2 were expected"):
        predict_intrinsic_antigenicity(["AAAA", "BBBB"], tmp_path)


def test_csv_without_the_expected_columns_raises_error(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", _mock_run_writing([{"odd_column": 1}]))

    with pytest.raises(EngineExecutionError, match="CSV format of"):
        predict_intrinsic_antigenicity(["AAAA"], tmp_path)


def test_a_nonzero_exit_code_propagates_engine_execution_error(monkeypatch, tmp_path):
    def _fake_run(cmd, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=cmd, stderr="boom")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(EngineExecutionError, match="exit code 1"):
        predict_intrinsic_antigenicity(["AAAA"], tmp_path)


def test_a_relative_output_dir_resolves_to_an_absolute_path(monkeypatch, tmp_path):
    # A real regression (see the same test in test_algpred_engine.py): IApred's
    # subprocess runs with 'cwd=Settings.IAPRED_HOME', so a relative 'output_dir'
    # would resolve against THAT directory rather than pipeline.py's, were it not
    # resolved to absolute first.
    monkeypatch.chdir(tmp_path)
    rows = [{"Header": "candidate_0", "Sequence_Length": 4, "Intrinsic_Antigenicity_Score": 0.5, "Antigenicity_Category": "Low"}]
    captured = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        out_path = cmd[3]  # [python, script, fasta, output_csv, "-v"]
        pd.DataFrame(rows).to_csv(out_path, index=False)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    predict_intrinsic_antigenicity(["AAAA"], Path("relative_out_dir"))

    out_arg = captured["cmd"][3]
    assert Path(out_arg).is_absolute()


def test_a_missing_models_folder_raises_an_actionable_error(monkeypatch, tmp_path):
    home = tmp_path / "IApred_sin_models"
    home.mkdir()
    (home / Settings.IAPRED_SCRIPT_NAME).write_text("fake")
    monkeypatch.setattr(Settings, "IAPRED_HOME", str(home))

    with pytest.raises(EngineExecutionError, match="models"):
        predict_intrinsic_antigenicity(["AAAA"], tmp_path)


def test_print_report_does_not_blow_up_on_a_nan_score():
    # A direct regression of the bug: before the coercion to NaN, this call blew
    # up with TypeError (f"{'Sequence too short':.4f}" is not valid).
    from src.engines.iapred_engine import print_iapred_report

    df = pd.DataFrame([
        {"sequence": "ACD", "iapred_score": float("nan"), "iapred_category": "Not evaluated (sequence < 20 aa)"},
    ])
    print_iapred_report(df)  # it must not raise any exception
