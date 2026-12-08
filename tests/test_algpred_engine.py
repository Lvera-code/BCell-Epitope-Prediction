"""Tests of Phase 4b (src/engines/algpred_engine.py): the workaround for the
batch-size-of-1 bug, propagation of subprocess errors and validation of the output format.

``predict_allergenicity`` itself invokes a real binary (AlgPred2's dedicated venv), so
``subprocess.run`` is mocked here to write a synthetic raw CSV at the expected path
instead of invoking the real venv (the same criterion as ``test_blast_engine.py``: a
unit test does not depend on external binaries or installations). ``_resolve_binary``
is satisfied by pointing ``Settings.ALGPRED_PYTHON_BIN``/``ALGPRED_SCRIPT_PATH`` at
files that already exist in the repo (their content does not matter, only that
``Path.is_file()`` is true).

``Settings.ALGPRED_MODEL`` is 2 (hybrid) by default, so the synthetic rows of most of
these tests use model 2's output schema
(``Subject,ML Score,MERCI Score,BLAST Score,Hybrid Score,Prediction``, without a
``Sequence`` column -- the sequence is reconstructed by position). There are dedicated
tests for model 1's schema (``ID,Sequence,ML_Score,Prediction``) passing ``model=1``
explicitly.
"""

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from src.config.settings import Settings
from src.engines.algpred_engine import predict_allergenicity
from src.utils.exceptions import EngineExecutionError

_OUTPUT_COLUMNS = [
    "sequence", "algpred_score", "algpred_verdict",
    "algpred_ml_score", "algpred_merci_score", "algpred_blast_score",
]


@pytest.fixture(autouse=True)
def _fake_binary(monkeypatch):
    # Any real file will do: _resolve_binary only checks is_file().
    monkeypatch.setattr(Settings, "ALGPRED_PYTHON_BIN", __file__)
    monkeypatch.setattr(Settings, "ALGPRED_SCRIPT_PATH", __file__)


def _mock_run_writing(raw_csv_rows):
    """Build a replacement for ``subprocess.run`` that writes ``raw_csv_rows`` at the command's '-o' path."""

    def _fake_run(cmd, **kwargs):
        out_path = cmd[cmd.index("-o") + 1]
        pd.DataFrame(raw_csv_rows).to_csv(out_path, index=False)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return _fake_run


def _hybrid_rows(subjects, ml_scores, merci_scores, blast_scores, predictions):
    hybrid_scores = [ml + me + bl for ml, me, bl in zip(ml_scores, merci_scores, blast_scores)]
    return [
        {
            "Subject": s, "ML Score": ml, "MERCI Score": me, "BLAST Score": bl,
            "Hybrid Score": hy, "Prediction": p,
        }
        for s, ml, me, bl, hy, p in zip(subjects, ml_scores, merci_scores, blast_scores, hybrid_scores, predictions)
    ]


def test_sequences_vacio_no_invoca_subprocess(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(1))

    result = predict_allergenicity([], tmp_path)

    assert result.empty
    assert list(result.columns) == _OUTPUT_COLUMNS
    assert called == []


def test_a_normal_batch_does_not_duplicate_sequences(monkeypatch, tmp_path):
    rows = _hybrid_rows(
        subjects=["candidate_0", "candidate_1"],
        ml_scores=[0.1, 0.35], merci_scores=[0.0, 0.0], blast_scores=[0.0, 0.5],
        predictions=["Non-Allergen", "Allergen"],
    )
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    result = predict_allergenicity(["AAAA", "BBBB"], tmp_path, filename_prefix="x_")

    assert len(result) == 2
    assert result.iloc[0]["sequence"] == "AAAA"
    assert result.iloc[1]["sequence"] == "BBBB"
    assert result.iloc[1]["algpred_verdict"] == "Allergen"
    assert result.iloc[1]["algpred_score"] == pytest.approx(0.85)  # Hybrid Score = ML+MERCI+BLAST
    assert result.iloc[1]["algpred_blast_score"] == pytest.approx(0.5)
    assert (tmp_path / "x_algpred_raw.csv").is_file()


def test_single_sequence_batch_duplicates_and_drops_the_extra_row(monkeypatch, tmp_path):
    # AlgPred2 blows up with a batch of size 1 (see the module docstring): the
    # wrapper duplicates the sequence before invoking the binary. Here it is
    # verified that the final result has a single row rather than two, and that
    # the sequence (reconstructed by position, since the hybrid model carries no
    # 'Sequence') is still the right one.
    rows = _hybrid_rows(
        subjects=["candidate_0", "candidate_1"],
        ml_scores=[0.5, 0.5], merci_scores=[0.0, 0.0], blast_scores=[0.0, 0.0],
        predictions=["Allergen", "Allergen"],
    )
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    result = predict_allergenicity(["SOLA"], tmp_path)

    assert len(result) == 1
    assert result.iloc[0]["sequence"] == "SOLA"


def test_hybrid_model_exposes_the_evidence_breakdown(monkeypatch, tmp_path):
    # The real case that motivated the change of default (see the 6B5M
    # investigation): an "Allergen" candidate with real BLAST/MERCI evidence must
    # be told apart from one that is only so by the composition RF.
    rows = _hybrid_rows(
        subjects=["candidate_0", "candidate_1"],
        ml_scores=[0.371, 0.321], merci_scores=[0.0, 0.0], blast_scores=[0.0, 0.5],
        predictions=["Allergen", "Allergen"],
    )
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    result = predict_allergenicity(["NPDPNANPNVDPN", "GTHNGQIGNDPNRDILIASNWYFNHLKDKTL"], tmp_path)

    without_evidence = result.iloc[0]
    with_evidence = result.iloc[1]
    assert without_evidence["algpred_merci_score"] == 0.0 and without_evidence["algpred_blast_score"] == 0.0
    assert with_evidence["algpred_blast_score"] == pytest.approx(0.5)
    assert with_evidence["algpred_score"] == pytest.approx(0.821)


def test_hybrid_model_rows_not_matching_the_input_raises_error(monkeypatch, tmp_path):
    # A safeguard: the hybrid model carries no 'Sequence' column, so
    # reconstruction by position requires the number of rows to match the input
    # sequences exactly -- otherwise it is better to fail loudly than to assign
    # sequences to the wrong row silently.
    rows = _hybrid_rows(
        subjects=["candidate_0"], ml_scores=[0.5], merci_scores=[0.0], blast_scores=[0.0],
        predictions=["Allergen"],
    )
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    with pytest.raises(EngineExecutionError, match="cannot be safely reconstructed"):
        predict_allergenicity(["AAAA", "BBBB"], tmp_path)


def test_explicit_model1_uses_the_legacy_schema(monkeypatch, tmp_path):
    rows = [
        {"ID": "candidate_0", "Sequence": "AAAA", "ML_Score": 0.1, "Prediction": "Non-Allergen"},
        {"ID": "candidate_1", "Sequence": "BBBB", "ML_Score": 0.9, "Prediction": "Allergen"},
    ]
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    result = predict_allergenicity(["AAAA", "BBBB"], tmp_path, model=1)

    assert len(result) == 2
    assert result.iloc[1]["algpred_score"] == pytest.approx(0.9)
    assert result.iloc[1]["algpred_verdict"] == "Allergen"
    # Model 1 does not compute MERCI/BLAST: always 0, never real evidence.
    assert result.iloc[1]["algpred_merci_score"] == 0.0
    assert result.iloc[1]["algpred_blast_score"] == 0.0


def test_a_nonzero_exit_code_propagates_engine_execution_error(monkeypatch, tmp_path):
    def _fake_run(cmd, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=cmd, stderr="boom")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(EngineExecutionError, match="exit code 1"):
        predict_allergenicity(["AAAA", "BBBB"], tmp_path)


def test_timeout_propaga_engine_execution_error(monkeypatch, tmp_path):
    def _fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1)

    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(EngineExecutionError, match="exceeded the time limit"):
        predict_allergenicity(["AAAA", "BBBB"], tmp_path)


def test_csv_without_the_expected_columns_raises_error(monkeypatch, tmp_path):
    rows = [{"Sequence": "AAAA", "unexpected_column": 1}]
    monkeypatch.setattr(subprocess, "run", _mock_run_writing(rows))

    with pytest.raises(EngineExecutionError, match="CSV format of"):
        predict_allergenicity(["AAAA", "BBBB"], tmp_path)


def test_a_relative_output_dir_resolves_to_an_absolute_path(monkeypatch, tmp_path):
    # A real regression: AlgPred2's subprocess runs with 'cwd' forced to the
    # installed script's directory (algpred2.py needs its own paths relative to
    # its installation). If 'output_dir' arrives relative (the default of
    # Settings.FASTA_OUTPUT_DIR: 'outputs'), the child resolves it against ITS
    # cwd rather than pipeline.py's -- confirmed with 'OSError: Cannot save file
    # into a non-existent directory'. The '-o' path passed to the subprocess must
    # always be absolute, whatever the calling process's cwd.
    monkeypatch.chdir(tmp_path)
    rows = _hybrid_rows(
        subjects=["candidate_0", "candidate_1"],
        ml_scores=[0.1, 0.9], merci_scores=[0.0, 0.0], blast_scores=[0.0, 0.0],
        predictions=["Non-Allergen", "Allergen"],
    )
    captured = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        out_path = cmd[cmd.index("-o") + 1]
        pd.DataFrame(rows).to_csv(out_path, index=False)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    predict_allergenicity(["AAAA", "BBBB"], Path("relative_out_dir"))

    out_arg = captured["cmd"][captured["cmd"].index("-o") + 1]
    assert Path(out_arg).is_absolute()
    assert "-m" in captured["cmd"]
    assert captured["cmd"][captured["cmd"].index("-m") + 1] == "2"


def test_a_missing_binary_raises_an_actionable_error(monkeypatch, tmp_path):
    monkeypatch.setattr(Settings, "ALGPRED_PYTHON_BIN", str(tmp_path / "no_existe"))

    with pytest.raises(EngineExecutionError, match="Python interpreter of the"):
        predict_allergenicity(["AAAA"], tmp_path)
