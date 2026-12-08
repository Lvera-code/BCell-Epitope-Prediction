"""Tests of Phase 4c (src/engines/stackglyembed_engine.py): our own N-X-[S/T] sequon
scanner (StackGlyEmbed's original repo ships none) and the subprocess wrapper
connecting it with ``stackglyembed_predict_local.py``.

``scan_sequons`` is pure logic (a regex) and is tested directly. The rest
(``predict_nglycosylation``) invokes a real binary (a dedicated venv with
ProteinBERT/ESM-2/ProtT5), so ``subprocess.run`` is mocked to write a synthetic
``predicted_values.csv`` in the ``--output-dir`` the wrapper itself creates, instead
of running the real models.
"""

import subprocess

import pandas as pd
import pytest

from src.config.settings import Settings
from src.engines.stackglyembed_engine import predict_nglycosylation, scan_sequons
from src.utils.exceptions import EngineExecutionError


# --- scan_sequons: the N-X-[S/T] rule, X != Proline, with overlap ----------------------


def test_with_no_sequon_it_returns_an_empty_list():
    assert scan_sequons("AAAAAAAAAA") == []


def test_a_simple_sequon_reports_the_1_indexed_position_of_the_n():
    # 'NQS' at offset 6 (0-indexed) -> the 1-indexed position 7.
    assert scan_sequons("ACDEFGNQSHIKLMNPQRST") == [7]


def test_proline_as_x_excludes_the_sequon():
    # 'NPS': X = proline, not a valid sequon.
    assert scan_sequons("AAANPSAAA") == []


def test_the_third_residue_must_be_serine_or_threonine():
    assert scan_sequons("AAANAGAAA") == []  # 'NAG', third residue 'G' invalid
    assert scan_sequons("AAANASAAA") != []  # 'NAS', valid
    assert scan_sequons("AAANATAAA") != []  # 'NAT', valid


def test_overlapping_sequons_are_all_reported():
    # 'NNSNST': N(0) N S -> valid (pos 1); N(1) S N -> invalid (the third character
    # is not S/T); N(3) S T -> valid (pos 4). See the docstring of _SEQUON_PATTERN for
    # why the lookahead regex is needed (a plain finditer would skip the second).
    assert scan_sequons("NNSNST") == [1, 4]


def test_a_sequon_at_the_sequence_end_with_no_room_does_not_match():
    # The sequon's third residue is missing: it must not try to read out of range.
    assert scan_sequons("AAAAANS") == []


# --- predict_nglycosylation: the subprocess wrapper -------------------------------------


@pytest.fixture(autouse=True)
def _fake_binary(monkeypatch, tmp_path):
    models_dir = tmp_path / "fake_models"
    (models_dir / "base_layer_pickle_files").mkdir(parents=True)
    (models_dir / "base_layer_pickle_files" / "SVM_meta_layer.sav").write_text("fake")

    monkeypatch.setattr(Settings, "STACKGLYEMBED_PYTHON_BIN", __file__)
    monkeypatch.setattr(Settings, "STACKGLYEMBED_SCRIPT_PATH", __file__)
    monkeypatch.setattr(Settings, "STACKGLYEMBED_MODELS_DIR", str(models_dir))


def _mock_run_writing(predictions):
    """Build a replacement for ``subprocess.run`` that writes ``predictions`` in '--output-dir'."""

    def _fake_run(cmd, **kwargs):
        out_dir = cmd[cmd.index("--output-dir") + 1]
        import os

        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame(predictions).to_csv(f"{out_dir}/predicted_values.csv", index=False)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return _fake_run


def test_sequences_vacio_no_invoca_subprocess(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(1))

    result = predict_nglycosylation([], tmp_path)

    assert result.empty
    assert called == []


def test_peptides_with_no_sequon_at_all_do_not_invoke_subprocess(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(1))

    result = predict_nglycosylation(["AAAAAAAAAA", "CCCCCCCCCC"], tmp_path)

    assert result.empty
    assert called == []


def test_one_peptide_one_sequon(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", _mock_run_writing([{"prediction": 1, "probability": 0.87}]))

    result = predict_nglycosylation(["ACDEFGNQSHIKLMNPQRST"], tmp_path, filename_prefix="x_")

    assert len(result) == 1
    row = result.iloc[0]
    assert row["sequence"] == "ACDEFGNQSHIKLMNPQRST"
    assert row["sequon_position"] == 7
    assert row["stackglyembed_verdict"] == "Glycosylated"
    assert row["stackglyembed_score"] == pytest.approx(0.87)
    assert (tmp_path / "x_stackglyembed_raw.csv").is_file()


def test_a_peptide_with_several_sequons_yields_one_row_per_site(monkeypatch, tmp_path):
    monkeypatch.setattr(
        subprocess, "run",
        _mock_run_writing([{"prediction": 0, "probability": 0.1}, {"prediction": 1, "probability": 0.9}]),
    )

    result = predict_nglycosylation(["NNSNSTAAAAAAAAAAAAAA"], tmp_path)

    assert len(result) == 2
    assert list(result["sequon_position"]) == [1, 4]
    assert list(result["stackglyembed_verdict"]) == ["Not glycosylated", "Glycosylated"]


def test_a_mix_of_peptides_with_and_without_sequons_skips_those_without(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", _mock_run_writing([{"prediction": 0, "probability": 0.2}]))

    result = predict_nglycosylation(["AAAAAAAAAA", "ACDEFGNQSHIKLMNPQRST"], tmp_path)

    assert len(result) == 1
    assert result.iloc[0]["sequence"] == "ACDEFGNQSHIKLMNPQRST"


def test_prediction_count_not_matching_the_sites_raises_error(monkeypatch, tmp_path):
    # The script returned one prediction but two were expected (two sequons in the peptide).
    monkeypatch.setattr(subprocess, "run", _mock_run_writing([{"prediction": 1, "probability": 0.5}]))

    with pytest.raises(EngineExecutionError, match="2 were expected"):
        predict_nglycosylation(["NNSNSTAAAAAAAAAAAAAA"], tmp_path)


def test_a_nonzero_exit_code_propagates_engine_execution_error(monkeypatch, tmp_path):
    def _fake_run(cmd, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=cmd, stderr="boom")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(EngineExecutionError, match="exit code 1"):
        predict_nglycosylation(["ACDEFGNQSHIKLMNPQRST"], tmp_path)


def test_missing_classifier_pickles_raise_an_actionable_error(monkeypatch, tmp_path):
    monkeypatch.setattr(Settings, "STACKGLYEMBED_MODELS_DIR", str(tmp_path / "no_existe"))

    with pytest.raises(EngineExecutionError, match="classifier pickles"):
        predict_nglycosylation(["ACDEFGNQSHIKLMNPQRST"], tmp_path)
