"""Tests of src/engines/scannet_engine.py: pure construction of the command per runtime.

A regression: the 'venv' runtime passed 'predict_bindingsites.py' PRECEDED by
install_path ('ScanNet/predict_bindingsites.py', say) AND also pinned
cwd=install_path in the subprocess -- the combination resolved the relative
argument against the NEW cwd, looking for 'ScanNet/ScanNet/predict_bindingsites.py'
(exit code 2, 'No such file or directory'). The 'docker' runtime never had this
bug because it already used the bare name (the container's WORKDIR serves the same
role as cwd in the 'venv' runtime).
"""

from pathlib import Path

import pandas as pd

from src.engines.scannet_engine import (
    ACCESSION_COLUMN,
    RESIDUE_COLUMN,
    SCORE_COLUMN,
    ScanNetEngine,
    extract_epitopes,
)


def test_the_venv_runtime_does_not_prepend_install_path_to_the_script():
    engine = ScanNetEngine(runtime="venv", install_path=Path("ScanNet"), python_bin="/fake/python")

    cmd = engine._build_command(Path("/tmp/chain_A.pdb"), Path("/tmp/out"), "acc1")

    assert "predict_bindingsites.py" in cmd
    assert "ScanNet/predict_bindingsites.py" not in cmd
    # The script must be passed bare (relative to the cwd _run_single pins),
    # never with install_path as a prefix.
    script_idx = cmd.index("predict_bindingsites.py")
    assert cmd[script_idx] == "predict_bindingsites.py"


def test_the_docker_runtime_also_uses_the_bare_script():
    engine = ScanNetEngine(runtime="docker", install_path=Path("ScanNet"), docker_workdir="/ScanNet")

    cmd = engine._build_command(Path("/tmp/chain_A.pdb"), Path("/tmp/out"), "acc1")

    assert "predict_bindingsites.py" in cmd
    assert "ScanNet/predict_bindingsites.py" not in cmd


def test_the_venv_runtime_includes_the_expected_flags():
    engine = ScanNetEngine(runtime="venv", install_path=Path("ScanNet"), python_bin="/fake/python")

    cmd = engine._build_command(Path("/tmp/chain_A.pdb"), Path("/tmp/out"), "acc1")

    assert "--mode" in cmd and "epitope" in cmd
    assert "--noMSA" in cmd
    assert "--pdb" in cmd
    assert "--name" in cmd and "acc1" in cmd
    assert "--predictions_folder" in cmd


# --- extract_epitopes: the adaptive percentile threshold (default) versus a fixed one ---

def _raw_df(accession, scores):
    return pd.DataFrame({
        ACCESSION_COLUMN: [accession] * len(scores),
        RESIDUE_COLUMN: ["M"] * len(scores),
        SCORE_COLUMN: scores,
    })


def test_threshold_none_uses_the_adaptive_percentile_per_accession():
    # A chain of generally low signal (max = 0.29, as in the real example): a
    # typical fixed threshold (0.5, say) would never find anything, but the 90th
    # percentile MUST find this chain's real high zone.
    scores = [0.03, 0.03, 0.03, 0.25, 0.26, 0.27, 0.28, 0.29, 0.28, 0.03, 0.03, 0.03]
    df = _raw_df("ACC1", scores)

    result = extract_epitopes(df, threshold=None, min_length=3, window_size=3, max_gap_residues=0)

    assert not result.empty
    assert result.iloc[0]["accession"] == "ACC1"


def test_a_fixed_threshold_bypasses_adaptive_mode():
    scores = [0.03] * 12
    df = _raw_df("ACC1", scores)

    # With a low fixed threshold, even a "flat" chain of low signal produces a
    # region (everything passes 0.01).
    result = extract_epitopes(df, threshold=0.01, min_length=3, window_size=3, max_gap_residues=0)

    assert not result.empty


def test_each_accession_computes_its_own_adaptive_threshold():
    # ACC1: generally high signal (the 90th percentile is high in absolute scale).
    # ACC2: generally low signal (the 90th percentile is low in absolute scale).
    # Both must find THEIR own relatively high zone, even though the two chains'
    # absolute scales are very different.
    acc1 = _raw_df("ACC1", [0.5, 0.5, 0.5, 0.9, 0.9, 0.9, 0.5, 0.5, 0.5])
    acc2 = _raw_df("ACC2", [0.01, 0.01, 0.01, 0.05, 0.05, 0.05, 0.01, 0.01, 0.01])
    df = pd.concat([acc1, acc2], ignore_index=True)

    result = extract_epitopes(df, threshold=None, min_length=3, window_size=3, max_gap_residues=0)

    accessions_found = set(result["accession"])
    assert accessions_found == {"ACC1", "ACC2"}


def test_an_empty_dataframe_does_not_break_adaptive_mode():
    df = pd.DataFrame(columns=[ACCESSION_COLUMN, RESIDUE_COLUMN, SCORE_COLUMN])

    result = extract_epitopes(df, threshold=None, min_length=9, window_size=9, max_gap_residues=2)

    assert result.empty
