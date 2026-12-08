"""N-glycosylation via LOCAL StackGlyEmbed (dedicated venv, pure subprocess).

A 100% local wrapper over ``StackGlyEmbed/prediction/predict_local.py`` (its own
``.venv-stackglyembed`` venv with torch/xgboost/sklearn/transformers/
tensorflow + ProteinBERT), the same pattern as ``bepipred_engine.py``/
``algpred_engine.py``/``netcleave_engine.py``: it invokes the interpreter of a
dedicated venv against a script, never the network at runtime (the 3 embedders it
consumes, ProteinBERT, ESM-2 650M and ProtT5, load offline once
cached, see the docstring of ``predict_local.py``).

The original StackGlyEmbed repo (github.com/GaryChan-lab/StackGlyEmbed) does not
ship a sequon scanner: it expects the user to pass the candidate
positions manually in ``dataset.txt``. ``scan_sequons`` implements the
standard N-glycosylation rule (Asn-X-Ser/Thr, X != Proline) to derive
those positions automatically from each candidate peptide/sequence.
"""

import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, List, Tuple

import pandas as pd

from src.config.settings import Settings
from src.utils.exceptions import EngineExecutionError
from src.utils.logger_config import setup_logger
from src.utils.table_format import Column, print_fixed_width_table

logger = setup_logger(__name__)

_OUTPUT_COLUMNS = ["sequence", "sequon_position", "stackglyembed_verdict", "stackglyembed_score"]

# Canonical N-glycosylation sequon: Asn - anything but proline - Ser/Thr.
# Overlapping: 'NPNSTPNST' must report the N at position 1 AND the one at
# position 7, so it is scanned with a lookahead regex rather than a plain
# 'finditer' (which would skip past each match, losing sequons that start
# inside the previous one's window).
_SEQUON_PATTERN = re.compile(r"(?=(N[^P][ST]))")


def scan_sequons(sequence: str) -> List[int]:
    """Scan for N-X-[S/T] sequons (X != proline) in ``sequence``.

    Returns:
        The 1-indexed positions of the asparagine (N) of each sequon found,
        overlapping sequons included.
    """
    return [m.start() + 1 for m in _SEQUON_PATTERN.finditer(sequence)]


def _resolve_binary() -> None:
    """Check that the interpreter, our own script and the external clone's pickles exist."""
    python_bin = Path(Settings.STACKGLYEMBED_PYTHON_BIN)
    script = Path(Settings.STACKGLYEMBED_SCRIPT_PATH)
    models_dir = Path(Settings.STACKGLYEMBED_MODELS_DIR)
    if not python_bin.is_file():
        raise EngineExecutionError(
            f"The Python interpreter of the StackGlyEmbed venv was not found at '{python_bin}'. "
            "See README.md (Section 11) or point STACKGLYEMBED_PYTHON_BIN at the right location."
        )
    if not script.is_file():
        raise EngineExecutionError(
            f"The 'stackglyembed_predict_local.py' script was not found at '{script}'. "
            "See README.md (Section 11) or point STACKGLYEMBED_SCRIPT_PATH at the right location."
        )
    if not (models_dir / "base_layer_pickle_files" / "SVM_meta_layer.sav").is_file():
        raise EngineExecutionError(
            f"The StackGlyEmbed classifier pickles were not found at '{models_dir}'. "
            "This external clone has to be downloaded separately (see README.md, Section 11); point "
            "STACKGLYEMBED_MODELS_DIR at its 'prediction/' folder if it lives elsewhere."
        )


def predict_nglycosylation(sequences: List[str], output_dir: Path, filename_prefix: str = "") -> pd.DataFrame:
    """Assess N-glycosylation at each candidate sequon of ``sequences`` with local StackGlyEmbed.

    Args:
        sequences: Candidate peptides/sequences to evaluate. Those holding no
            N-X-[S/T] sequon are skipped (they produce no row). Empty -> empty
            DataFrame.
        output_dir: Directory in which to persist the raw
            ``features.csv``/``predicted_values.csv``, for traceability.
        filename_prefix: Prefix (typically ``f"{input_stem}_"``) for the raw
            files persisted in ``output_dir``.

    Returns:
        A DataFrame with one row per candidate sequon (the columns
        ``sequence``, ``sequon_position`` -- 1-indexed, the N's position --,
        ``stackglyembed_verdict`` --
        ``'Glycosylated'``/``'Not glycosylated'`` -- and
        ``stackglyembed_score`` -- the SVM meta-classifier's raw probability).

    Raises:
        EngineExecutionError: If the venv or the script is not installed, the
            subprocess fails or exceeds the timeout, or the output is not in
            the expected format.
    """
    if not sequences:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    _resolve_binary()

    entries: List[Tuple[str, List[int]]] = [
        (seq, scan_sequons(seq)) for seq in sequences if scan_sequons(seq)
    ]
    if not entries:
        logger.info("No input peptide contains an N-X-[S/T] sequon (X != Proline): nothing to evaluate.")
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    output_dir.mkdir(parents=True, exist_ok=True)
    script_path = Path(Settings.STACKGLYEMBED_SCRIPT_PATH)

    with tempfile.TemporaryDirectory(prefix="stackglyembed_") as tmp:
        tmp_dir = Path(tmp)
        dataset_path = tmp_dir / "dataset.txt"
        with dataset_path.open("w", encoding="utf-8") as fh:
            for i, (seq, positions) in enumerate(entries):
                fh.write(f"candidate_{i}," + ",".join(str(p) for p in positions) + "\n")
                fh.write(seq + "\n")

        run_output_dir = tmp_dir / "out"
        cmd = [
            Settings.STACKGLYEMBED_PYTHON_BIN, str(script_path),
            "--dataset", str(dataset_path), "--output-dir", str(run_output_dir),
            "--models-dir", Settings.STACKGLYEMBED_MODELS_DIR,
            "--t5-model-path", Settings.STACKGLYEMBED_T5_MODEL_PATH,
            "--esm-model-name", Settings.STACKGLYEMBED_ESM_MODEL_NAME,
        ]
        logger.info("Running StackGlyEmbed locally: %s", " ".join(cmd))
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True,
                            timeout=Settings.STACKGLYEMBED_TIMEOUT_SECONDS, cwd=script_path.parent, env=env)
        except subprocess.CalledProcessError as exc:
            raise EngineExecutionError(
                f"StackGlyEmbed finished with exit code {exc.returncode}: {(exc.stderr or '<no stderr>')[:2000]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise EngineExecutionError(
                f"StackGlyEmbed exceeded the time limit of {Settings.STACKGLYEMBED_TIMEOUT_SECONDS}s."
            ) from exc

        predicted_path = run_output_dir / "predicted_values.csv"
        if not predicted_path.is_file():
            raise EngineExecutionError(
                f"StackGlyEmbed finished without error but did not write the expected file at '{predicted_path}'."
            )

        predicted = pd.read_csv(predicted_path)
        n_sites = sum(len(positions) for _, positions in entries)
        if len(predicted) != n_sites:
            raise EngineExecutionError(
                f"StackGlyEmbed returned {len(predicted)} prediction(s), {n_sites} were expected "
                f"(one per candidate sequon)."
            )

        features_src = run_output_dir / "features.csv"
        if features_src.is_file():
            (output_dir / f"{filename_prefix}stackglyembed_features.csv").write_bytes(features_src.read_bytes())
        (output_dir / f"{filename_prefix}stackglyembed_raw.csv").write_bytes(predicted_path.read_bytes())

        rows = []
        idx = 0
        for seq, positions in entries:
            for pos in positions:
                pred_row = predicted.iloc[idx]
                rows.append(
                    {
                        "sequence": seq,
                        "sequon_position": pos,
                        "stackglyembed_verdict": "Glycosylated" if int(pred_row["prediction"]) == 1 else "Not glycosylated",
                        "stackglyembed_score": float(pred_row["probability"]),
                    }
                )
                idx += 1

    return pd.DataFrame(rows)[_OUTPUT_COLUMNS]


# ANSI highlighting (bold plus yellow) of the N-X-[S/T] sequon inside the
# Sequence column, the same colour code
# ``netmhciipan_engine.print_traceback_table`` uses for the MHC binding core
# (visual consistency between phases, without coupling the two modules).
_SEQUON_ANSI_START = "\033[1;33m"
_SEQUON_ANSI_END = "\033[0m"


def _highlight_sequon(line: str, row: Any) -> str:
    """Inject the sequon's highlighting into ``line`` (a row already formatted with padding).

    ``sequon_position`` is 1-indexed and marks the motif's 'N' (see
    ``scan_sequons``): the complete motif is the three residues
    ``[sequon_position-1 : sequon_position+2]`` of ``row.sequence``. Where
    ``row.sequence`` falls inside the already formatted line is located first
    -- for the same reason as in ``print_traceback_table``: inserting ANSI
    before the padding throws the column out of place, because colour codes
    count towards ``len()`` even though they take up no visible space in the
    terminal.
    """
    seq_start = line.find(row.sequence)
    if seq_start == -1:
        return line
    motif_start = seq_start + (row.sequon_position - 1)
    motif_end = motif_start + 3
    return f"{line[:motif_start]}{_SEQUON_ANSI_START}{line[motif_start:motif_end]}{_SEQUON_ANSI_END}{line[motif_end:]}"


def print_glycosylation_report(report_df: pd.DataFrame) -> None:
    """Print the N-glycosylation report: analogous to ``algpred_engine.print_allergenicity_report``.

    The N-X-[S/T] sequon evaluated is highlighted in yellow inside the
    Sequence column (see ``_highlight_sequon``), as the MHC binding core is in
    ``netmhciipan_engine.print_traceback_table``.
    """
    if report_df.empty:
        print("No 'Safe' peptide contains an N-X-[S/T] sequon (X != Proline): nothing to report.")
        return

    seq_width = max(30, report_df["sequence"].str.len().max() + 2)
    columns = [
        Column("Sequence", lambda r: r.sequence, seq_width, "<"),
        Column("Sequon (pos)", lambda r: str(r.sequon_position), 12, ">"),
        Column("Score", lambda r: f"{r.stackglyembed_score:.4f}", 10, ">"),
        Column("Verdict", lambda r: r.stackglyembed_verdict, 16, ">"),
    ]
    print_fixed_width_table(report_df.itertuples(index=False), columns, line_formatter=_highlight_sequon)

    n_glyco = int((report_df["stackglyembed_verdict"] == "Glycosylated").sum())
    n_non_glyco = int((report_df["stackglyembed_verdict"] == "Not glycosylated").sum())
    print(f"\nPhase 4c summary: {n_non_glyco} predicted not glycosylated / {n_glyco} glycosylated.")
