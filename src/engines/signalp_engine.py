"""Signal peptide of the construct via LOCAL SignalP-6.0 (dedicated venv, pure subprocess).

A 100% local wrapper over ``signalp6`` (DTU Health Tech, academic licence,
mandatory manual download, the same pattern as BepiPred-3.0/NetMHCIIpan-4.3/
NetMHCpan-4.2), with the same subprocess criterion as the other engines.

Purpose in Phase 8: to confirm that the final assembled multi-epitope
construct does NOT have a predicted signal peptide at its N-terminus. A
synthetic fusion construct intended for standard recombinant expression
should not have one. If SignalP predicts one, it indicates that the junction
of fragments (or the first B-cell epitope itself) accidentally generated a
motif of that shape, and it is worth reviewing before considering the construct
valid. It is purely informative here, not an automatic filter.

The ``slow-sequential`` mode (~9.2GB of weights) runs the complete model (not the
fast approximation) sequentially rather than in parallel, with the same
RAM footprint as the ``fast`` mode but roughly 6x slower, intended for
CPU-only machines with limited RAM (the ``slow`` mode in parallel requires
>14GB free).

An installation detail (not documented in DTU's official README): the
weights are referenced with ``--model_dir`` pointing DIRECTLY at the folder
that already contains ``sequential_models_signalp6/`` (``Settings.SIGNALP_MODEL_DIR``),
instead of copying them inside the installed package (step "4" of the official
README), which avoids duplicating ~9.2GB. A venv with Python 3.10 + ``torch>1.7,<2``
(the pin of its own ``requirements.txt``) + ``numpy<2`` (ABI: without this pin,
``pip install`` pulls in numpy 2.x via another dependency, matplotlib, which
breaks against torch 1.13 compiled with the numpy 1.x ABI, the same kind of
bug as ``toxinpred_engine.py``).
"""

import subprocess
import tempfile
from pathlib import Path
from typing import List

import pandas as pd

from src.config.settings import Settings
from src.utils.exceptions import EngineExecutionError
from src.utils.logger_config import setup_logger
from src.utils.table_format import Column, print_fixed_width_table

logger = setup_logger(__name__)

_OUTPUT_COLUMNS = ["sequence", "signalp_prediction", "signalp_prob_other", "signalp_prob_sp", "signalp_cs_position"]


def _resolve_binary() -> Path:
    """Check that SignalP-6.0's interpreter, binary and weights exist."""
    python_bin = Path(Settings.SIGNALP_PYTHON_BIN)
    if not python_bin.is_file():
        raise EngineExecutionError(
            f"The Python interpreter of the SignalP-6.0 venv was not found at '{python_bin}'. "
            "See README.md (Section 15) or point SIGNALP_PYTHON_BIN at the right location."
        )
    binary = python_bin.parent / Settings.SIGNALP_BINARY_NAME
    if not binary.is_file():
        raise EngineExecutionError(
            f"The '{binary}' executable was not found. See README.md (Section 15) or reinstall SignalP-6.0 "
            "in the SIGNALP_PYTHON_BIN venv ('pip install ./signalp-6.0')."
        )
    model_dir = Path(Settings.SIGNALP_MODEL_DIR)
    if not (model_dir / "sequential_models_signalp6").is_dir():
        raise EngineExecutionError(
            f"'sequential_models_signalp6/' was not found inside '{model_dir}'. "
            "Because of academic licence restrictions, DTU Health Tech does not allow the "
            "weights to be redistributed: download them by hand and point SIGNALP_MODEL_DIR at "
            "the folder that holds them. See README.md - Installation section."
        )
    return binary


def predict_signal_peptide(sequences: List[str], output_dir: Path, filename_prefix: str = "") -> pd.DataFrame:
    """Assess the presence of an N-terminal signal peptide with local SignalP-6.0 (slow-sequential mode).

    Args:
        sequences: Sequences to evaluate (typically a single construct
            assembled in Phase 8). Empty -> empty DataFrame.
        output_dir: Directory in which to persist SignalP's raw output, for traceability.
        filename_prefix: Prefix (typically ``f"{input_stem}_"``) for the raw subdirectory.

    Returns:
        A DataFrame with the columns ``sequence``, ``signalp_prediction``
        (``'OTHER'`` if NO signal peptide was detected;
        ``'SP(Sec/SPI)'``/``'LIPO(Sec/SPII)'`` and so on if one was),
        ``signalp_prob_other``, ``signalp_prob_sp`` (the probability of the
        Sec/SPI type, the commonest) and ``signalp_cs_position`` (the position
        of the predicted cleavage site, empty if ``prediction == 'OTHER'``).

    Raises:
        EngineExecutionError: If the venv or the weights are not installed,
            the subprocess fails or exceeds the timeout, or the output is not
            in the expected format.
    """
    if not sequences:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    binary = _resolve_binary()
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="signalp_") as tmp:
        tmp_dir = Path(tmp)
        fasta_path = tmp_dir / "candidates.fasta"
        with fasta_path.open("w", encoding="utf-8") as fh:
            for i, seq in enumerate(sequences):
                fh.write(f">candidate_{i}\n{seq}\n")

        run_output_dir = tmp_dir / "out"
        cmd = [
            str(binary),
            "--fastafile", str(fasta_path), "--output_dir", str(run_output_dir),
            "--format", "none", "--mode", "slow-sequential",
            "--organism", Settings.SIGNALP_ORGANISM,
            "--model_dir", Settings.SIGNALP_MODEL_DIR,
        ]
        logger.info("Running SignalP-6.0 locally: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True,
                            timeout=Settings.SIGNALP_TIMEOUT_SECONDS)
        except subprocess.CalledProcessError as exc:
            raise EngineExecutionError(
                f"SignalP-6.0 finished with exit code {exc.returncode}: {(exc.stderr or '<no stderr>')[:2000]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise EngineExecutionError(f"SignalP-6.0 exceeded the time limit of {Settings.SIGNALP_TIMEOUT_SECONDS}s.") from exc

        results_path = run_output_dir / "prediction_results.txt"
        if not results_path.is_file():
            raise EngineExecutionError(
                f"SignalP-6.0 finished without error but did not write '{results_path}'."
            )

        # 'prediction_results.txt' carries two comment lines ('#...') before the
        # data (the header '# SignalP-6.0 ...' plus '# ID Prediction ...'), a
        # number that varies with the version -- 'comment="#"' skips them all
        # without assuming how many there are, rather than a fixed 'skiprows' (a
        # real bug: with skiprows=1 the second comment line was read as a data row).
        raw = pd.read_csv(results_path, sep="\t", comment="#", header=None)
        raw.columns = ["ID", "Prediction", "OTHER", "SP", "LIPO", "TAT", "TATLIPO", "PILIN", "CS_Position"]

        raw_copy_path = output_dir / f"{filename_prefix}signalp_raw.txt"
        raw_copy_path.write_bytes(results_path.read_bytes())

    if len(raw) != len(sequences):
        raise EngineExecutionError(
            f"SignalP-6.0 returned {len(raw)} prediction(s), {len(sequences)} were expected "
            "(one per input sequence)."
        )

    result = pd.DataFrame(
        {
            "sequence": sequences,
            "signalp_prediction": raw["Prediction"].tolist(),
            "signalp_prob_other": raw["OTHER"].tolist(),
            "signalp_prob_sp": raw["SP"].tolist(),
            "signalp_cs_position": raw["CS_Position"].tolist(),
        }
    )
    return result[_OUTPUT_COLUMNS]


def print_signalp_report(report_df: pd.DataFrame) -> None:
    """Print the construct's signal peptide report."""
    if report_df.empty:
        print("There are no candidate sequences whose signal peptide could be evaluated.")
        return

    columns = [
        Column("Prediction", lambda r: r.signalp_prediction, 16, ">"),
        Column("Prob(OTHER)", lambda r: f"{r.signalp_prob_other:.4f}", 12, ">"),
        # prefix="  ": 'CS pos: 24-25. Pr: 0.9771' (SignalP's raw text) usually
        # exceeds the 'width' -- without this explicit separator, a column that
        # exceeds its minimum width sits flush against the previous one without
        # any space (Column.width is a MINIMUM and does not truncate, see
        # table_format.py).
        Column("Cleavage site", lambda r: str(r.signalp_cs_position) if pd.notna(r.signalp_cs_position) else "-", 20, "<", prefix="  "),
    ]
    print_fixed_width_table(report_df.itertuples(index=False), columns)

    n_with_sp = int((report_df["signalp_prediction"] != "OTHER").sum())
    if n_with_sp:
        print(f"\n[WARNING] {n_with_sp} sequence(s) with a predicted signal peptide -- check before taking the construct as valid.")
    else:
        print("\nNo sequence has a predicted signal peptide (the expected result for a fusion construct).")
