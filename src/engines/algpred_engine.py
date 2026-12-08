"""Allergenicity via LOCAL AlgPred 2.0 (dedicated venv, pure subprocess).

A 100% local wrapper over ``algpred2.py`` (Raghava group, open source), the same
pattern as ``bepipred_engine.py``: it invokes the interpreter of a dedicated venv
(``Settings.ALGPRED_PYTHON_BIN``) against the installed script
(``Settings.ALGPRED_SCRIPT_PATH``), never the network.

Model (``Settings.ALGPRED_MODEL``, 2 by default): the
upstream script supports two modes with DIFFERENT output CSV formats,
which is why this wrapper parses each one separately instead of assuming a single
schema:

    Model 1 (pure ML): columns ``ID,Sequence,ML_Score,Prediction``, a
        Random Forest over amino acid composition (AAC) only, without
        any comparison against real allergens/IgE motifs.
    Model 2 (hybrid, default): columns
        ``Subject,ML Score,MERCI Score,BLAST Score,Hybrid Score,Prediction``,
        which combines the same RF with BLAST against a real database of IgE
        allergens and MERCI against documented IgE motifs (``Hybrid Score`` = the sum
        of the three). It does NOT carry a ``Sequence`` column: each row's sequence
        is reconstructed BY POSITION against the input list, having verified
        that the order is preserved end to end in the upstream script (the same
        ``seqid``/``seq`` list reused at each internal step).

Model 2 was chosen as the default after verifying that model 1 marks as
"Allergen" candidates with no real homology or IgE motif behind them, an
artifact of the amino acid composition, not biological
evidence. The result always exposes ``algpred_ml_score``/
``algpred_merci_score``/``algpred_blast_score`` separately (0 if model
1 did not compute them) so as to be able to distinguish a verdict backed by
real evidence from one that is only composition statistics.

A known bug of the upstream script (verified empirically, not assumed):
``algpred2.py`` fails with ``ValueError: Expected 2D array, got 1D array``
when the input FASTA has EXACTLY 1 sequence (its own sklearn code does not
reshape a batch of size 1). This is avoided by duplicating the single input
sequence when ``len(sequences) == 1`` and discarding the duplicated row
from the result, a workaround that is necessary because the installed script
cannot be patched without breaking the pip package's traceability.
"""

import os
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

_OUTPUT_COLUMNS = [
    "sequence", "algpred_score", "algpred_verdict",
    "algpred_ml_score", "algpred_merci_score", "algpred_blast_score",
]
_MODEL1_COLUMNS = {"Sequence", "ML_Score", "Prediction"}
_MODEL2_COLUMNS = {"Subject", "ML Score", "MERCI Score", "BLAST Score", "Hybrid Score", "Prediction"}


def _resolve_binary() -> None:
    """Check that AlgPred2's interpreter and script exist."""
    python_bin = Path(Settings.ALGPRED_PYTHON_BIN)
    script = Path(Settings.ALGPRED_SCRIPT_PATH)
    if not python_bin.is_file():
        raise EngineExecutionError(
            f"The Python interpreter of the AlgPred2 venv was not found at '{python_bin}'. "
            "See README (Installation section) or point ALGPRED_PYTHON_BIN at the right location."
        )
    if not script.is_file():
        raise EngineExecutionError(
            f"The 'algpred2.py' script was not found at '{script}'. "
            "See README (Installation section) or point ALGPRED_SCRIPT_PATH at the right location."
        )


def predict_allergenicity(
    sequences: List[str], output_dir: Path, filename_prefix: str = "",
    threshold: float = None, model: int = None,
) -> pd.DataFrame:
    """Assess each sequence's or peptide's allergenicity with local AlgPred 2.0.

    Args:
        sequences: Candidate peptides/sequences to evaluate. Empty -> empty DataFrame.
        output_dir: Directory in which to persist the raw CSV AlgPred2 returns.
        filename_prefix: Prefix (typically ``f"{input_stem}_"``) for the raw CSV.
        threshold: ML_Score/Hybrid Score threshold (``Settings.ALGPRED_THRESHOLD`` by default).
        model: 1 (pure ML) or 2/hybrid (``Settings.ALGPRED_MODEL`` by default). See
            the module docstring for the difference in output schema between the two.

    Returns:
        A DataFrame with the columns ``sequence``, ``algpred_score`` (the
        Hybrid Score in model 2, ML_Score in model 1),
        ``algpred_verdict`` (``'Allergen'`` / ``'Non-Allergen'``,
        AlgPred2's raw text), and the breakdown
        ``algpred_ml_score``/``algpred_merci_score``/``algpred_blast_score``
        (the last two always 0 in model 1, which does not compute them).

    Raises:
        EngineExecutionError: If the venv or the script is not installed, the
            subprocess fails or exceeds the timeout, or the output CSV is not
            in the expected format.
    """
    if not sequences:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    _resolve_binary()
    threshold = threshold if threshold is not None else Settings.ALGPRED_THRESHOLD
    model = model if model is not None else Settings.ALGPRED_MODEL

    # Workaround for the batch-size-of-1 bug (see the module docstring).
    padded = len(sequences) == 1
    input_seqs = sequences + [sequences[0]] if padded else sequences

    output_dir.mkdir(parents=True, exist_ok=True)
    # Resolved to absolute: the subprocess below runs with 'cwd' forced to
    # AlgPred2's script directory (algpred2.py needs its own paths relative to
    # its installation), so a relative 'output_dir' (the default of
    # Settings.FASTA_OUTPUT_DIR) would resolve wrongly if passed verbatim:
    # 'OSError: Cannot save file into a non-existent directory', because the
    # child interprets the relative path against ITS cwd, not pipeline.py's.
    raw_csv_path = (output_dir / f"{filename_prefix}algpred_raw.csv").resolve()

    with tempfile.TemporaryDirectory(prefix="algpred_") as tmp:
        fasta_path = Path(tmp) / "candidates.fasta"
        with fasta_path.open("w", encoding="utf-8") as fh:
            for i, seq in enumerate(input_seqs):
                fh.write(f">candidate_{i}\n{seq}\n")

        cmd = [
            Settings.ALGPRED_PYTHON_BIN, Settings.ALGPRED_SCRIPT_PATH,
            "-i", str(fasta_path), "-o", str(raw_csv_path),
            "-t", str(threshold), "-m", str(model), "-d", "2",
        ]
        logger.info("Running AlgPred2 locally: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True,
                            timeout=Settings.ALGPRED_TIMEOUT_SECONDS,
                            cwd=Path(Settings.ALGPRED_SCRIPT_PATH).parent)
        except subprocess.CalledProcessError as exc:
            raise EngineExecutionError(
                f"AlgPred2 finished with exit code {exc.returncode}: {(exc.stderr or '<no stderr>')[:2000]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise EngineExecutionError(f"AlgPred2 exceeded the time limit of {Settings.ALGPRED_TIMEOUT_SECONDS}s.") from exc

    if not raw_csv_path.is_file():
        raise EngineExecutionError(f"AlgPred2 finished without error but did not write the expected CSV at '{raw_csv_path}'.")

    raw = pd.read_csv(raw_csv_path)
    cols = set(raw.columns)

    if _MODEL2_COLUMNS.issubset(cols):
        # The hybrid model: without a 'Sequence' column, it is reconstructed by
        # position (see the module docstring -- algpred2.py's output order
        # preserves the input order end to end).
        if len(raw) != len(input_seqs):
            raise EngineExecutionError(
                f"AlgPred2 (hybrid mode) returned {len(raw)} rows for {len(input_seqs)} input "
                "sequences -- the sequence cannot be safely reconstructed by position."
            )
        result = pd.DataFrame(
            {
                "sequence": input_seqs,
                "algpred_score": raw["Hybrid Score"],
                "algpred_verdict": raw["Prediction"],
                "algpred_ml_score": raw["ML Score"],
                "algpred_merci_score": raw["MERCI Score"],
                "algpred_blast_score": raw["BLAST Score"],
            }
        )
    elif _MODEL1_COLUMNS.issubset(cols):
        result = pd.DataFrame(
            {
                "sequence": raw["Sequence"],
                "algpred_score": raw["ML_Score"],
                "algpred_verdict": raw["Prediction"],
                "algpred_ml_score": raw["ML_Score"],
                "algpred_merci_score": 0.0,
                "algpred_blast_score": 0.0,
            }
        )
    else:
        raise EngineExecutionError(
            f"The CSV format of AlgPred2 does not match what was expected (model {model}). "
            f"Columns found: {list(raw.columns)}."
        )

    if padded:
        result = result.iloc[: len(sequences)]

    return result[_OUTPUT_COLUMNS].reset_index(drop=True)


def print_allergenicity_report(report_df: pd.DataFrame, show_sequence: bool = True) -> None:
    """Print the allergenicity report: analogous to ``blast_engine.print_blast_report``.

    ``show_sequence``: in Phase 4b (per peptide, many candidates) the sequence
    is the only way to identify each row -> True (the default). In Phase 8 (an
    assembled construct, a single row of 200+ aa) showing it only adds noise
    -> False (see ``pipeline.py::phase_8_construct_check``).
    """
    if report_df.empty:
        print("There are no Phase 4 candidate peptides whose allergenicity could be evaluated.")
        return

    columns = []
    if show_sequence:
        seq_width = max(30, report_df["sequence"].str.len().max() + 2)
        columns.append(Column("Sequence", lambda r: r.sequence, seq_width, "<"))
    columns.append(Column("Score", lambda r: f"{r.algpred_score:.4f}", 10, ">"))
    columns.append(Column("Verdict", lambda r: r.algpred_verdict, 16, ">"))
    # Real evidence = BLAST and/or MERCI contributed something (!= 0), not the
    # amino acid composition RF alone -- see the module docstring. Always "-"
    # if it ran in model 1 (where those columns stay at 0 by design).
    columns.append(Column(
        "BLAST/MERCI evidence",
        lambda r: "yes" if (r.algpred_merci_score or r.algpred_blast_score) else "no",
        22, ">",
    ))
    print_fixed_width_table(report_df.itertuples(index=False), columns)

    n_allergen = int((report_df["algpred_verdict"] == "Allergen").sum())
    n_non_allergen = int((report_df["algpred_verdict"] == "Non-Allergen").sum())
    print(f"\nAllergenicity summary: {n_non_allergen} non-allergen(s) / {n_allergen} potential allergen(s).")
