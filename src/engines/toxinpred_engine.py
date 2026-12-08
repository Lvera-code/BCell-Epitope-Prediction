"""Toxicity of the construct via LOCAL ToxinPred 2.0 (dedicated venv, pure subprocess).

A 100% local wrapper over ``toxinpred2`` (Raghava group, open source,
``pip install toxinpred2``), the same pattern as ``algpred_engine.py``. Unlike
ToxinPred 3.0 (intended for short peptides), the group that develops it
recommends ToxinPred2 for full-length proteins/constructs, which is
exactly the Phase 8 use case (checking the assembled multi-epitope
construct, not individual peptides).

The model (Random Forest, exported to ONNX) and the ``blastp`` binary (used
by the ``-m 2`` hybrid mode) come EMBEDDED in the pip package
(``toxinpred2/model/RF_model.onnx.zip``, ``toxinpred2/blast_binaries/``):
there is no separate weight download step, neither at setup nor at runtime.

A dedicated venv with Python 3.10 (not 3.13, the system default) + pandas
``1.5.3`` + ``numpy<2`` pinned, because of two real bugs verified
empirically during installation:

1. The packaged script writes its intermediate FASTA with
   ``CM.to_csv("Sequence_1", header=False, index=None, sep="\n")``, a
   separator of more than 1 character, which ``pandas>=2`` rejects outright with
   ``ValueError: bad delimiter value`` (pandas requires a ``sep`` of length 1).
   There is no CLI flag that avoids this step: it always executes, before
   any ``Model``/``Display`` branch. The only viable way out without
   patching the installed package: pin a version of pandas earlier than
   that strict validation.
2. ``pandas==1.5.3`` is compiled against the ``numpy<2`` ABI: with
   ``numpy>=2`` (what ``pip install toxinpred2`` brings by default without
   pins) the pandas import fails with
   ``ValueError: numpy.dtype size changed, may indicate binary incompatibility``.

Model (``Settings.TOXINPRED2_MODEL``, 1 by default): the upstream script
supports two modes with DIFFERENT output CSV formats, just like
``algpred_engine.py``, which is why this wrapper parses each one separately:

    Model 1 (pure ML, DEFAULT): columns ``ID,Sequence,ML_Score,Prediction``,
        a Random Forest over amino acid composition only, without
        any comparison against real toxins or motifs.
    Model 2 (hybrid): columns ``Subject,ML Score,MERCI Score,BLAST Score,
        Hybrid Score,Prediction``, the same RF plus BLAST against the embedded
        toxin database and MERCI against documented motifs (``Hybrid
        Score`` = the sum of the three). It does NOT carry a ``Sequence`` column: the
        sequence is reconstructed BY POSITION, additionally verifying that the
        identifiers returned match one to one with those sent.

The default remains model 1 on purpose, so as not to alter already
generated outputs. Changing it to 2 modifies ``*_construct_check.csv`` (three
new evidence columns) and forces a re-run of the validation panel,
which is exactly what was done at the time with AlgPred2.

The hybrid mode is NOT invoked through the venv's ``toxinpred2``
executable, but through the venv's interpreter against
``src/engines/toxinpred2_hybrid_shim.py``, which fixes at run
time a real upstream ``NameError`` (``seqid`` as a free variable
in ``BLAST_processor``) that fails whenever BLAST returns no
hit, that is, in the normal case of a short non-toxic peptide. See the
docstring of that module for the detail and for why it is fixed there and not
by patching the installed package.

Batch-of-size-1 bug (verified empirically, the same pattern as
``algpred_engine.py``): the ONNX model expects a rank 2 tensor
(``(n_muestras, n_features)``); with a single input sequence, the
script's feature pipeline produces a rank 1 array and ONNX Runtime
fails with ``INVALID_ARGUMENT: Invalid rank for input``. This is NOT a
marginal edge case here: Phase 8 evaluates a single assembled construct
per run, so this workaround (duplicate the sequence, discard the extra
row from the result) is activated on the normal path, not only in tests.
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

_OUTPUT_COLUMNS = ["sequence", "toxinpred_score", "toxinpred_verdict"]
# Model 2 only: they are appended at the end so as not to alter the historical
# three-column schema model 1 (the default) produces.
_HYBRID_COLUMNS = ["toxinpred_ml_score", "toxinpred_merci_score", "toxinpred_blast_score"]
_MODEL1_COLUMNS = {"Sequence", "ML_Score", "Prediction"}
_MODEL2_COLUMNS = {"Subject", "ML Score", "MERCI Score", "BLAST Score", "Hybrid Score", "Prediction"}
_HYBRID_SHIM_PATH = Path(__file__).resolve().parent / "toxinpred2_hybrid_shim.py"


def _resolve_binary() -> Path:
    """Check that ToxinPred2's interpreter and console script exist.

    ``toxinpred2`` is installed as a console entry point (``pip install
    toxinpred2``, without a ``__main__.py`` of its own: ``python -m
    toxinpred2`` does NOT work), so the ``toxinpred2`` executable in the
    venv's ``bin/`` is invoked directly rather than the interpreter plus a
    script path as in ``algpred_engine.py``/``netcleave_engine.py`` (those are
    standalone .py scripts).
    """
    python_bin = Path(Settings.TOXINPRED2_PYTHON_BIN)
    if not python_bin.is_file():
        raise EngineExecutionError(
            f"The Python interpreter of the ToxinPred2 venv was not found at '{python_bin}'. "
            "See README.md (Section 13) or point TOXINPRED2_PYTHON_BIN at the right location."
        )
    binary = python_bin.parent / Settings.TOXINPRED2_BINARY_NAME
    if not binary.is_file():
        raise EngineExecutionError(
            f"The '{binary}' executable was not found. See README.md (Section 13) or reinstall ToxinPred2 "
            f"in the TOXINPRED2_PYTHON_BIN venv ('pip install toxinpred2')."
        )
    return binary


def _resolve_launcher(model: int) -> List[str]:
    """Return the command prefix according to the model requested.

    Model 1: the venv's console executable, verbatim (the historical route).
    Model 2: the venv's interpreter against the project's shim, which fixes
    upstream's ``NameError`` (see the module docstring).
    """
    binary = _resolve_binary()
    if model == 1:
        return [str(binary)]
    if not _HYBRID_SHIM_PATH.is_file():
        raise EngineExecutionError(
            f"ToxinPred2 hybrid mode needs the '{_HYBRID_SHIM_PATH}' shim, which does not exist. "
            "Restore it from the repository or use TOXINPRED2_MODEL=1."
        )
    return [str(Path(Settings.TOXINPRED2_PYTHON_BIN)), str(_HYBRID_SHIM_PATH)]


def _parse_raw(raw: pd.DataFrame, input_seqs: List[str], model: int) -> pd.DataFrame:
    """Normalize ToxinPred2's raw CSV to the wrapper's output schema."""
    if model == 1:
        if not _MODEL1_COLUMNS.issubset(raw.columns):
            raise EngineExecutionError(
                f"The CSV format of ToxinPred2 (model 1) does not match what was expected. "
                f"Columns found: {list(raw.columns)}."
            )
        return pd.DataFrame({
            "sequence": raw["Sequence"],
            "toxinpred_score": raw["ML_Score"],
            "toxinpred_verdict": raw["Prediction"],
        })

    if not _MODEL2_COLUMNS.issubset(raw.columns):
        raise EngineExecutionError(
            f"The CSV format of ToxinPred2 (model 2, hybrid) does not match what was expected. "
            f"Columns found: {list(raw.columns)}."
        )
    # Model 2 does not return the sequence, only the identifier: it is
    # reconstructed by position, but NOT blindly. The identifiers returned are
    # required to be exactly those sent and in the same order, because a silent
    # mismatch would assign one sequence's verdict to another.
    expected_ids = [f"candidate_{i}" for i in range(len(input_seqs))]
    returned_ids = [str(x).lstrip(">") for x in raw["Subject"].tolist()]
    if returned_ids != expected_ids:
        raise EngineExecutionError(
            "ToxinPred2 (model 2) returned identifiers that do not match the ones sent: "
            f"expected {expected_ids}, returned {returned_ids}."
        )
    return pd.DataFrame({
        "sequence": input_seqs,
        "toxinpred_score": raw["Hybrid Score"].values,
        "toxinpred_verdict": raw["Prediction"].values,
        "toxinpred_ml_score": raw["ML Score"].values,
        "toxinpred_merci_score": raw["MERCI Score"].values,
        "toxinpred_blast_score": raw["BLAST Score"].values,
    })


def predict_toxicity(
    sequences: List[str], output_dir: Path, filename_prefix: str = "",
    threshold: float = None, model: int = None
) -> pd.DataFrame:
    """Assess each sequence's toxicity with local ToxinPred 2.0.

    Args:
        sequences: Sequences to evaluate (typically a single construct
            assembled in Phase 8, though it accepts any batch). Empty -> empty DataFrame.
        output_dir: Directory in which to persist the raw CSV ToxinPred2 returns.
        filename_prefix: Prefix (typically ``f"{input_stem}_"``) for the raw CSV.
        threshold: Score threshold (``Settings.TOXINPRED2_THRESHOLD`` by default, 0.6).
        model: 1 (pure ML) or 2 (hybrid). ``Settings.TOXINPRED2_MODEL`` by
            default. In model 2 the DataFrame carries three extra evidence
            columns
            (``toxinpred_ml_score``/``toxinpred_merci_score``/``toxinpred_blast_score``)
            and ``toxinpred_score`` becomes the ``Hybrid Score`` rather than
            the ML score.

    Returns:
        A DataFrame with the columns ``sequence``, ``toxinpred_score`` and
        ``toxinpred_verdict`` (``'Toxin'`` / ``'Non-Toxin'``, ToxinPred2's
        raw text).

    Raises:
        EngineExecutionError: If the venv is not installed, the subprocess
            fails or exceeds the timeout, or the output CSV is not in the
            expected format.
    """
    model = model if model is not None else Settings.TOXINPRED2_MODEL
    if model not in (1, 2):
        raise EngineExecutionError(
            f"Unsupported ToxinPred2 model: {model}. Valid values: 1 (pure ML) or 2 (hybrid)."
        )
    columns = _OUTPUT_COLUMNS + (_HYBRID_COLUMNS if model == 2 else [])

    if not sequences:
        return pd.DataFrame(columns=columns)

    launcher = _resolve_launcher(model)
    threshold = threshold if threshold is not None else Settings.TOXINPRED2_THRESHOLD

    # Workaround for the batch-size-of-1 bug (see the module docstring).
    padded = len(sequences) == 1
    input_seqs = sequences + [sequences[0]] if padded else sequences

    output_dir.mkdir(parents=True, exist_ok=True)
    # Resolved to absolute: the subprocess below runs with 'cwd=tmp' (the
    # batch's temporary directory), so a relative 'output_dir' (the default of
    # Settings.FASTA_OUTPUT_DIR) would resolve against THAT directory rather
    # than pipeline.py's -- the same real bug confirmed in algpred_engine.py,
    # see its inline docstring.
    raw_csv_path = (output_dir / f"{filename_prefix}toxinpred_raw.csv").resolve()

    with tempfile.TemporaryDirectory(prefix="toxinpred_") as tmp:
        fasta_path = Path(tmp) / "candidates.fasta"
        with fasta_path.open("w", encoding="utf-8") as fh:
            for i, seq in enumerate(input_seqs):
                fh.write(f">candidate_{i}\n{seq}\n")

        cmd = launcher + [
            "-i", str(fasta_path), "-o", str(raw_csv_path),
            "-t", str(threshold), "-d", "2",
        ]
        if model == 2:
            cmd += ["-m", "2"]
        logger.info("Running ToxinPred2 locally: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True,
                            timeout=Settings.TOXINPRED2_TIMEOUT_SECONDS, cwd=tmp)
        except subprocess.CalledProcessError as exc:
            raise EngineExecutionError(
                f"ToxinPred2 finished with exit code {exc.returncode}: {(exc.stderr or '<no stderr>')[:2000]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise EngineExecutionError(f"ToxinPred2 exceeded the time limit of {Settings.TOXINPRED2_TIMEOUT_SECONDS}s.") from exc

    if not raw_csv_path.is_file():
        raise EngineExecutionError(f"ToxinPred2 finished without error but did not write the expected CSV at '{raw_csv_path}'.")

    raw = pd.read_csv(raw_csv_path)
    result = _parse_raw(raw, input_seqs, model)

    if padded:
        result = result.iloc[: len(sequences)]

    return result[columns].reset_index(drop=True)


def print_toxicity_report(report_df: pd.DataFrame) -> None:
    """Print the toxicity report: analogous to ``algpred_engine.print_allergenicity_report``."""
    if report_df.empty:
        print("There are no candidate sequences whose toxicity could be evaluated.")
        return

    columns = [
        Column("ML_Score", lambda r: f"{r.toxinpred_score:.4f}", 12, ">"),
        Column("Verdict", lambda r: r.toxinpred_verdict, 16, ">"),
    ]
    print_fixed_width_table(report_df.itertuples(index=False), columns)

    n_toxin = int((report_df["toxinpred_verdict"] == "Toxin").sum())
    n_non_toxin = int((report_df["toxinpred_verdict"] == "Non-Toxin").sum())
    print(f"\nToxicity summary: {n_non_toxin} non-toxic / {n_toxin} potentially toxic.")
