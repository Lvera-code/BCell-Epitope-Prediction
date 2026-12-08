"""Intrinsic antigenicity of the construct via LOCAL IApred (dedicated venv, pure subprocess).

A 100% local wrapper over ``IApred.py`` (Miles et al. 2025,
github.com/sebamiles/IApred, open source), the same pattern as
``netcleave_engine.py``. A replacement for VaxiJen: VaxiJen (the historical
reference tool for "whole-protein antigenicity") is NOT
open-source, has no downloadable standalone binary and no documented public
API for programmatic use, and was explicitly discarded. IApred is
the only open-source/local alternative published specifically to
fill that gap.

Unlike the Phase 2 engines (BepiPred/EpiDope/DiscoTope/ScanNet,
which score antigenicity PER RESIDUE in order to locate epitopes), IApred
scores the COMPLETE sequence in one pass (an SVM over aggregated
physicochemical features, without PyTorch/TensorFlow), which is exactly the question
needed in Phase 8 ("is this construct antigenic as a whole"), not
"where are the epitopes inside it".

Installation details (not documented in the repo itself):

1. ``models_folder = "models"`` in ``IApred.py`` is a RELATIVE path
   resolved against the process CWD, not against the script's location.
   The subprocess is therefore always invoked with ``cwd=Settings.IAPRED_HOME`` (the root
   of the clone), for the same reason as ``discotope_engine.py``/``netcleave_engine.py``.
2. The repo's ``requirements.txt`` is INCOMPLETE: it declares
   ``numpy``/``biopython``/``scikit-learn==1.5.2``/``joblib``/``scipy``
   (plus ``imbalanced-learn`` commented out) but ``functions.py`` also
   imports, without declaring them anywhere, ``imbalanced-learn``,
   ``matplotlib`` and ``seaborn`` at module top level, so without installing them
   manually the import fails with ``ModuleNotFoundError`` before reaching
   any execution.
3. ``main()`` in ``IApred.py`` calls ``check_and_install_dependencies()``
   at startup, which could in theory trigger a network ``pip install`` if
   ``numpy``/``Bio``/``sklearn``/``joblib`` are missing (note that this list does NOT include
   ``imbalanced-learn``/``matplotlib``/``seaborn``, see point 2). With this
   project's venv already complete (all 7 packages installed), that branch never
   executes, but if the venv is ever reinstalled without completing
   point 2, the real risk is a
   ``ModuleNotFoundError``, not a silent network call (the list
   checked by that function does not cover the 3 missing dependencies).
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

_OUTPUT_COLUMNS = ["sequence", "iapred_score", "iapred_category"]


def _resolve_binary() -> Path:
    """Check that IApred's interpreter, script and models directory exist."""
    python_bin = Path(Settings.IAPRED_PYTHON_BIN)
    home = Path(Settings.IAPRED_HOME)
    script = home / Settings.IAPRED_SCRIPT_NAME
    if not python_bin.is_file():
        raise EngineExecutionError(
            f"The Python interpreter of the IApred venv was not found at '{python_bin}'. "
            "See README.md (Section 14) or point IAPRED_PYTHON_BIN at the right location."
        )
    if not script.is_file():
        raise EngineExecutionError(
            f"The 'IApred.py' script was not found at '{script}'. "
            "See README.md (Section 14) or point IAPRED_HOME at the clone's right location."
        )
    if not (home / "models").is_dir():
        raise EngineExecutionError(
            f"IApred's 'models/' folder was not found at '{home}'. "
            "This clone must ship the weights bundled (see 'git clone https://github.com/sebamiles/IApred.git')."
        )
    return script


def predict_intrinsic_antigenicity(sequences: List[str], output_dir: Path, filename_prefix: str = "") -> pd.DataFrame:
    """Assess each complete sequence's intrinsic antigenicity with local IApred.

    Args:
        sequences: Sequences to evaluate (typically a single construct
            assembled in Phase 8, though it accepts any batch, without the
            batch-size-of-1 bug AlgPred2 and ToxinPred2 do have). Empty ->
            empty DataFrame.
        output_dir: Directory in which to persist the raw CSV IApred returns.
        filename_prefix: Prefix (typically ``f"{input_stem}_"``) for the raw CSV.

    Returns:
        A DataFrame with the columns ``sequence``, ``iapred_score`` (roughly
        in the range -3 to +3, see the script itself) and
        ``iapred_category`` (``'Low'``/``'Moderate'``/``'High'``, IApred's
        raw text).

    Raises:
        EngineExecutionError: If the venv or the script is not installed, the
            subprocess fails or exceeds the timeout, or the output CSV is not
            in the expected format.
    """
    if not sequences:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    script = _resolve_binary()
    output_dir.mkdir(parents=True, exist_ok=True)
    # Resolved to absolute: the subprocess below runs with
    # 'cwd=Settings.IAPRED_HOME', so a relative 'output_dir' (the default of
    # Settings.FASTA_OUTPUT_DIR) would resolve against THAT directory rather
    # than pipeline.py's -- the same real bug confirmed in algpred_engine.py,
    # see its inline docstring.
    raw_csv_path = (output_dir / f"{filename_prefix}iapred_raw.csv").resolve()

    with tempfile.TemporaryDirectory(prefix="iapred_") as tmp:
        fasta_path = Path(tmp) / "candidates.fasta"
        with fasta_path.open("w", encoding="utf-8") as fh:
            for i, seq in enumerate(sequences):
                fh.write(f">candidate_{i}\n{seq}\n")

        cmd = [
            Settings.IAPRED_PYTHON_BIN, str(script),
            str(fasta_path), str(raw_csv_path), "-v",
        ]
        logger.info("Running IApred locally: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True,
                            timeout=Settings.IAPRED_TIMEOUT_SECONDS, cwd=Settings.IAPRED_HOME)
        except subprocess.CalledProcessError as exc:
            raise EngineExecutionError(
                f"IApred finished with exit code {exc.returncode}: {(exc.stderr or '<no stderr>')[:2000]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise EngineExecutionError(f"IApred exceeded the time limit of {Settings.IAPRED_TIMEOUT_SECONDS}s.") from exc

        if not raw_csv_path.is_file():
            raise EngineExecutionError(f"IApred finished without error but did not write the expected CSV at '{raw_csv_path}'.")

        raw = pd.read_csv(raw_csv_path)

    expected_cols = {"Header", "Sequence_Length", "Intrinsic_Antigenicity_Score", "Antigenicity_Category"}
    if not expected_cols.issubset(raw.columns):
        raise EngineExecutionError(
            f"The CSV format of IApred does not match what was expected. Columns found: {list(raw.columns)}."
        )
    if len(raw) != len(sequences):
        raise EngineExecutionError(
            f"IApred returned {len(raw)} row(s), {len(sequences)} were expected (one per input sequence)."
        )

    # A real IApred bug/limitation verified empirically (IApred.py, line about
    # 116): for sequences of FEWER than 20 aa it computes nothing -- it writes
    # the literal text 'Sequence too short' in the score column (rather than a
    # number) and 'N/A' in the category column. Without this coercion, a
    # consumer that assumes 'iapred_score' is always numeric (such as
    # ``print_iapred_report``, which formats with ``:.4f``) blows up. It is
    # detected with ``pd.to_numeric(errors='coerce')`` -> NaN, and the lost
    # category (pandas has already read it as NaN: 'N/A' is an NA token
    # recognized by default in ``pd.read_csv``) is replaced by an explicit
    # message rather than leaving a silent, unexplained NaN.
    scores = pd.to_numeric(raw["Intrinsic_Antigenicity_Score"], errors="coerce")
    categories = raw["Antigenicity_Category"].tolist()
    too_short_mask = scores.isna()
    categories = [
        "Not evaluated (sequence < 20 aa)" if is_short and pd.isna(cat) else cat
        for is_short, cat in zip(too_short_mask, categories)
    ]

    result = pd.DataFrame(
        {
            "sequence": sequences,
            "iapred_score": scores.tolist(),
            "iapred_category": categories,
        }
    )
    return result[_OUTPUT_COLUMNS]


def print_iapred_report(report_df: pd.DataFrame) -> None:
    """Print the construct's intrinsic antigenicity report."""
    if report_df.empty:
        print("There are no candidate sequences whose antigenicity could be evaluated.")
        return

    columns = [
        Column("Score", lambda r: f"{r.iapred_score:.4f}" if pd.notna(r.iapred_score) else "-", 10, ">"),
        Column("Category", lambda r: r.iapred_category, 30, ">"),
    ]
    print_fixed_width_table(report_df.itertuples(index=False), columns)

    category = report_df.iloc[0]["iapred_category"]
    score = report_df.iloc[0]["iapred_score"]
    score_txt = f"{score:.4f}" if pd.notna(score) else "-"
    print(f"\nAntigenicity summary: {category} (score {score_txt}).")
