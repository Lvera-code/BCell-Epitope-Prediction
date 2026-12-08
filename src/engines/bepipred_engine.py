"""Phase 2 (local) + Phase 3 (local) antigenicity prediction via BepiPred-3.0.

ADR: pivot to 100% local execution
------------------------------------
The strategy via BioLib (API/cloud) was definitively abandoned: under public
load, the cold starts of the underlying ESM-2 containers proved
impractical (requests that did not complete even after roughly 1h of waiting).
BepiPred-3.0 is now executed as a local subprocess against the official
source code downloaded manually by the user (DTU Health Tech academic
licence, see ``Settings.BEPIPRED_DOWNLOAD_URL``). Neither the ``requests``
library nor any network call is used: this module is purely a
``subprocess.run`` wrapper over ``bepipred3_CLI.py``.

The resulting division of responsibilities:

* Phase 2 (``BepiPredEngine``, this class): invokes the local BepiPred-3.0 CLI
  with ``subprocess.run``, without applying any filtering. It returns the raw
  DataFrame of per-residue scores read from ``raw_output.csv``.
* Phase 3 (``extract_epitopes``): all the business logic (gap-tolerant
  sliding window, threshold, minimum length) runs locally over
  that DataFrame, without depending on the prediction files that
  BepiPred itself generates (``Bcell_epitope_preds.fasta``, etc.), which are ignored.

The raw CSV columns were confirmed by reading the official source code
(``bp3/bepipred3.py::create_csvfile``): ``Accession``, ``Residue`` and
``BepiPred-3.0 score`` (plus a linear score column that is not used here).

Configurable paths: no path to the BepiPred package is hardcoded in this
module. Everything is resolved from ``Settings`` (environment variables with
sensible defaults), see ``src/config/settings.py``.
"""

import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from src.config.settings import Settings
from src.engines.base_engine import BaseEngine
from src.engines.epitope_mapping import extract_epitope_regions
from src.engines.epitope_mapping import print_epitope_table as _print_epitope_table
from src.utils.exceptions import BepiPredExecutionError
from src.utils.logger_config import setup_logger
from src.utils.resource_limits import memory_limit_preexec_fn

logger = setup_logger(__name__)

# Columns confirmed empirically in BepiPred-3.0's real raw_output.csv (see the
# ADR above). If a future version of BepiPred changes the schema,
# `_load_raw_scores` fails with an error listing the real columns found rather
# than an opaque KeyError.
ACCESSION_COLUMN = "Accession"
SCORE_COLUMN = "BepiPred-3.0 score"

# Residue column name confirmed in the official source code
# (bp3/bepipred3.py::create_csvfile). Alternatives are kept as a best-effort
# fallback in case a future version renames the column.
RESIDUE_COLUMN_CANDIDATES = ("Residue", "residue", "Residues", "AA", "aa")


class BepiPredEngine(BaseEngine[str, pd.DataFrame]):
    """Run BepiPred-3.0 LOCALLY (subprocess) for each input FASTA.

    For raw inference only: it applies neither threshold nor top_n here beyond
    what the CLI strictly requires (see :func:`extract_epitopes` for Phase 3's
    local filtering).

    Environment validation: before launching the subprocess it checks that the
    ``bepipred3_CLI.py`` script exists in ``Settings.BEPIPRED_HOME``. If it is
    not present, :class:`BepiPredExecutionError` is raised with a clear
    message (including the official download link) rather than letting the
    process collapse with an opaque ``FileNotFoundError``.
    """

    def __init__(
        self,
        bepipred_home: Path = Settings.BEPIPRED_HOME,
        cli_script_name: str = Settings.BEPIPRED_CLI_SCRIPT_NAME,
        python_bin: str = Settings.BEPIPRED_PYTHON_BIN,
    ):
        self._bepipred_home = Path(bepipred_home)
        self._cli_script = self._bepipred_home / cli_script_name
        self._python_bin = python_bin

    @property
    def cli_script(self) -> Path:
        """The resolved path to the local installation's ``bepipred3_CLI.py`` script."""
        return self._cli_script

    @property
    def python_bin(self) -> str:
        """The Python interpreter configured to invoke BepiPred's CLI."""
        return self._python_bin

    def _validate_installation(self) -> None:
        """Check that BepiPred-3.0's local CLI is installed and reachable.

        Raises:
            BepiPredExecutionError: With an actionable message (including the
                official download link) if the script does not exist. This is
                the only way this class reports a missing installation: it
                never lets a raw ``FileNotFoundError`` escape.
        """
        if not self._cli_script.is_file():
            raise BepiPredExecutionError(
                "The local BepiPred-3.0 installation was not found at "
                f"'{self._cli_script}'. Because of academic licence restrictions, "
                "DTU Health Tech does not allow the source code to be redistributed: you have "
                "to download it by hand from "
                f"{Settings.BEPIPRED_DOWNLOAD_URL} , unpack it at the project root "
                "as 'bepipred-3.0b.src/' (or point the BEPIPRED_HOME environment "
                "variable at its location) and try again. "
                "See README.md - Installation section."
            )

    def run(self, items: Sequence[str], output_dir: Optional[Path] = None) -> List[pd.DataFrame]:
        """Run BepiPred-3.0 locally over each FASTA path in ``items``.

        Args:
            items: Local paths to the FASTA files to process.
            output_dir: Directory in which to save the raw artefacts
                BepiPred-3.0 generates for each FASTA of ``items`` (one
                subdirectory per ``stem``). If ``None``, it uses
                ``Settings.BEPIPRED_OUTPUT_DIR``.

        Returns:
            A list of DataFrames holding the raw per-residue scores (one row
            per residue, with at least the columns ``Accession`` /
            ``BepiPred-3.0 score``), in the same order as ``items``, without
            any filtering.

        Raises:
            BepiPredExecutionError: If the local installation does not exist,
                the subprocess fails, it exceeds the timeout, or the output is
                not in the expected format.
        """
        self._validate_installation()

        return [
            self._run_single(
                fasta_path,
                result_dir=(output_dir / Path(fasta_path).stem) if output_dir else None,
            )
            for fasta_path in items
        ]

    def _run_single(self, fasta_path: str, result_dir: Optional[Path] = None) -> pd.DataFrame:
        fasta = Path(fasta_path)
        if not fasta.is_file():
            raise FileNotFoundError(f"The input FASTA was not found: {fasta}")

        result_dir = result_dir or (Settings.BEPIPRED_OUTPUT_DIR / fasta.stem)
        result_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            self._python_bin, str(self._cli_script.resolve()),
            "-i", str(fasta.resolve()),
            "-o", str(result_dir.resolve()),
            "-pred", Settings.BEPIPRED_PRED_MODE,
            "-t", str(Settings.BEPIPRED_THRESHOLD),
        ]

        logger.info("Running BepiPred-3.0 locally for '%s': %s", fasta.name, " ".join(cmd))
        try:
            subprocess.run(
                cmd,
                cwd=str(self._bepipred_home),
                check=True,
                capture_output=True,
                text=True,
                timeout=Settings.BEPIPRED_TIMEOUT_SECONDS,
                preexec_fn=memory_limit_preexec_fn(Settings.BEPIPRED_MAX_MEMORY_MB),
            )
        except subprocess.CalledProcessError as exc:
            raise BepiPredExecutionError(
                f"BepiPred-3.0 finished with exit code {exc.returncode} for '{fasta.name}'. "
                f"stderr: {(exc.stderr or '<empty>')[:2000]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise BepiPredExecutionError(
                f"BepiPred-3.0 exceeded the {Settings.BEPIPRED_TIMEOUT_SECONDS}s time limit "
                f"for '{fasta.name}'. Raise BEPIPRED_TIMEOUT_SECONDS if the sequence is very long "
                "or the hardware is slow (CPU vs GPU)."
            ) from exc

        csv_path = self._locate_raw_output(result_dir)
        return self._load_raw_scores(csv_path)

    @staticmethod
    def _locate_raw_output(result_dir: Path) -> Path:
        """Locate the raw score CSV among the generated artefacts.

        It first tries the name the official source code uses
        (``Settings.BEPIPRED_RAW_OUTPUT_FILENAME``). If a future version of
        BepiPred renames it, it falls back to any ``.csv`` present and logs
        that, so the deviation is on record.
        """
        primary = list(result_dir.rglob(Settings.BEPIPRED_RAW_OUTPUT_FILENAME))
        if primary:
            return primary[0]

        candidates = sorted(result_dir.rglob("*.csv"))
        if not candidates:
            found = sorted(p.name for p in result_dir.rglob("*") if p.is_file())
            raise BepiPredExecutionError(
                f"No output CSV was found at '{result_dir}'. "
                f"Files produced by BepiPred-3.0: {found or '<none>'}."
            )

        logger.warning(
            "'%s' was not found at '%s'; '%s' is used as a fallback. "
            "Check whether this BepiPred version renamed the output file.",
            Settings.BEPIPRED_RAW_OUTPUT_FILENAME,
            result_dir,
            candidates[0].name,
        )
        return candidates[0]

    @staticmethod
    def _load_raw_scores(csv_path: Path) -> pd.DataFrame:
        df = pd.read_csv(csv_path)

        missing = {ACCESSION_COLUMN, SCORE_COLUMN} - set(df.columns)
        if missing:
            raise BepiPredExecutionError(
                f"The output CSV '{csv_path}' does not hold the confirmed columns "
                f"{sorted(missing)}. Columns found: {list(df.columns)}."
            )
        return df


def extract_epitopes(
    raw_scores_df: pd.DataFrame,
    threshold: float = Settings.BEPIPRED_THRESHOLD,
    min_length: int = Settings.BEPIPRED_MIN_EPITOPE_LENGTH,
    window_size: int = Settings.BEPIPRED_WINDOW_SIZE,
    max_gap_residues: int = Settings.BEPIPRED_MAX_GAP_RESIDUES,
) -> pd.DataFrame:
    """Phase 3: map epitope regions with a gap-tolerant sliding window.

    Entirely local logic. Each residue's position is derived from the order of
    the rows within each ``Accession`` (1-indexed) rather than from a position
    column.

    The algorithm (per ``Accession``, with a window step of 1 residue):

    1. For each position, it evaluates the window of ``window_size`` residues
       starting there: it is "valid" if at most ``max_gap_residues``
       individual residues fall below ``threshold`` AND the mean score of the
       whole window is ``>= threshold``. This keeps a single weak residue from
       discarding a real epitope (unlike requiring ALL ``window_size``
       residues to be above the threshold).
    2. Valid windows that overlap or are adjacent are merged into a single
       continuous antigenic region.
    3. Each merged region is reported as an epitope if its final length is
       ``>= min_length`` (with ``mean_score``/``max_score`` computed over
       every residue of the merged region, not only the originating window).

    Args:
        raw_scores_df: The raw DataFrame returned by ``BepiPredEngine.run``.
        threshold: Minimum score (inclusive) for a residue or a window to be
            considered part of a candidate epitope.
        min_length: Minimum length (in residues) for a merged region to be
            reported as an epitope.
        window_size: Size of the sliding window (the minimum B-cell
            recognition footprint; 9 aa by default).
        max_gap_residues: Maximum number of residues below ``threshold``
            tolerated inside one window.

    Returns:
        A DataFrame with one row per epitope region: ``accession``, ``start``,
        ``end``, ``length``, ``mean_score``, ``max_score`` and ``sequence``
        (empty if the residue column could not be resolved).
    """
    missing = {ACCESSION_COLUMN, SCORE_COLUMN} - set(raw_scores_df.columns)
    if missing:
        raise BepiPredExecutionError(
            f"The input DataFrame does not hold the required columns {sorted(missing)}. "
            f"Columns found: {list(raw_scores_df.columns)}."
        )

    return extract_epitope_regions(
        raw_scores_df,
        accession_col=ACCESSION_COLUMN,
        score_col=SCORE_COLUMN,
        residue_col_candidates=RESIDUE_COLUMN_CANDIDATES,
        threshold=threshold,
        min_length=min_length,
        window_size=window_size,
        max_gap_residues=max_gap_residues,
    )


def print_epitope_table(epitopes_df: pd.DataFrame) -> None:
    """Print the final table of filtered epitopes (BepiPred-3.0) to the console."""
    _print_epitope_table(
        epitopes_df,
        empty_message="No epitopes above the threshold and the minimum length were found.",
    )
