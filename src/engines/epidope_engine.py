"""Phase 2 (second engine, local) + Phase 3 antigenicity prediction via EpiDope.

The same architectural pattern as ``bepipred_engine.py`` (see the ADR there): this
class is a pure ``subprocess`` wrapper over the official EpiDope CLI
(https://github.com/rnajena/EpiDope, an actively maintained fork, MIT
licence), without any network call at inference time: the model weights
and the ELMo embeddings come packaged in the repo itself
(``epidope/epidope_weights``, ``epidope/elmo_settings``).

The key difference with respect to BepiPred: EpiDope is open source and installable
via conda without an academic request, but it pins a very old dependency
stack (Python 3.6, TensorFlow 1.13, Keras 2.3, PyTorch 0.4, AllenNLP 0.7.2
for ELMo embeddings) that is incompatible with the rest of the pipeline. It therefore
requires a dedicated conda environment created EXACTLY with the repo's
official ``epidope.yml`` (``EPIDOPE_CONDA_PREFIX``, by default ``.conda-epidope/``
at the project root, the same role as ``.venv-bepipred``), invoked via
``conda run`` (or directly via ``EPIDOPE_BIN`` if one prefers to point at an
already resolved executable, bypassing conda).

EpiDope's output format was confirmed by reading its official source code
(``epidope/epidope2.py::output_results``): for each input sequence it
writes its own CSV in ``<outdir>/epidope/<accession>.csv`` with the columns
``position``, ``aminoacid`` and ``score`` (raw per-residue scores, 1-indexed).
This class concatenates those per-accession CSVs into a single raw
DataFrame, IGNORING the summary files that EpiDope itself
generates (``predicted_epitopes.csv``, ``predicted_epitopes_sliced.faa``,
HTML plots): Phase 3 (``extract_epitopes``) redoes the region mapping
locally with the same sliding window as ``bepipred_engine.py``,
reused from ``src.engines.epitope_mapping``.
"""

import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from src.config.settings import Settings
from src.engines.base_engine import BaseEngine
from src.engines.epitope_mapping import extract_epitope_regions
from src.engines.epitope_mapping import print_epitope_table as _print_epitope_table
from src.utils.exceptions import EpidopeExecutionError
from src.utils.logger_config import setup_logger
from src.utils.resource_limits import memory_limit_preexec_fn

logger = setup_logger(__name__)

# Column names specific to this engine (deliberately different from
# BepiPred's: the two engines' scores are NOT comparable in scale, see
# Settings.EPIDOPE_THRESHOLD).
ACCESSION_COLUMN = "Accession"
RESIDUE_COLUMN = "Residue"
SCORE_COLUMN = "EpiDope score"

# Columns confirmed empirically in <outdir>/epidope/<accession>.csv
# (see epidope/epidope2.py::output_results, line `outfile6.write('position\\taminoacid\\tscore\\n')`).
_RAW_COLUMNS = ("position", "aminoacid", "score")


class EpidopeEngine(BaseEngine[str, pd.DataFrame]):
    """Run EpiDope LOCALLY (subprocess through conda run) for each input FASTA.

    For raw inference only: it applies no region-mapping threshold here
    (EpiDope does apply its own ``-t`` internally for its summary files, which
    this engine ignores) beyond what the CLI strictly requires. See
    :func:`extract_epitopes` for Phase 3's local filtering.
    """

    def __init__(
        self,
        conda_prefix: Path = Settings.EPIDOPE_CONDA_PREFIX,
        conda_env_name: str = Settings.EPIDOPE_CONDA_ENV,
        epidope_bin: str = Settings.EPIDOPE_BIN,
    ):
        self._conda_prefix = Path(conda_prefix)
        self._conda_env_name = conda_env_name
        self._epidope_bin = epidope_bin

    def _resolved_bin_path(self) -> Optional[Path]:
        """The resolved path to the ``epidope`` executable, only when it is verifiable in advance.

        If ``-n <env>`` is used (an environment by name rather than by path
        prefix), there is no local path to check before invoking ``conda
        run``: in that case it returns ``None`` and validation is delegated to
        the subprocess itself.
        """
        if self._epidope_bin:
            return Path(self._epidope_bin)
        if self._conda_env_name:
            return None
        return self._conda_prefix / "bin" / "epidope"

    def _validate_installation(self) -> None:
        """Check that EpiDope's local environment is installed and reachable.

        Raises:
            EpidopeExecutionError: With complete installation instructions
                (EpiDope requires no academic licence, unlike
                BepiPred/NetMHCIIpan) if the executable is not found.
        """
        bin_path = self._resolved_bin_path()
        if bin_path is not None and not bin_path.is_file():
            raise EpidopeExecutionError(
                f"The local EpiDope installation was not found at '{bin_path}'. "
                "Unlike BepiPred-3.0 and NetMHCIIpan-4.3, EpiDope is open "
                f"source (MIT licence, {Settings.EPIDOPE_DOWNLOAD_URL}) and needs no "
                "academic request: install it in a dedicated conda environment with the "
                "repo's official 'epidope.yml' (do NOT install the packages by hand: "
                "resolving that stack is fragile and, version by version, can end in "
                "an inconsistent environment):\n"
                f"  git clone {Settings.EPIDOPE_DOWNLOAD_URL}.git /tmp/EpiDope\n"
                f"  conda env create -f /tmp/EpiDope/epidope.yml -p {self._conda_prefix}\n"
                "See README.md - Installation section. If it is already installed somewhere "
                "else, point EPIDOPE_CONDA_PREFIX (by path prefix), "
                "EPIDOPE_CONDA_ENV (by environment name) or EPIDOPE_BIN (the executable "
                "itself) at that installation."
            )

    def _build_command(self, extra_args: List[str]) -> List[str]:
        """Resolve the command to run, avoiding ``conda run`` wherever possible.

        ``conda run --no-capture-output`` proved unreliable with stdout and
        stderr captured through a pipe
        (``subprocess.run(capture_output=True)``, our case): EpiDope generated
        all its output artefacts correctly, yet ``conda run`` reported,
        intermittently, a non-zero exit code (a spurious failure, apparently a
        race between ``conda run``'s asynchronous wrapper and the child
        processes EpiDope launches through ``multiprocessing`` in its plotting
        phase). The ``epidope`` executable conda installs at
        ``<prefix>/bin/epidope`` is a self-contained shim (with a shebang
        pointing at the environment's own python): it can be invoked directly
        without going through ``conda run`` at all, which is what we do by
        default when it resolves by path prefix. ``conda run -n <env>`` is
        used only when an environment is configured by NAME
        (``EPIDOPE_CONDA_ENV``), where no file path can be resolved in
        advance.
        """
        if self._epidope_bin:
            return [self._epidope_bin] + extra_args
        if self._conda_env_name:
            return ["conda", "run", "--no-capture-output", "-n", self._conda_env_name, "epidope"] + extra_args
        return [str(self._conda_prefix.resolve() / "bin" / "epidope")] + extra_args

    def run(self, items: Sequence[str], output_dir: Optional[Path] = None) -> List[pd.DataFrame]:
        """Run EpiDope locally over each FASTA path in ``items``.

        Args:
            items: Local paths to the FASTA files to process.
            output_dir: Directory in which to save the raw artefacts EpiDope
                generates for each FASTA of ``items`` (one subdirectory per
                ``stem``). If ``None``, it uses ``Settings.EPIDOPE_OUTPUT_DIR``.

        Returns:
            A list of DataFrames holding the raw per-residue scores (one row
            per residue, with the columns ``Accession`` / ``Residue`` /
            ``EpiDope score``), in the same order as ``items``, without any
            filtering.

        Raises:
            EpidopeExecutionError: If the local installation does not exist,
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

        result_dir = result_dir or (Settings.EPIDOPE_OUTPUT_DIR / fasta.stem)
        result_dir.mkdir(parents=True, exist_ok=True)

        cmd = self._build_command(
            ["-i", str(fasta.resolve()), "-o", str(result_dir.resolve()), "-t", str(Settings.EPIDOPE_THRESHOLD)]
        )

        logger.info("Running EpiDope locally for '%s': %s", fasta.name, " ".join(cmd))
        try:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=Settings.EPIDOPE_TIMEOUT_SECONDS,
                preexec_fn=memory_limit_preexec_fn(Settings.EPIDOPE_MAX_MEMORY_MB),
            )
        except subprocess.CalledProcessError as exc:
            raise EpidopeExecutionError(
                f"EpiDope finished with exit code {exc.returncode} for '{fasta.name}'. "
                f"stderr: {(exc.stderr or '<empty>')[:2000]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise EpidopeExecutionError(
                f"EpiDope exceeded the {Settings.EPIDOPE_TIMEOUT_SECONDS}s time limit "
                f"for '{fasta.name}'. Raise EPIDOPE_TIMEOUT_SECONDS if the sequence is very "
                "long or the hardware is slow (CPU vs GPU)."
            ) from exc

        return self._load_raw_scores(result_dir)

    @staticmethod
    def _load_raw_scores(result_dir: Path) -> pd.DataFrame:
        """Concatenate the per-accession CSVs EpiDope writes in ``<result_dir>/epidope/``."""
        per_gene_dir = result_dir / "epidope"
        csv_files = sorted(per_gene_dir.glob("*.csv"))
        if not csv_files:
            found = sorted(p.name for p in result_dir.rglob("*") if p.is_file())
            raise EpidopeExecutionError(
                f"No per-accession score CSV was found at '{per_gene_dir}'. "
                f"Files produced by EpiDope: {found or '<none>'}."
            )

        frames = []
        for csv_path in csv_files:
            df = pd.read_csv(csv_path, sep="\t")
            missing = set(_RAW_COLUMNS) - set(df.columns)
            if missing:
                raise EpidopeExecutionError(
                    f"The output CSV '{csv_path}' does not hold the confirmed columns "
                    f"{sorted(missing)}. Columns found: {list(df.columns)}."
                )
            df = df.sort_values("position").reset_index(drop=True)
            df.insert(0, ACCESSION_COLUMN, csv_path.stem)
            frames.append(df)

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.rename(columns={"aminoacid": RESIDUE_COLUMN, "score": SCORE_COLUMN})
        return combined[[ACCESSION_COLUMN, RESIDUE_COLUMN, SCORE_COLUMN]]


def extract_epitopes(
    raw_scores_df: pd.DataFrame,
    threshold: float = Settings.EPIDOPE_THRESHOLD,
    min_length: int = Settings.EPIDOPE_MIN_EPITOPE_LENGTH,
    window_size: int = Settings.EPIDOPE_WINDOW_SIZE,
    max_gap_residues: int = Settings.EPIDOPE_MAX_GAP_RESIDUES,
) -> pd.DataFrame:
    """Phase 3 (EpiDope): map epitope regions with the same sliding window as BepiPred.

    Logic identical to ``bepipred_engine.extract_epitopes`` (see
    ``src.engines.epitope_mapping.extract_epitope_regions`` for the shared
    algorithm), applied to EpiDope's raw scores. The default threshold
    (``Settings.EPIDOPE_THRESHOLD`` = 0.818) is EpiDope's own and is NOT
    comparable in scale to BepiPred's (0.1512): each engine keeps its own
    threshold and its own window parameters.

    Returns:
        A DataFrame with one row per epitope region: ``accession``, ``start``,
        ``end``, ``length``, ``mean_score``, ``max_score`` and ``sequence``.
    """
    missing = {ACCESSION_COLUMN, SCORE_COLUMN} - set(raw_scores_df.columns)
    if missing:
        raise EpidopeExecutionError(
            f"The input DataFrame does not hold the required columns {sorted(missing)}. "
            f"Columns found: {list(raw_scores_df.columns)}."
        )

    return extract_epitope_regions(
        raw_scores_df,
        accession_col=ACCESSION_COLUMN,
        score_col=SCORE_COLUMN,
        residue_col_candidates=(RESIDUE_COLUMN,),
        threshold=threshold,
        min_length=min_length,
        window_size=window_size,
        max_gap_residues=max_gap_residues,
    )


def print_epitope_table(epitopes_df: pd.DataFrame) -> None:
    """Print the final table of filtered epitopes (EpiDope) to the console."""
    _print_epitope_table(
        epitopes_df,
        empty_message="No epitopes (EpiDope) above the threshold and the minimum length were found.",
    )
