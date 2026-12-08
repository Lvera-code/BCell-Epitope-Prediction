"""Phase 2 (structural engine 2/2, local) antigenicity prediction via ScanNet.

The same architectural pattern as ``discotope_engine.py``: a pure
``subprocess`` wrapper over the official ScanNet CLI
(https://github.com/jertubiana/ScanNet), without any network call at
inference time. ``TIn`` is a path to a single-chain PDB (see
``StructureRecord.chain_pdb_path`` in ``src.utils.structure_parser``, for the
same reason as DiscoTope-3.0: to avoid ambiguity about which chain each
output file corresponds to).

Dual runtime (``Settings.SCANNET_RUNTIME``):

* ``'venv'``: an isolated ``.venv-scannet`` environment (an old stack: Python
  3.6.12, TensorFlow/Keras, the same reason as EpiDope for requiring a
  dedicated environment), invoking ``predict_bindingsites.py`` directly.
* ``'docker'`` (default): invokes the official ``jertubiana/scannet`` image via
  ``docker run``, mounting the input PDB and ``output_dir`` as volumes.
  It avoids having to resolve the old stack manually.

ADR: the Docker runtime, validated against a real PDB
------------------------------------------------
Both runtimes were installed and run against a real PDB. For
Docker: ``docker pull jertubiana/scannet`` + ``docker inspect`` confirm
that the official image's ``WORKDIR`` is effectively ``/ScanNet``
(the default of ``Settings.SCANNET_DOCKER_WORKDIR``, with no adjustment needed),
that both ``python`` and ``python3`` resolve to the correct interpreter
(3.6.12) inside the image, and that both runtimes produce results
IDENTICAL byte for byte over the same PDB. If the official image changes its
layout in the future,
``_validate_installation`` will fail clearly (container does not start /
script not found) instead of silently producing an
incorrect result.

Prediction mode: ALWAYS ``--mode epitope --noMSA``. ``--noMSA`` is
deliberate and not configurable: the MSA mode requires a local sequence
database (UniRef30) plus HH-blits installed, a heavy dependency that
breaks this pipeline's ADR ("100% local, without additional heavy
infrastructure"); ScanNet documents the mode without MSA as "less accurate, faster", a
trade-off accepted here in exchange for staying within that ADR.
"""

import glob
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from src.config.settings import Settings
from src.engines.base_engine import BaseEngine
from src.engines.epitope_mapping import extract_epitope_regions
from src.engines.epitope_mapping import print_epitope_table as _print_epitope_table
from src.utils.exceptions import ScanNetExecutionError
from src.utils.logger_config import setup_logger
from src.utils.resource_limits import memory_limit_preexec_fn

logger = setup_logger(__name__)

ACCESSION_COLUMN = "Accession"
RESIDUE_COLUMN = "Residue"
SCORE_COLUMN = "ScanNet score"

# Columns confirmed by reading the official source code
# (predict_bindingsites.py::write_predictions): 'Model,Chain,Residue Index,
# Sequence,Binding site probability'. Only 'Sequence' and 'Binding site
# probability' are used here; 'Residue Index'/'Chain' are ignored in favour of
# the row order (the same positional criterion as the rest of the pipeline),
# and 'Model' is ignored (always the same epitope_noMSA model for this class).
_RAW_RESIDUE_COLUMN = "Sequence"
_RAW_SCORE_COLUMN = "Binding site probability"

_VALID_RUNTIMES = ("venv", "docker")


class ScanNetEngine(BaseEngine[str, pd.DataFrame]):
    """Run ScanNet LOCALLY (venv subprocess or Docker) for each single-chain PDB."""

    def __init__(
        self,
        runtime: str = Settings.SCANNET_RUNTIME,
        install_path: Path = Settings.SCANNET_INSTALL_PATH,
        python_bin: str = Settings.SCANNET_PYTHON_BIN,
        docker_image: str = Settings.SCANNET_DOCKER_IMAGE,
        docker_workdir: str = Settings.SCANNET_DOCKER_WORKDIR,
    ):
        if runtime not in _VALID_RUNTIMES:
            raise ScanNetExecutionError(
                f"SCANNET_RUNTIME='{runtime}' is not recognized (valid values: {_VALID_RUNTIMES})."
            )
        self._runtime = runtime
        self._install_path = Path(install_path)
        self._python_bin = python_bin
        self._docker_image = docker_image
        self._docker_workdir = docker_workdir

    def _validate_installation(self) -> None:
        """Check that the configured runtime (venv or Docker) is ready for use.

        Raises:
            ScanNetExecutionError: With complete installation instructions,
                which differ according to the configured runtime.
        """
        if self._runtime == "venv":
            python_path = Path(self._python_bin)
            script_path = self._install_path / "predict_bindingsites.py"
            if not python_path.is_file():
                raise ScanNetExecutionError(
                    f"The ScanNet Python interpreter was not found at '{python_path}'. "
                    f"ScanNet needs exactly Python 3.6.12 ({Settings.SCANNET_DOWNLOAD_URL}), which "
                    "no modern system ships preinstalled: the reproducible way to get it "
                    "is conda (not a plain venv, which has to start from an interpreter already "
                    "installed on the system):\n"
                    f"  git clone {Settings.SCANNET_DOWNLOAD_URL} {self._install_path}\n"
                    "  conda create -n scannet_env python=3.6.12 -y\n"
                    f"  conda run -n scannet_env pip install -r {self._install_path}/requirements.txt\n"
                    "Then point SCANNET_PYTHON_BIN at the 'python' of that conda environment (or of your own "
                    "venv/virtualenv if you obtained a Python 3.6.12 some other way). "
                    "See README.md - Installation section."
                )
            if not script_path.is_file():
                raise ScanNetExecutionError(
                    f"'{script_path}' was not found. Check that SCANNET_INSTALL_PATH "
                    f"('{self._install_path}') points at the clone of {Settings.SCANNET_DOWNLOAD_URL}."
                )
            return

        # runtime == 'docker'
        try:
            subprocess.run(
                ["docker", "info"], check=True, capture_output=True, text=True, timeout=30,
            )
        except FileNotFoundError as exc:
            raise ScanNetExecutionError(
                "The 'docker' binary is not installed or is not on PATH. Install Docker or "
                "switch SCANNET_RUNTIME to 'venv'."
            ) from exc
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise ScanNetExecutionError(
                "The Docker daemon is not responding ('docker info' failed). Check that Docker "
                "is running, or switch SCANNET_RUNTIME to 'venv'."
            ) from exc

        images = subprocess.run(
            ["docker", "images", "-q", self._docker_image], capture_output=True, text=True, timeout=30,
        )
        if not images.stdout.strip():
            raise ScanNetExecutionError(
                f"The Docker image '{self._docker_image}' has not been pulled locally. "
                f"Pull it with:\n  docker pull {self._docker_image}"
            )

    def run(self, items: Sequence[str], output_dir: Optional[Path] = None) -> List[pd.DataFrame]:
        """Run ScanNet locally (venv or Docker runtime) over each single-chain PDB.

        Args:
            items: Local paths to single-chain PDBs (see
                ``StructureRecord.chain_pdb_path``).
            output_dir: Directory in which to save the raw artefacts ScanNet
                generates for each PDB of ``items`` (one subdirectory per
                ``stem``). If ``None``, it uses ``Settings.SCANNET_OUTPUT_DIR``.

        Returns:
            A list of DataFrames holding the raw per-residue scores (the
            columns ``Accession``/``Residue``/``ScanNet score``), in the same
            order as ``items``, without any filtering.

        Raises:
            ScanNetExecutionError: If the configured runtime is not ready, the
                subprocess fails, it exceeds the timeout, or the output is not
                in the expected format.
        """
        self._validate_installation()

        return [
            self._run_single(
                pdb_path,
                result_dir=(output_dir / Path(pdb_path).stem) if output_dir else None,
            )
            for pdb_path in items
        ]

    def _run_single(self, pdb_path: str, result_dir: Optional[Path] = None) -> pd.DataFrame:
        pdb = Path(pdb_path)
        if not pdb.is_file():
            raise FileNotFoundError(f"The input PDB was not found: {pdb}")

        result_dir = result_dir or (Settings.SCANNET_OUTPUT_DIR / pdb.stem)
        result_dir.mkdir(parents=True, exist_ok=True)
        accession = pdb.stem

        cmd = self._build_command(pdb, result_dir, accession)
        # ScanNet resolves 'utilities/paths.py::model_folder' (and the repo's
        # other paths) relative to the process's working directory
        # ('library_folder' = '' in that file), NOT relative to the script's
        # location: without pinning cwd to the cloned repo, it would look for
        # 'models/' in pipeline.py's cwd and fail with an opaque
        # weights-not-found error. This applies to the 'venv' runtime alone: in
        # 'docker' the image's WORKDIR already serves that role (see '-w' in
        # _build_command).
        run_cwd = str(self._install_path) if self._runtime == "venv" else None

        logger.info("Running ScanNet locally (runtime=%s) for '%s': %s", self._runtime, pdb.name, " ".join(cmd))
        try:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=Settings.SCANNET_TIMEOUT_SECONDS,
                cwd=run_cwd,
                preexec_fn=memory_limit_preexec_fn(Settings.SCANNET_MAX_MEMORY_MB),
            )
        except subprocess.CalledProcessError as exc:
            raise ScanNetExecutionError(
                f"ScanNet finished with exit code {exc.returncode} for '{pdb.name}' (runtime="
                f"{self._runtime}). stderr: {(exc.stderr or '<empty>')[:2000]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise ScanNetExecutionError(
                f"ScanNet exceeded the time limit of {Settings.SCANNET_TIMEOUT_SECONDS}s "
                f"for '{pdb.name}'. Raise SCANNET_TIMEOUT_SECONDS if the structure is very "
                "large or the hardware is slow (CPU vs GPU)."
            ) from exc

        return self._load_raw_scores(result_dir, accession=accession)

    def _build_command(self, pdb: Path, result_dir: Path, accession: str) -> List[str]:
        base_flags = ["--mode", "epitope", "--noMSA", "--pdb", "--name", accession]

        if self._runtime == "venv":
            # 'predict_bindingsites.py' WITHOUT an install_path prefix:
            # _run_single already pins cwd=self._install_path for this runtime
            # (see the module ADR on utilities/paths.py), so prefixing
            # install_path here as well would duplicate the directory
            # (install_path/install_path/predict_bindingsites.py) and fail with
            # exit code 2 'No such file or directory'. The same criterion as the
            # 'docker' runtime, which already uses the bare name because the
            # container's WORKDIR serves the same role.
            return [
                self._python_bin,
                "predict_bindingsites.py",
                str(pdb.resolve()),
                "--predictions_folder", str(result_dir.resolve()),
            ] + base_flags

        # runtime == 'docker': mount the PDB (read-only) and the results directory.
        container_pdb = f"/input/{pdb.name}"
        container_out = "/predictions"
        return [
            "docker", "run", "--rm",
            "-v", f"{pdb.resolve().parent}:/input:ro",
            "-v", f"{result_dir.resolve()}:{container_out}",
            "-w", self._docker_workdir,
            self._docker_image,
            "python", "predict_bindingsites.py",
            container_pdb,
            "--predictions_folder", container_out,
        ] + base_flags

    @staticmethod
    def _load_raw_scores(result_dir: Path, accession: str) -> pd.DataFrame:
        """Locate and load the (single) 'predictions_*.csv' ScanNet writes.

        It is searched for by recursive glob rather than by rebuilding
        ScanNet's exact path
        (``<name>_single_ScanNet_epitope_noMSA/predictions_<name>.csv``,
        confirmed by reading its official source code): that subdirectory name
        depends on internal details (suffixes by model mode and version) that
        may change between versions, the same defensive criterion as
        ``discotope_engine.py``/``epidope_engine.py``.
        """
        csv_files = sorted(Path(p) for p in glob.glob(str(result_dir / "**" / "predictions_*.csv"), recursive=True))
        if not csv_files:
            found = sorted(p.name for p in result_dir.rglob("*") if p.is_file())
            raise ScanNetExecutionError(
                f"No 'predictions_*.csv' output CSV was found at '{result_dir}'. "
                f"Files produced by ScanNet: {found or '<none>'}."
            )
        if len(csv_files) > 1:
            raise ScanNetExecutionError(
                f"More than one output CSV was found at '{result_dir}' ({[c.name for c in csv_files]}): "
                "exactly one was expected, since the input PDB should hold a single "
                "chain (see StructureRecord.chain_pdb_path)."
            )

        df = pd.read_csv(csv_files[0])
        missing = {_RAW_RESIDUE_COLUMN, _RAW_SCORE_COLUMN} - set(df.columns)
        if missing:
            raise ScanNetExecutionError(
                f"The output CSV '{csv_files[0]}' does not hold the expected columns "
                f"{sorted(missing)}. Columns found: {list(df.columns)}."
            )

        df = df.rename(columns={_RAW_RESIDUE_COLUMN: RESIDUE_COLUMN, _RAW_SCORE_COLUMN: SCORE_COLUMN})
        df.insert(0, ACCESSION_COLUMN, accession)
        return df[[ACCESSION_COLUMN, RESIDUE_COLUMN, SCORE_COLUMN]]


def extract_epitopes(
    raw_scores_df: pd.DataFrame,
    threshold: Optional[float] = None,
    threshold_percentile: float = Settings.SCANNET_THRESHOLD_PERCENTILE,
    min_length: int = Settings.SCANNET_MIN_EPITOPE_LENGTH,
    window_size: int = Settings.SCANNET_WINDOW_SIZE,
    max_gap_residues: int = Settings.SCANNET_MAX_GAP_RESIDUES,
) -> pd.DataFrame:
    """Phase 3 (ScanNet): map epitope regions with the same sliding window.

    Logic identical to the other engines' (see
    ``src.engines.epitope_mapping.extract_epitope_regions``), applied to
    ScanNet's raw scores, with one key difference: ScanNet has no absolute
    threshold published by its authors (unlike DiscoTope-3.0, see the ADR in
    ``Settings.SCANNET_THRESHOLD_PERCENTILE``), so by default
    (``threshold=None``) the threshold is computed ADAPTIVELY, separately for
    EACH accession, as the ``threshold_percentile`` percentile of that
    specific chain's scores -- the same principle of per-antigen
    normalization DiscoTope-3.0 applies internally through
    'calibrated_score', applied on this side here because ScanNet does not do
    it.

    Args:
        raw_scores_df: Raw per-residue scores (one or more accessions).
        threshold: A fixed ABSOLUTE threshold (0-1), identical in scale for
            every accession. If ``None`` (the default), the adaptive
            percentile threshold described above is used instead.
        threshold_percentile: The percentile (0-100) of each accession's
            scores used as the adaptive threshold when ``threshold`` is
            ``None`` (``Settings.SCANNET_THRESHOLD_PERCENTILE`` = 90 by
            default: the residues in the chain's top 10% are taken as "high").

    A biological note: like DiscoTope-3.0, ScanNet scores CONFORMATIONAL
    epitopes (3D patches potentially discontinuous in linear sequence);
    collapsing them into contiguous regions through a sliding window is a
    deliberate simplification that keeps Phases 4 and 5 operating on linear,
    synthesizable peptides.

    Returns:
        A DataFrame with one row per epitope region: ``accession``,
        ``start``, ``end``, ``length``, ``mean_score``, ``max_score`` and
        ``sequence``.
    """
    missing = {ACCESSION_COLUMN, SCORE_COLUMN} - set(raw_scores_df.columns)
    if missing:
        raise ScanNetExecutionError(
            f"The input DataFrame does not hold the required columns {sorted(missing)}. "
            f"Columns found: {list(raw_scores_df.columns)}."
        )

    if threshold is not None:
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

    frames = []
    for accession, group in raw_scores_df.groupby(ACCESSION_COLUMN, sort=False):
        adaptive_threshold = float(np.percentile(group[SCORE_COLUMN], threshold_percentile))
        logger.info(
            "Accession '%s': adaptive ScanNet threshold (percentile %.1f of %d residue(s)) = %.4f",
            accession, threshold_percentile, len(group), adaptive_threshold,
        )
        frames.append(
            extract_epitope_regions(
                group,
                accession_col=ACCESSION_COLUMN,
                score_col=SCORE_COLUMN,
                residue_col_candidates=(RESIDUE_COLUMN,),
                threshold=adaptive_threshold,
                min_length=min_length,
                window_size=window_size,
                max_gap_residues=max_gap_residues,
            )
        )

    if not frames:
        # An empty raw_scores_df (with no accession at all): no threshold
        # applies, and the shape of the resulting empty table (the same
        # columns) is delegated to extract_epitope_regions without needing a
        # real threshold.
        return extract_epitope_regions(
            raw_scores_df,
            accession_col=ACCESSION_COLUMN,
            score_col=SCORE_COLUMN,
            residue_col_candidates=(RESIDUE_COLUMN,),
            threshold=0.0,
            min_length=min_length,
            window_size=window_size,
            max_gap_residues=max_gap_residues,
        )
    return pd.concat(frames, ignore_index=True)


def print_epitope_table(epitopes_df: pd.DataFrame) -> None:
    """Print the final table of filtered epitopes (ScanNet) to the console."""
    _print_epitope_table(
        epitopes_df,
        empty_message="No epitopes (ScanNet) above the threshold and the minimum length were found.",
    )
