"""Phase 2 (structural engine 1/2, local) antigenicity prediction via DiscoTope-3.0.

The same architectural pattern as ``bepipred_engine.py``/``epidope_engine.py``:
this class is a pure ``subprocess`` wrapper over the official CLI of
DiscoTope-3.0 (https://github.com/Magnushhoie/DiscoTope-3.0, DTU Health Tech,
Creative Commons licence for free academic use), without any network call
at inference time, other than the initial, single download of the ESM-IF1
weights, cached outside the repo (see ``Settings.DISCOTOPE_WEIGHTS_CACHE_DIR``
and ``_build_env`` below).

The key difference with respect to BepiPred-3.0/EpiDope: ``TIn`` is a path to a PDB, not
to a FASTA (``src.utils.structure_parser.StructureRecord.chain_pdb_path``, a
SINGLE-chain PDB, already isolated by Phase 1.5, never the potentially
multi-chain original PDB).

ADR: why a single-chain PDB and not the original
-----------------------------------------------------------
DiscoTope-3.0 separates the input PDB into individual chains and writes ONE
output CSV PER CHAIN (see the official README, section "DiscoTope-3.0
output"). If it were given the original (potentially multi-chain) PDB there
would be no reliable way to know, from this engine, which of those CSVs
corresponds to the chain that Phase 1.5 chose as the reference. Giving it a
single-chain PDB removes the ambiguity at the root: it can only produce one CSV.

ADR: accession reconciliation
-----------------------------------
This engine, like BepiPred/EpiDope, makes NO business adjustment to the
accession: it reports ``Path(pdb_path).stem`` as-is (for example
``'7C4S_chain_A'``, the name of the single-chain PDB it received), never
the raw ``'pdb'`` column of DiscoTope's CSV (which carries its own composite
format ``'{stem}_{chain}'``, not directly comparable). Reconciling that
value with the "real" accession (``StructureRecord.accession``, without the
``_chain_<id>`` suffix) is the orchestrator's responsibility (``pipeline.py``, Phase 2),
which already has the complete ``StructureRecord`` in hand, the same division of
responsibilities that ``consensus.accession_id()`` already applies for BepiPred/EpiDope.
"""

import glob
import os
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from src.config.settings import Settings
from src.engines.base_engine import BaseEngine
from src.engines.epitope_mapping import extract_epitope_regions
from src.engines.epitope_mapping import print_epitope_table as _print_epitope_table
from src.utils.exceptions import DiscoTopeExecutionError
from src.utils.logger_config import setup_logger
from src.utils.resource_limits import memory_limit_preexec_fn

logger = setup_logger(__name__)

ACCESSION_COLUMN = "Accession"
RESIDUE_COLUMN = "Residue"
SCORE_COLUMN = "DiscoTope-3.0 calibrated score"
RSA_COLUMN = "DiscoTope-3.0 rsa"
PLDDT_COLUMN = "DiscoTope-3.0 pLDDT"
ALPHAFOLD_STRUC_FLAG_COLUMN = "DiscoTope-3.0 alphafold_struc_flag"

# Columns confirmed EMPIRICALLY by running the real installation (the real CSV
# carries more columns than the README documents explicitly:
# 'pdb,chain,res_id,residue,DiscoTope-3.0_score,calibrated_score,epitope,
# rsa,pLDDTs,length,alphafold_struc_flag'). 'calibrated_score' is used, NOT
# the raw 'DiscoTope-3.0_score' (0-1) -- see the ADR "Why calibrated_score"
# below. 'res_id' is ignored in favour of the row order (the same positional
# criterion as the rest of the pipeline), and 'epitope' (DiscoTope's own
# boolean) and 'pdb' are ignored (see the accession reconciliation ADR).
_RAW_RESIDUE_COLUMN = "residue"
_RAW_SCORE_COLUMN = "calibrated_score"

# Retained for Project 3/BoltzGen (see the ADR "Why rsa/pLDDTs/
# alphafold_struc_flag are retained" below). OPTIONAL on purpose: no consumer
# in Project 1 required them until now (which is why they were discarded), so
# if a future version of DiscoTope-3.0 stops emitting them, Project 1's
# pipeline must not break -- they are filled with NA, never with a KeyError.
_RAW_RSA_COLUMN = "rsa"
_RAW_PLDDT_COLUMN = "pLDDTs"
_RAW_ALPHAFOLD_STRUC_FLAG_COLUMN = "alphafold_struc_flag"

# ADR -- why rsa/pLDDTs/alphafold_struc_flag are retained
# ----------------------------------------------------------------
# Found while auditing Project 3's (BoltzGen) input: DiscoTope-3.0 already
# computes them, but until now they were discarded in '_load_raw_scores' along
# with the other unused columns. None influences 'calibrated_score' as an
# additional filter in Project 1 -- they are retained as pure metadata, the
# same non-deciding pattern as 'tmbed_masked'/'glycosylated'.
# - 'rsa' (relative solvent accessibility, per residue): different from
#   'tmbed_masked' -- TMbed detects "this is inserted in the membrane or is
#   intracellular" (domain context), whereas 'rsa' detects "this is buried
#   inside the soluble domain's own fold" (a different phenomenon: an
#   antigenicity engine may score highly a window that is plausible
#   sequentially yet inaccessible in 3D).
# - 'pLDDTs'/'alphafold_struc_flag' (the structure's per-residue confidence,
#   and whether the input is a predicted model -AlphaFold- or experimental):
#   relevant for future Project 3 targets without an experimentally solved
#   structure -- designing against a window of low structural confidence is
#   building on an unreliable 3D hypothesis.

# ADR -- why 'calibrated_score' and not 'DiscoTope-3.0_score'
# ----------------------------------------------------------------
# The raw 'DiscoTope-3.0_score' column (0.00-1.00) would require a threshold
# CALIBRATED BY HAND against an example structure (7c4s, say) -- a real
# limitation, with no backing from the authors. 'calibrated_score' is a
# DIFFERENT column that DiscoTope-3.0 itself already computes (normalized by
# chain length and accessible surface, see the official README) and for which
# the authors DO publish reference thresholds with expected recall (confirmed
# through the paper, Frontiers in Immunology 2024): about 0.40 (the top 70th
# percentile, recall about 70%, "low"), about 0.90 ("moderate", the default of
# the CLI flag '--calibrated_score_epi_threshold' itself), about 1.51 (the top
# 30th percentile, higher precision and lower recall, "higher"). Using this
# column replaces a home-made calibration with the authors' official one.


class DiscoTopeEngine(BaseEngine[str, pd.DataFrame]):
    """Run DiscoTope-3.0 LOCALLY (subprocess) for each single-chain PDB.

    For raw inference only: it applies no region-mapping threshold here beyond
    what the CLI strictly requires (see :func:`extract_epitopes` for Phase 3's
    local filtering).
    """

    def __init__(
        self,
        install_path: Path = Settings.DISCOTOPE_INSTALL_PATH,
        python_bin: str = Settings.DISCOTOPE_PYTHON_BIN,
        weights_cache_dir: Path = Settings.DISCOTOPE_WEIGHTS_CACHE_DIR,
        struc_type: str = Settings.DISCOTOPE_STRUC_TYPE,
    ):
        self._install_path = Path(install_path)
        self._python_bin = python_bin
        self._weights_cache_dir = Path(weights_cache_dir)
        self._struc_type = struc_type

    def _main_script_path(self) -> Path:
        return self._install_path / "discotope3" / "main.py"

    def _models_dir(self) -> Path:
        return self._install_path / "models"

    def _validate_installation(self) -> None:
        """Check that DiscoTope-3.0's local environment is installed and reachable.

        Raises:
            DiscoTopeExecutionError: With complete installation instructions
                (unlike BepiPred-3.0, DiscoTope-3.0 is installable directly
                through git+pip, with no academic request) if the environment,
                the main script or the XGBoost ensemble weights are missing.
        """
        python_path = Path(self._python_bin)
        if not python_path.is_file():
            raise DiscoTopeExecutionError(
                f"The DiscoTope-3.0 Python interpreter was not found at '{python_path}'. "
                f"Install DiscoTope-3.0 in a dedicated virtual environment ({Settings.DISCOTOPE_DOWNLOAD_URL}):\n"
                f"  git clone {Settings.DISCOTOPE_DOWNLOAD_URL} {self._install_path}\n"
                f"  python3 -m venv .venv-discotope && .venv-discotope/bin/pip install -r "
                f"{self._install_path}/requirements.txt\n"
                f"  .venv-discotope/bin/pip install {self._install_path}\n"
                "See README.md - Installation section."
            )

        if not self._main_script_path().is_file():
            raise DiscoTopeExecutionError(
                f"'{self._main_script_path()}' was not found. Check that "
                f"DISCOTOPE_INSTALL_PATH ('{self._install_path}') points at the clone of "
                f"{Settings.DISCOTOPE_DOWNLOAD_URL}."
            )

        if not self._models_dir().is_dir() or not any(self._models_dir().glob("*.json")):
            raise DiscoTopeExecutionError(
                f"The weights of the DiscoTope-3.0 XGBoost ensemble were not found at "
                f"'{self._models_dir()}'. Unzip 'models.zip' inside the cloned repo:\n"
                f"  cd {self._install_path} && unzip models.zip"
            )

    def _build_env(self) -> dict:
        """Redirect the ESM-IF1 (torch hub) weight cache to a persistent path of our own.

        ESM-IF1 (used internally by DiscoTope-3.0 for the inverse-folding
        representations) downloads its weights through the standard
        ``torch.hub`` cache on the first run. Pinning ``TORCH_HOME`` to
        ``Settings.DISCOTOPE_WEIGHTS_CACHE_DIR`` (outside the project's repo)
        avoids downloading them again in every new environment or run.
        """
        self._weights_cache_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["TORCH_HOME"] = str(self._weights_cache_dir.resolve())
        return env

    def run(self, items: Sequence[str], output_dir: Optional[Path] = None) -> List[pd.DataFrame]:
        """Run DiscoTope-3.0 locally over each single-chain PDB in ``items``.

        Args:
            items: Local paths to single-chain PDBs (see
                ``StructureRecord.chain_pdb_path``).
            output_dir: Directory in which to save the raw artefacts
                DiscoTope-3.0 generates for each PDB of ``items`` (one
                subdirectory per ``stem``). If ``None``, it uses
                ``Settings.DISCOTOPE_OUTPUT_DIR``.

        Returns:
            A list of DataFrames holding the raw per-residue scores (the
            columns ``Accession``/``Residue``/``DiscoTope-3.0 score``), in the
            same order as ``items``, without any filtering.

        Raises:
            DiscoTopeExecutionError: If the local installation does not exist,
                the subprocess fails, it exceeds the timeout, or the output is
                not in the expected format.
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

        result_dir = result_dir or (Settings.DISCOTOPE_OUTPUT_DIR / pdb.stem)
        result_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            self._python_bin, str(self._main_script_path()),
            "--pdb_or_zip_file", str(pdb.resolve()),
            "--out_dir", str(result_dir.resolve()),
            "--struc_type", self._struc_type,
            "--models_dir", str(self._models_dir().resolve()),
        ]

        logger.info("Running DiscoTope-3.0 locally for '%s': %s", pdb.name, " ".join(cmd))
        try:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=Settings.DISCOTOPE_TIMEOUT_SECONDS,
                env=self._build_env(),
                preexec_fn=memory_limit_preexec_fn(Settings.DISCOTOPE_MAX_MEMORY_MB),
            )
        except subprocess.CalledProcessError as exc:
            raise DiscoTopeExecutionError(
                f"DiscoTope-3.0 finished with exit code {exc.returncode} for '{pdb.name}'. "
                f"stderr: {(exc.stderr or '<empty>')[:2000]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise DiscoTopeExecutionError(
                f"DiscoTope-3.0 exceeded the time limit of {Settings.DISCOTOPE_TIMEOUT_SECONDS}s "
                f"for '{pdb.name}'. Raise DISCOTOPE_TIMEOUT_SECONDS if the structure is very "
                "large or the hardware is slow (CPU vs GPU)."
            ) from exc

        return self._load_raw_scores(result_dir, accession=pdb.stem)

    @staticmethod
    def _load_raw_scores(result_dir: Path, accession: str) -> pd.DataFrame:
        """Locate and load the (single) '*_discotope3.csv' DiscoTope-3.0 writes."""
        csv_files = sorted(Path(p) for p in glob.glob(str(result_dir / "**" / "*_discotope3.csv"), recursive=True))
        if not csv_files:
            found = sorted(p.name for p in result_dir.rglob("*") if p.is_file())
            raise DiscoTopeExecutionError(
                f"No '*_discotope3.csv' output CSV was found at '{result_dir}'. "
                f"Files produced by DiscoTope-3.0: {found or '<none>'}."
            )
        if len(csv_files) > 1:
            raise DiscoTopeExecutionError(
                f"More than one output CSV was found at '{result_dir}' ({[c.name for c in csv_files]}): "
                "exactly one was expected, since the input PDB should hold a single "
                "chain (see StructureRecord.chain_pdb_path). Check that the input PDB does "
                "not have more than one chain."
            )

        df = pd.read_csv(csv_files[0])
        missing = {_RAW_RESIDUE_COLUMN, _RAW_SCORE_COLUMN} - set(df.columns)
        if missing:
            raise DiscoTopeExecutionError(
                f"The output CSV '{csv_files[0]}' does not hold the expected columns "
                f"{sorted(missing)}. Columns found: {list(df.columns)}."
            )

        df = df.rename(columns={_RAW_RESIDUE_COLUMN: RESIDUE_COLUMN, _RAW_SCORE_COLUMN: SCORE_COLUMN})
        df.insert(0, ACCESSION_COLUMN, accession)

        # rsa/pLDDTs/alphafold_struc_flag are OPTIONAL (see the ADR above): if
        # the real DiscoTope-3.0 installation does not emit them, they are filled
        # with NA instead of failing -- no existing Project 1 consumer required
        # them before this, so they must not become a new point of failure.
        for raw_col, public_col in (
            (_RAW_RSA_COLUMN, RSA_COLUMN),
            (_RAW_PLDDT_COLUMN, PLDDT_COLUMN),
            (_RAW_ALPHAFOLD_STRUC_FLAG_COLUMN, ALPHAFOLD_STRUC_FLAG_COLUMN),
        ):
            df[public_col] = df[raw_col] if raw_col in df.columns else pd.NA

        return df[[
            ACCESSION_COLUMN, RESIDUE_COLUMN, SCORE_COLUMN,
            RSA_COLUMN, PLDDT_COLUMN, ALPHAFOLD_STRUC_FLAG_COLUMN,
        ]]


def extract_epitopes(
    raw_scores_df: pd.DataFrame,
    threshold: float = Settings.DISCOTOPE_THRESHOLD,
    min_length: int = Settings.DISCOTOPE_MIN_EPITOPE_LENGTH,
    window_size: int = Settings.DISCOTOPE_WINDOW_SIZE,
    max_gap_residues: int = Settings.DISCOTOPE_MAX_GAP_RESIDUES,
) -> pd.DataFrame:
    """Phase 3 (DiscoTope-3.0): map epitope regions with the same sliding window.

    Logic identical to
    ``bepipred_engine.extract_epitopes``/``epidope_engine.extract_epitopes``
    (see ``src.engines.epitope_mapping.extract_epitope_regions``), applied to
    DiscoTope-3.0's raw scores. The default threshold
    (``Settings.DISCOTOPE_THRESHOLD`` = 0.90) is DiscoTope-3.0's own and is
    NOT comparable in scale to BepiPred's or EpiDope's: each engine keeps its
    own threshold and its own window parameters.

    A biological note: unlike BepiPred-3.0 and EpiDope, DiscoTope-3.0 scores
    CONFORMATIONAL epitopes (3D patches that may be discontinuous in linear
    sequence). Collapsing its score into contiguous regions through a sliding
    window is a deliberate simplification that keeps the rest of the pipeline
    (Phase 4 BLASTp, Phase 5 NetMHCIIpan) operating on linear, synthesizable
    peptides, as with EpiDope.

    Returns:
        A DataFrame with one row per epitope region: ``accession``,
        ``start``, ``end``, ``length``, ``mean_score``, ``max_score`` and
        ``sequence``.
    """
    missing = {ACCESSION_COLUMN, SCORE_COLUMN} - set(raw_scores_df.columns)
    if missing:
        raise DiscoTopeExecutionError(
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
    """Print the final table of filtered epitopes (DiscoTope-3.0) to the console."""
    _print_epitope_table(
        epitopes_df,
        empty_message="No epitopes (DiscoTope-3.0) above the threshold and the minimum length were found.",
    )
