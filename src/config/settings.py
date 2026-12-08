"""Centralized pipeline configuration: paths, thresholds and external credentials.

Every adjustable parameter is resolved from environment variables with
conservative defaults, so as to allow reconfiguration without touching
source code and without exposing credentials when publishing the repository.
"""

import os
import sys
from pathlib import Path

# Repository root (three levels above this file: src/config/settings.py).
# Used so that defaults for paths INSIDE this repository are absolute without
# hardcoding the machine: several engines invoke subprocesses with a 'cwd'
# other than that of pipeline.py (the external script's own directory, for
# instance), and a relative default would then resolve against the wrong
# directory (established empirically with STACKGLYEMBED_PYTHON_BIN -- see the
# ADR in stackglyembed_engine.py).
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Root under which the external tools that live in SIBLING repositories are
# looked for (AlgPred2, NetCleave, TMbed): they are not part of this tree, so
# their defaults cannot be derived from _REPO_ROOT. The default assumes the
# layout these tools are distributed in, each repository checked out next to
# this one; set EXTERNAL_TOOLS_ROOT to point somewhere else. Every individual
# path remains overridable through its own variable ('Settings.*_PYTHON_BIN',
# '*_SCRIPT_PATH', '*_MODEL_DIR').
_TOOLS_ROOT = Path(os.environ.get("EXTERNAL_TOOLS_ROOT", str(_REPO_ROOT.parent)))


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class Settings:
    """Single source of truth for the whole pipeline configuration."""

    # --- Phase 2: antigenicity prediction (BepiPred-3.0, LOCAL execution) ---
    # BepiPred-3.0 runs entirely locally, through a subprocess against the
    # official source code downloaded by hand (DTU Health Tech academic
    # licence), rather than through BioLib (its cloud API): the latency and
    # unpredictability of ESM-2 container cold starts under public load make
    # that route unworkable.
    #
    # No path is hardcoded: everything is resolved from environment
    # variables, with defaults that assume the package unpacked at the root
    # of the project, as DTU distributes it (see README.md, Installation).
    BEPIPRED_HOME: Path = Path(_env_str("BEPIPRED_HOME", "bepipred-3.0b.src/BepiPred3_src"))
    BEPIPRED_CLI_SCRIPT_NAME: str = _env_str("BEPIPRED_CLI_SCRIPT_NAME", "bepipred3_CLI.py")
    # Python interpreter used to invoke BepiPred's CLI. BepiPred-3.0 pins old
    # versions of its dependencies (torch==1.12.0, numpy==1.20.2) that may
    # clash with those of the pipeline's main environment: a dedicated venv is
    # recommended (see README.md), with this pointing at its python. By
    # default it uses the same interpreter that runs pipeline.py.
    BEPIPRED_PYTHON_BIN: str = _env_str("BEPIPRED_PYTHON_BIN", sys.executable)
    # 'vt_pred' (variable threshold) or 'mjv_pred' (majority vote). This only
    # affects BepiPred's own prediction files, which we do NOT consume (our
    # Phase 3 does its own local grouping over raw_output.csv), but the
    # '-pred' flag is mandatory in its CLI.
    BEPIPRED_PRED_MODE: str = _env_str("BEPIPRED_PRED_MODE", "vt_pred")
    BEPIPRED_TIMEOUT_SECONDS: int = _env_int("BEPIPRED_TIMEOUT_SECONDS", 1800)
    BEPIPRED_MAX_MEMORY_MB: int = _env_int("BEPIPRED_MAX_MEMORY_MB", 9216)
    BEPIPRED_DOWNLOAD_URL: str = (
        "https://services.healthtech.dtu.dk/cgi-bin/sw_request?software=bepipred"
        "&version=3.0&packageversion=3.0b&platform=src"
    )

    # Threshold and minimum length applied LOCALLY in Phase 3 (see
    # `extract_epitopes` in bepipred_engine.py) over the raw_output.csv that
    # the local BepiPred-3.0 run produces.
    BEPIPRED_THRESHOLD: float = _env_float("BEPIPRED_THRESHOLD", 0.1512)
    BEPIPRED_MIN_EPITOPE_LENGTH: int = _env_int("BEPIPRED_MIN_EPITOPE_LENGTH", 9)
    # Phase 3 sliding window (see `extract_epitopes`): the fixed size of the
    # minimum B-cell recognition footprint, and the gap tolerance (individual
    # residues below BEPIPRED_THRESHOLD) allowed within each 9 aa window, so
    # that real epitopes are not lost over a single weak residue.
    BEPIPRED_WINDOW_SIZE: int = _env_int("BEPIPRED_WINDOW_SIZE", 9)
    BEPIPRED_MAX_GAP_RESIDUES: int = _env_int("BEPIPRED_MAX_GAP_RESIDUES", 2)

    # Name of the raw output CSV that BepiPred-3.0 writes locally (confirmed
    # by reading bp3/bepipred3.py::create_csvfile in the official source:
    # columns 'Accession,Residue,BepiPred-3.0 score,...').
    BEPIPRED_RAW_OUTPUT_FILENAME: str = _env_str("BEPIPRED_RAW_OUTPUT_FILENAME", "raw_output.csv")

    BEPIPRED_OUTPUT_DIR: Path = Path(_env_str("BEPIPRED_OUTPUT_DIR", "production_results/bepipred3"))

    # --- Phase 2 (second engine): antigenicity prediction (EpiDope, LOCAL) ---
    # Unlike BepiPred-3.0 and NetMHCIIpan-4.3, EpiDope is open source (MIT
    # licence, github.com/rnajena/EpiDope -- an actively maintained fork and
    # the successor of github.com/flomock/EpiDope) and installable through
    # conda without an academic request. It pins a complete environment (the
    # repository's own ``epidope.yml``: Python 3.6, TensorFlow 1.13, Keras
    # 2.3, PyTorch 0.4, AllenNLP 0.7.2 for ELMo embeddings) incompatible with
    # the pipeline's main environment (the same problem as BepiPred with
    # torch==1.12.0): it requires a dedicated conda environment, created
    # EXACTLY from that ``epidope.yml`` (not version by version by hand: that
    # stack's dependency resolution is fragile), following the same pattern as
    # ``.venv-bepipred`` (see README.md, Installation). The model weights and
    # the ELMo embeddings ship inside the repository itself
    # (``epidope/epidope_weights``, ``epidope/elmo_settings``): inference is
    # entirely local, with no network call at all.
    #
    # Invocation: if EPIDOPE_BIN points at an existing executable it is called
    # directly (bypassing conda); otherwise it is invoked through
    # 'conda run -p EPIDOPE_CONDA_PREFIX epidope' (or -n EPIDOPE_CONDA_ENV if
    # an environment by name is preferred over one by path prefix).
    EPIDOPE_CONDA_PREFIX: str = _env_str("EPIDOPE_CONDA_PREFIX", ".conda-epidope")
    EPIDOPE_CONDA_ENV: str = _env_str("EPIDOPE_CONDA_ENV", "")
    EPIDOPE_BIN: str = _env_str("EPIDOPE_BIN", "")
    EPIDOPE_TIMEOUT_SECONDS: int = _env_int("EPIDOPE_TIMEOUT_SECONDS", 1800)
    EPIDOPE_MAX_MEMORY_MB: int = _env_int("EPIDOPE_MAX_MEMORY_MB", 9216)
    EPIDOPE_DOWNLOAD_URL: str = "https://github.com/rnajena/EpiDope"

    # Threshold and minimum length applied LOCALLY in Phase 3 (the same
    # sliding-window logic as BepiPred, see `src/engines/epitope_mapping.py`)
    # over the raw per-residue scores the local EpiDope run produces. 0.818 is
    # EpiDope's own default threshold (see its `epidope/cli.py`), on a VERY
    # different scale from BepiPred's (0.1512): the two scores are not
    # comparable, and each engine keeps its own threshold.
    EPIDOPE_THRESHOLD: float = _env_float("EPIDOPE_THRESHOLD", 0.818)
    EPIDOPE_MIN_EPITOPE_LENGTH: int = _env_int("EPIDOPE_MIN_EPITOPE_LENGTH", 9)
    EPIDOPE_WINDOW_SIZE: int = _env_int("EPIDOPE_WINDOW_SIZE", 9)
    EPIDOPE_MAX_GAP_RESIDUES: int = _env_int("EPIDOPE_MAX_GAP_RESIDUES", 2)

    EPIDOPE_OUTPUT_DIR: Path = Path(_env_str("EPIDOPE_OUTPUT_DIR", "production_results/epidope"))

    # --- Phase 1 / orchestrator: the pipeline's input and output directories ---
    FASTA_INPUT_DIR: Path = Path(_env_str("FASTA_INPUT_DIR", "inputs"))
    FASTA_OUTPUT_DIR: Path = Path(_env_str("FASTA_OUTPUT_DIR", "outputs"))

    # --- Phase 1.5: structure extraction (PDB/mmCIF through gemmi, LOCAL) ---
    # Chain-selection strategy when the input file holds more than one protein
    # chain (see `src/utils/structure_parser.py`). Never implicit: the chosen
    # chain is always logged together with the reason.
    #   'longest'  -> the chain with the most residues in its polymer is taken
    #                 (`chain.get_polymer().length()` through gemmi).
    #   'explicit' -> PDB_EXPLICIT_CHAIN_ID is used (mandatory in that case).
    PDB_CHAIN_SELECTION_STRATEGY: str = _env_str("PDB_CHAIN_SELECTION_STRATEGY", "longest")
    PDB_EXPLICIT_CHAIN_ID: str = _env_str("PDB_EXPLICIT_CHAIN_ID", "")

    # Processing mode for structure input (see
    # `src/engines/engine_registry.py::active_engines_for`):
    #   'structure_only'         -> only the structural engines run
    #                               (DiscoTope-3.0 + ScanNet).
    #   'structure_and_sequence' -> a canonical FASTA (ATMSEQ) is also derived
    #                               from the structure and passed on to
    #                               BepiPred-3.0 + EpiDope.
    # Default 'structure_and_sequence': it maximizes coverage (all four
    # engines) when the input is a PDB, unless the opposite is requested
    # explicitly (through the Setting or '--pdb-mode' in pipeline.py).
    PDB_PROCESSING_MODE: str = _env_str("PDB_PROCESSING_MODE", "structure_and_sequence")

    # --- Phase 2 (structural engine 1 of 2): DiscoTope-3.0, LOCAL execution ---
    # The same group (DTU Health Tech) as BepiPred-3.0 but, unlike it, this
    # one IS installable directly through git+pip (Creative Commons licence,
    # with no separate academic request):
    # github.com/Magnushhoie/DiscoTope-3.0. It gets its own isolated
    # environment (.venv-discotope) for the same reason as BepiPred/EpiDope: a
    # dependency stack of its own (pytorch-geometric, xgboost, biotite) that
    # may clash with the rest of the pipeline.
    DISCOTOPE_INSTALL_PATH: Path = Path(_env_str("DISCOTOPE_INSTALL_PATH", "DiscoTope-3.0"))
    DISCOTOPE_PYTHON_BIN: str = _env_str("DISCOTOPE_PYTHON_BIN", str(Path(".venv-discotope/bin/python")))
    # ESM-IF1 (inverse folding) downloads its weights through the torch hub
    # cache at inference time. That cache is redirected (through the TORCH_HOME
    # environment variable) to a persistent path OUTSIDE the project
    # repository, so they are not downloaded again on every run (see
    # `_build_env` in discotope_engine.py). The weights of DiscoTope-3.0's own
    # XGBoost ensemble (`models.zip`) are NOT cached here: they are unpacked
    # once inside DISCOTOPE_INSTALL_PATH, following the repository's official
    # guide, just as BepiPred-3.0 is with its downloaded package.
    DISCOTOPE_WEIGHTS_CACHE_DIR: Path = Path(
        _env_str("DISCOTOPE_WEIGHTS_CACHE_DIR", str(Path.home() / ".cache" / "bcell-epitope-pipeline" / "discotope-weights"))
    )
    DISCOTOPE_STRUC_TYPE: str = _env_str("DISCOTOPE_STRUC_TYPE", "solved")  # 'solved' | 'alphafold'
    DISCOTOPE_TIMEOUT_SECONDS: int = _env_int("DISCOTOPE_TIMEOUT_SECONDS", 1800)
    DISCOTOPE_MAX_MEMORY_MB: int = _env_int("DISCOTOPE_MAX_MEMORY_MB", 10500)
    DISCOTOPE_DOWNLOAD_URL: str = "https://github.com/Magnushhoie/DiscoTope-3.0/"

    # Threshold and minimum length applied LOCALLY in Phase 3 (the same
    # sliding-window logic as BepiPred/EpiDope) over 'calibrated_score' (see
    # the ADR "Why calibrated_score" in discotope_engine.py) -- NOT over the
    # raw 'DiscoTope-3.0_score', as an earlier version of this engine did
    # (that version DID require a home-made calibration from a single example
    # structure; see the git history for it if needed).
    #
    # 0.90 IS THE OFFICIAL THRESHOLD published by the authors for
    # 'calibrated_score' (the "moderate" level of the
    # '--calibrated_score_epi_threshold' CLI flag, confirmed through the
    # paper: Hoie et al., Frontiers in Immunology 2024). The authors publish
    # three reference levels with their expected recall, all valid depending
    # on the goal:
    #   0.40 -> "low"      (~70% recall, more candidates, more false positives)
    #   0.90 -> "moderate" (default, a balance of recall and precision)
    #   1.51 -> "higher"   (greater precision, fewer candidates)
    # Adjustable through DISCOTOPE_THRESHOLD, without touching code, if
    # another level of the official table is preferred.
    DISCOTOPE_THRESHOLD: float = _env_float("DISCOTOPE_THRESHOLD", 0.90)
    DISCOTOPE_MIN_EPITOPE_LENGTH: int = _env_int("DISCOTOPE_MIN_EPITOPE_LENGTH", 9)
    DISCOTOPE_WINDOW_SIZE: int = _env_int("DISCOTOPE_WINDOW_SIZE", 9)
    DISCOTOPE_MAX_GAP_RESIDUES: int = _env_int("DISCOTOPE_MAX_GAP_RESIDUES", 2)

    DISCOTOPE_OUTPUT_DIR: Path = Path(_env_str("DISCOTOPE_OUTPUT_DIR", "production_results/discotope3"))

    # --- Phase 2 (structural engine 2 of 2): ScanNet, LOCAL execution ---
    # Unlike DiscoTope-3.0, ScanNet (github.com/jertubiana/ScanNet) requires
    # no external software beyond its own Python stack
    # (numpy/numba/scikit-learn/tensorflow/keras, Python 3.6.12) -- but that
    # stack IS old and incompatible with the rest of the pipeline, the same
    # reason EpiDope needs a dedicated isolated environment (.venv-scannet).
    # An alternative runtime is available through Docker (the official
    # 'jertubiana/scannet' image), meant to avoid having to resolve that old
    # stack by hand.
    #
    # Both runtimes are validated (see the ADR in scannet_engine.py):
    # 'docker pull jertubiana/scannet' plus 'docker inspect' confirm
    # WORKDIR=/ScanNet (the default of SCANNET_DOCKER_WORKDIR, needing no
    # adjustment), and both runtimes give byte-identical results on the same
    # PDB.
    SCANNET_RUNTIME: str = _env_str("SCANNET_RUNTIME", "docker")  # 'docker' | 'venv'
    SCANNET_INSTALL_PATH: Path = Path(_env_str("SCANNET_INSTALL_PATH", "ScanNet"))
    # NOTE: despite the variable's name, in practice NO modern system still
    # ships an installed Python 3.6.12 interpreter (ScanNet's exact
    # requirement) for a plain 'python3 -m venv' to start from. What does work
    # reproducibly is creating the environment with conda, which DOES
    # distribute Python 3.6.12 builds: 'conda create -n scannet_env
    # python=3.6.12' followed by 'pip install -r ScanNet/requirements.txt'
    # inside that environment. SCANNET_PYTHON_BIN accepts any interpreter
    # (venv or conda); the default below assumes conda.
    SCANNET_PYTHON_BIN: str = _env_str(
        "SCANNET_PYTHON_BIN", str(Path.home() / "miniconda3" / "envs" / "scannet_env" / "bin" / "python")
    )
    SCANNET_DOCKER_IMAGE: str = _env_str("SCANNET_DOCKER_IMAGE", "jertubiana/scannet")
    SCANNET_DOCKER_WORKDIR: str = _env_str("SCANNET_DOCKER_WORKDIR", "/ScanNet")
    SCANNET_TIMEOUT_SECONDS: int = _env_int("SCANNET_TIMEOUT_SECONDS", 1800)
    SCANNET_MAX_MEMORY_MB: int = _env_int("SCANNET_MAX_MEMORY_MB", 9216)
    SCANNET_DOWNLOAD_URL: str = "https://github.com/jertubiana/ScanNet"

    # Threshold and minimum length applied LOCALLY in Phase 3 over 'Binding
    # site probability' (the raw column of the official CSV, a per-residue
    # 0.00-1.00 scale, the model's sigmoid output).
    #
    # Unlike DiscoTope-3.0, which DOES publish an official threshold through
    # 'calibrated_score' (see DISCOTOPE_THRESHOLD), ScanNet's authors do NOT
    # publish a fixed cut-off for the epitope model (the paper, the whole
    # repository and their own 'utilities/chimera.py' were reviewed: the only
    # numbers they use are an eight-colour gradient for visualization,
    # 0.05-1.00, not a classification threshold). That makes sense: ScanNet's
    # raw score varies a great deal from one chain to another (on the real
    # test chain, max=0.291, and nothing guarantees another chain will not
    # reach 0.7) -- a fixed absolute number never generalizes well across
    # different proteins.
    #
    # The default behaviour of `extract_epitopes` (see scannet_engine.py)
    # therefore does NOT use this fixed value: it computes an ADAPTIVE
    # threshold per accession, as the `SCANNET_THRESHOLD_PERCENTILE` percentile
    # of the scores of THAT specific chain -- the same principle as
    # DiscoTope-3.0's 'calibrated_score' (normalizing by each antigen's own
    # distribution instead of a universal absolute cut-off), applied here
    # because ScanNet does not do it itself. SCANNET_THRESHOLD is kept as a
    # MANUAL override (fixed, not adaptive) for anyone who prefers an exact
    # number reproducible across runs -- see '--scannet-threshold' in
    # pipeline.py.
    SCANNET_THRESHOLD_PERCENTILE: float = _env_float("SCANNET_THRESHOLD_PERCENTILE", 90.0)
    SCANNET_THRESHOLD: float = _env_float("SCANNET_THRESHOLD", 0.10)
    SCANNET_MIN_EPITOPE_LENGTH: int = _env_int("SCANNET_MIN_EPITOPE_LENGTH", 9)
    SCANNET_WINDOW_SIZE: int = _env_int("SCANNET_WINDOW_SIZE", 9)
    SCANNET_MAX_GAP_RESIDUES: int = _env_int("SCANNET_MAX_GAP_RESIDUES", 2)

    SCANNET_OUTPUT_DIR: Path = Path(_env_str("SCANNET_OUTPUT_DIR", "production_results/scannet"))

    # --- Phase 4: immunological tolerance filter (local BLASTp) ---
    # Prefix (without extension) of the human proteome BLAST database,
    # generated locally with 'makeblastdb'. NEVER hardcoded: it is read from
    # the BLAST_HUMAN_DB environment variable, with a sensible default that
    # assumes the 'reference_db/' layout described in README.md,
    # Installation. If the resolved database does not exist, Phase 4 stops
    # with an actionable error (see `_check_blast_environment` in
    # blast_engine.py), just as BepiPred's installation check does.
    BLAST_HUMAN_DB: str = _env_str("BLAST_HUMAN_DB", "reference_db/human_proteome_db")
    BLAST_IDENTITY_THRESHOLD: float = _env_float("BLAST_IDENTITY_THRESHOLD", 75.0)
    # The original 'max_pident' took the maximum % identity of ANY BLAST hit,
    # without regard for how much of the peptide that alignment actually
    # covered. With 'blastp-short' plus evalue=50 (deliberately lax, see
    # BLAST_EVALUE_SHORT), a 5-6 aa fragment at 100% identity inside a
    # 14-31 aa peptide is statistically expected by chance alone against the
    # full human proteome (~11M residues: a specific 5-mer is expected about
    # three times by chance) and counted exactly like a real full-length
    # homolog -- rejecting almost any short peptide for "Autoimmunity",
    # whether real or not. A hit now counts towards 'max_pident' only if its
    # alignment length covers at least this fraction of the queried peptide's
    # length (see `_max_identity_by_query` in blast_engine.py).
    BLAST_MIN_QUERY_COVERAGE: float = _env_float("BLAST_MIN_QUERY_COVERAGE", 0.9)
    # E-value selected dynamically by the peptide's length band (see
    # `_select_evalue` in blast_engine.py). BLAST statistics penalize short
    # peptides: with blastp's default e-value (10), an identical 9-25 aa match
    # against the human proteome can be discarded as "not significant",
    # ruining the autoimmunity filter. For long sequences (whole
    # domains/proteins) the opposite applies: there a lax e-value would
    # generate noise from irrelevant homologies, so BLAST's standard values
    # are used (stricter the longer the query).
    BLAST_EVALUE_SHORT: float = _env_float("BLAST_EVALUE_SHORT", 50.0)      # <= BLAST_SHORT_PEPTIDE_MAX_LEN aa
    BLAST_EVALUE_MEDIUM: float = _env_float("BLAST_EVALUE_MEDIUM", 0.1)     # BLAST_SHORT_PEPTIDE_MAX_LEN+1 .. BLAST_MEDIUM_PEPTIDE_MAX_LEN aa
    BLAST_EVALUE_LONG: float = _env_float("BLAST_EVALUE_LONG", 0.05)        # > BLAST_MEDIUM_PEPTIDE_MAX_LEN aa
    # Length thresholds (aa) that decide both the BLASTp algorithm and each
    # peptide's E-value band (see `_select_task` / `_select_evalue` in
    # blast_engine.py):
    #   <= BLAST_SHORT_PEPTIDE_MAX_LEN         -> '-task blastp-short', evalue=BLAST_EVALUE_SHORT
    #   BLAST_SHORT_PEPTIDE_MAX_LEN < len <= BLAST_MEDIUM_PEPTIDE_MAX_LEN -> '-task blastp', evalue=BLAST_EVALUE_MEDIUM
    #   >  BLAST_MEDIUM_PEPTIDE_MAX_LEN        -> '-task blastp', evalue=BLAST_EVALUE_LONG
    BLAST_SHORT_PEPTIDE_MAX_LEN: int = _env_int("BLAST_SHORT_PEPTIDE_MAX_LEN", 30)
    BLAST_MEDIUM_PEPTIDE_MAX_LEN: int = _env_int("BLAST_MEDIUM_PEPTIDE_MAX_LEN", 100)

    # --- Phase 6b (OPTIONAL): breadth of conservation against a local reference panel ---
    # Unlike BLAST_HUMAN_DB (Phase 4, a single fixed proteome for any run),
    # there is no universal conservation panel: conservation is relative to
    # the strains/variants of the specific PATHOGEN under analysis, which
    # differs from run to run. This phase therefore has no default database
    # path -- it is enabled only if the user passes
    # `--conservation-panel <fasta>` (see `pipeline.py`), an unindexed
    # multi-FASTA of reference sequences (other strains/clades/variants) of
    # the same pathogen. Without the flag the whole phase is skipped (unlike
    # Phase 6/bnAb, which always runs and may come back empty -- here
    # blastp/makeblastdb are not even invoked when there is no panel).
    CONSERVATION_DB_CACHE_DIR: Path = Path(
        _env_str("CONSERVATION_DB_CACHE_DIR", str(Path.home() / ".cache" / "bcell-epitope-pipeline" / "conservation-db"))
    )
    # Identity threshold (%) for a hit to count as a "match" against a panel
    # sequence (see `_panel_breadth_by_query` in conservation_engine.py) --
    # laxer than BLAST_IDENTITY_THRESHOLD (75%, meant to detect real homology
    # with the HUMAN proteome): here variants of the SAME pathogen are
    # compared with one another, where high baseline similarity is expected
    # and the goal is to measure how many variants keep the epitope almost
    # intact, not merely detectable homology.
    CONSERVATION_IDENTITY_THRESHOLD: float = _env_float("CONSERVATION_IDENTITY_THRESHOLD", 90.0)

    # --- Phase 5: T-helper immunogenicity (MHC-II, NetMHCIIpan-4.3, LOCAL) ---
    # Methodological pivot: all MHC-I presentation prediction (CD8+ T cells,
    # previously served by MHCflurry/NetMHCpan) was dropped. Phase 5 now
    # evaluates MHC-II presentation exclusively (CD4+ T-helper cells) through
    # NetMHCIIpan-4.3 run entirely locally in a subprocess, following the same
    # pattern as BepiPred-3.0 (Phase 2) and BLASTp+ (Phase 4): no path is
    # hardcoded, everything is resolved from environment variables.
    NETMHCIIPAN_HOME: Path = Path(_env_str("NETMHCIIPAN_HOME", "netMHCIIpan-4.3"))
    NETMHCIIPAN_BINARY_NAME: str = _env_str("NETMHCIIPAN_BINARY_NAME", "netMHCIIpan")
    NETMHCIIPAN_TIMEOUT_SECONDS: int = _env_int("NETMHCIIPAN_TIMEOUT_SECONDS", 600)
    NETMHCIIPAN_DOWNLOAD_URL: str = "https://services.healthtech.dtu.dk/services/NetMHCIIpan-4.3/"
    # NetMHCIIpan-4.3's DEFAULT %Rank thresholds (see 'netMHCIIpan.1': the
    # binary's -rankS/-rankW flags). SB (strong binder): Rank_EL <=
    # NETMHCIIPAN_RANK_STRONG. WB (weak binder): Rank_EL <=
    # NETMHCIIPAN_RANK_WEAK. No -rankS/-rankW is passed to the command: the
    # same threshold is reproduced here, in Python, to classify the .xls.
    NETMHCIIPAN_RANK_STRONG: float = _env_float("NETMHCIIPAN_RANK_STRONG", 1.0)
    NETMHCIIPAN_RANK_WEAK: float = _env_float("NETMHCIIPAN_RANK_WEAK", 5.0)
    # "Promiscuity": a T-helper epitope is reported as 'Valid Candidate' only
    # if it classifies as SB or WB in at least this many distinct alleles of
    # the evaluated panel (population coverage, not a single HLA allele).
    NETMHCIIPAN_MIN_PROMISCUOUS_ALLELES: int = _env_int("NETMHCIIPAN_MIN_PROMISCUOUS_ALLELES", 3)

    # --- Cytotoxic T-cell immunogenicity (MHC-I, NetMHCpan-4.2, LOCAL) ---
    # ADR (dropping MHC-I, later reverted): see the docstring of
    # netmhciipan_engine.py. The same fully local subprocess pattern as the
    # other engines; the path is NEVER hardcoded.
    NETMHCPAN_HOME: Path = Path(_env_str("NETMHCPAN_HOME", "netMHCpan-4.2"))
    NETMHCPAN_BINARY_NAME: str = _env_str("NETMHCPAN_BINARY_NAME", "netMHCpan")
    NETMHCPAN_TIMEOUT_SECONDS: int = _env_int("NETMHCPAN_TIMEOUT_SECONDS", 600)
    NETMHCPAN_DOWNLOAD_URL: str = "https://services.healthtech.dtu.dk/services/NetMHCpan-4.2/"
    # NetMHCpan-4.2's DEFAULT %Rank thresholds (see 'netMHCpan.1': the
    # binary's -rankS/-rankW flags) -- DIFFERENT from NetMHCIIpan-4.3's
    # (1.0/5.0): MHC-I has its own %Rank scale, not comparable 1:1.
    NETMHCPAN_RANK_STRONG: float = _env_float("NETMHCPAN_RANK_STRONG", 0.5)
    NETMHCPAN_RANK_WEAK: float = _env_float("NETMHCPAN_RANK_WEAK", 2.0)
    NETMHCPAN_MIN_PROMISCUOUS_ALLELES: int = _env_int("NETMHCPAN_MIN_PROMISCUOUS_ALLELES", 3)
    # MHC-I epitope lengths to evaluate in FASTA/protein mode (NetMHCpan's
    # internal sliding window through '-l'): the 9-mer is the most frequent
    # canonical length, while 8/10/11 cover the real variability observed in
    # eluted ligands (IEDB/CEDAR, see the binary's docstring).
    NETMHCPAN_PEPTIDE_LENGTHS: str = _env_str("NETMHCPAN_PEPTIDE_LENGTHS", "8,9,10,11")

    # --- Real population coverage of HTL/CTL (optional, annotates Phases 5/5b) ---
    # 'n_alleles_promiscuous' (above) counts alleles equally, without weighting
    # how frequent each one is in a real population -- see the full docstring
    # of 'src.engines.population_coverage' for the reasoning and the formula
    # (Bui et al. 2006, the same methodological basis as IEDB's Population
    # Coverage tool). Default: the REAL bundled dataset (AFND through
    # github.com/slowkow/allelefrequencies), a world average weighted by
    # sample size and not stratified by region or ethnicity -- a deliberate,
    # documented simplification rather than IEDB's full calculation. An empty
    # value ("") disables the annotation without breaking anything (the same
    # pattern as CONSERVATION_DB_CACHE_DIR/IEDB_BCELL_REFERENCE_PATH: absent
    # data is not an error, it merely omits the informative column).
    ALLELE_FREQUENCY_PATH: str = _env_str(
        "ALLELE_FREQUENCY_PATH",
        str(_REPO_ROOT / "reference_db" / "allele_frequencies" / "world_pooled_afnd.csv"),
    )

    # --- Allergenicity (AlgPred 2.0, LOCAL) ---
    # Separate installation (dedicated venv + BLAST DB + bundled MERCI.pl),
    # open source (GPSR group), fully local through a subprocess. AlgPred2
    # lives in scipion-chem-algpred/, a sibling repository and NOT part of
    # this project, so its default is resolved from _TOOLS_ROOT.
    ALGPRED_PYTHON_BIN: str = _env_str(
        "ALGPRED_PYTHON_BIN",
        str(_TOOLS_ROOT / "scipion-chem-algpred" / ".venv-algpred" / "bin" / "python"),
    )
    ALGPRED_SCRIPT_PATH: str = _env_str(
        "ALGPRED_SCRIPT_PATH",
        str(
            _TOOLS_ROOT
            / "scipion-chem-algpred"
            / ".venv-algpred"
            / "lib"
            / "python3.10"
            / "site-packages"
            / "algpred2"
            / "python_scripts"
            / "algpred2.py"
        ),
    )
    ALGPRED_TIMEOUT_SECONDS: int = _env_int("ALGPRED_TIMEOUT_SECONDS", 300)
    # AlgPred2's own default ML_Score/Hybrid Score threshold (see 'algpred2.py -h').
    ALGPRED_THRESHOLD: float = _env_float("ALGPRED_THRESHOLD", 0.3)
    # AlgPred2 model: 1 = pure ML (a Random Forest over amino acid
    # composition, with no real homology); 2 = hybrid RF+BLAST+MERCI (compared
    # against the real IgE allergen database and documented IgE motifs, AUC
    # 0.98/MCC 0.85 in the original paper, Sharma et al. 2021, PMID 33201237).
    # The default is 2: pure ML mode was found to mark candidates as
    # "Allergen" (the NPNV repeats of CSP, for instance) with no homology and
    # no real IgE motif behind them -- an artefact of composition rather than
    # biology.
    ALGPRED_MODEL: int = _env_int("ALGPRED_MODEL", 2)

    # --- MHC-I/II cleavage (NetCleave, LOCAL, retrained in house) ---
    # Separate installation (dedicated venv + IEDB/UniProt/UniParc downloaded
    # locally for retraining, see netcleave_src/data/databases/), open source
    # (MIT), fully local through a subprocess. Lives in
    # scipion-chem-netcleave/, a sibling repository, so its default is
    # resolved from _TOOLS_ROOT.
    NETCLEAVE_PYTHON_BIN: str = _env_str(
        "NETCLEAVE_PYTHON_BIN",
        str(_TOOLS_ROOT / "scipion-chem-netcleave" / ".venv-netcleave" / "bin" / "python"),
    )
    NETCLEAVE_SCRIPT_PATH: str = _env_str(
        "NETCLEAVE_SCRIPT_PATH",
        str(_TOOLS_ROOT / "scipion-chem-netcleave" / "netcleave_src" / "NetCleave.py"),
    )
    NETCLEAVE_TIMEOUT_SECONDS: int = _env_int("NETCLEAVE_TIMEOUT_SECONDS", 300)

    # --- N-glycosylation (StackGlyEmbed, LOCAL, dedicated venv, plain subprocess) ---
    # Separate installation (the .venv-stackglyembed venv inside
    # StackGlyEmbed/, with torch/xgboost/sklearn/transformers/tensorflow and
    # ProteinBERT installed through 'pip install git+.../protein_bert.git').
    # The three embedders it consumes (ProteinBERT, ESM-2 650M, ProtT5) load
    # entirely offline once cached (see the docstring of
    # 'StackGlyEmbed/prediction/predict_local.py'): ProtT5 is REUSED from the
    # weights already downloaded for TMbed (the same encoder,
    # Rostlab/prot_t5_xl_half_uniref50-enc), while ESM-2 650M and the
    # ProteinBERT dump (~/proteinbert_models/default.pkl) were downloaded once
    # as a SETUP step.
    STACKGLYEMBED_PYTHON_BIN: str = _env_str(
        "STACKGLYEMBED_PYTHON_BIN",
        str(_REPO_ROOT / "StackGlyEmbed" / ".venv-stackglyembed" / "bin" / "python"),
    )
    # Unlike the other engines, the script does NOT live inside the external
    # clone ('StackGlyEmbed/', ignored by git): it is our own code, see the
    # docstring of 'stackglyembed_predict_local.py' for the reason (a nested
    # repository, and git does not allow un-ignoring a file inside one).
    STACKGLYEMBED_SCRIPT_PATH: str = _env_str(
        "STACKGLYEMBED_SCRIPT_PATH",
        str(Path(__file__).resolve().parent.parent / "engines" / "stackglyembed_predict_local.py"),
    )
    # The external clone's 'prediction/' directory: this is where the pickles of
    # the already trained classifier live (power_transformer_*.sav, base_layer_pickle_files/).
    STACKGLYEMBED_MODELS_DIR: str = _env_str(
        "STACKGLYEMBED_MODELS_DIR",
        str(_REPO_ROOT / "StackGlyEmbed" / "prediction"),
    )
    STACKGLYEMBED_T5_MODEL_PATH: str = _env_str(
        "STACKGLYEMBED_T5_MODEL_PATH",
        str(_TOOLS_ROOT / "scipion-chem-tmbed" / "tmbed_src" / "tmbed" / "models" / "t5"),
    )
    STACKGLYEMBED_ESM_MODEL_NAME: str = _env_str("STACKGLYEMBED_ESM_MODEL_NAME", "facebook/esm2_t33_650M_UR50D")
    # Generous by default: a cold load of three models (ProteinBERT + ESM-2
    # 650M + ProtT5) on CPU before the first site is processed.
    STACKGLYEMBED_TIMEOUT_SECONDS: int = _env_int("STACKGLYEMBED_TIMEOUT_SECONDS", 900)

    # --- Phase 3b: transmembrane/signal-peptide masking (TMbed, LOCAL) ---
    # The same engine that backs the Scipion plugin 'scipion-chem-tmbed' (a
    # sibling repository, see its README.rst), reused here through a plain
    # subprocess over its dedicated venv -- no code from the Scipion plugin
    # (which depends on 'pwchem') is imported, only the 'tmbed' binary of its
    # venv. It runs over the FULL sequence of each accession (not per
    # candidate peptide, unlike 4b/4c) and marks, in the annotated union of
    # Phase 3, any region falling inside a transmembrane helix/strand or the
    # N-terminal signal peptide, BEFORE BLASTp (Phase 4) -- those residues are
    # not accessible to antibodies in the mature, membrane-anchored protein
    # (or, in the case of the signal peptide, are cleaved off and form no part
    # of the mature protein), so proposing them as a B-cell epitope makes no
    # biological sense.
    #
    # The ProtT5-XL-U50 weights (~2.4 GB) are NOT downloaded at run time (the
    # project's local-only, no-scraping policy): they are already cached on
    # disk, and they are the SAME weights StackGlyEmbed reuses for its own
    # ProtT5 (see STACKGLYEMBED_T5_MODEL_PATH above, the same encoder
    # Rostlab/prot_t5_xl_half_uniref50-enc).
    TMBED_PYTHON_BIN: str = _env_str(
        "TMBED_PYTHON_BIN",
        str(_TOOLS_ROOT / "scipion-chem-tmbed" / ".venv-tmbed" / "bin" / "python"),
    )
    TMBED_BINARY_NAME: str = _env_str("TMBED_BINARY_NAME", "tmbed")
    TMBED_MODEL_DIR: str = _env_str(
        "TMBED_MODEL_DIR",
        str(_TOOLS_ROOT / "scipion-chem-tmbed" / "tmbed_src" / "tmbed" / "models" / "t5"),
    )
    # TMbed's output format '1': it collapses the confidence levels of
    # strand/helix into a single uppercase letter per class (B/H), reports the
    # signal peptide as 'S' and non-membrane residues as 'i'/'o' (inside/
    # outside) -- see the docstring of `src/engines/tmbed_engine.py` for the
    # criterion deciding which letters become a masked region.
    TMBED_OUT_FORMAT: str = "1"
    # A CPU-only machine (the same one confirmed in signalp_engine.py): the GPU
    # is disabled by default, adjustable through TMBED_USE_GPU=1 when running
    # on another machine with a GPU available.
    TMBED_USE_GPU: bool = _env_bool("TMBED_USE_GPU", False)
    TMBED_THREADS: int = _env_int("TMBED_THREADS", 4)
    # Single-residue regions are already biologically informative for TMbed
    # (unlike BEPIPRED_MIN_EPITOPE_LENGTH and its kin, which filter
    # sliding-window noise): no minimum length filter by default, matching the
    # Scipion protocol's own default (`ProtTMbedPredict.minRegionLength`).
    TMBED_MIN_REGION_LENGTH: int = _env_int("TMBED_MIN_REGION_LENGTH", 1)
    # Generous by default: it includes generating the ProtT5 embeddings on CPU
    # (on the fly, with no separate embedding cache) before predicting.
    TMBED_TIMEOUT_SECONDS: int = _env_int("TMBED_TIMEOUT_SECONDS", 1800)
    TMBED_MAX_MEMORY_MB: int = _env_int("TMBED_MAX_MEMORY_MB", 0)

    # --- Cross-reference against known bnAbs (LANL Immunology DB + CATNAP, plain pandas, no network) ---
    # Replaces bNAber (dead domain, see the docstring of lanl_catnap_engine.py).
    # It needs no separate venv: pandas is already in the environment that runs pipeline.py.
    LANL_AB_ALL_PATH: str = _env_str(
        "LANL_AB_ALL_PATH",
        str(_REPO_ROOT / "reference_db" / "lanl_immunology" / "ab_all.csv"),
    )
    CATNAP_ABS_PATH: str = _env_str(
        "CATNAP_ABS_PATH",
        str(_REPO_ROOT / "reference_db" / "catnap" / "abs_2026-07-01.txt"),
    )
    LANL_CATNAP_MIN_OVERLAP: int = _env_int("LANL_CATNAP_MIN_OVERLAP", 6)

    # --- Phase 6c: regions with documented protection/neutralization (IEDB, LOCAL) ---
    # A generalization of Phase 6 (LANL/CATNAP, specific to HIV) to any
    # pathogen under study: an ALREADY FILTERED subset (3429 rows) of IEDB's
    # B-cell bulk export (iedb.org), persisted locally -- the raw CSV
    # (1,688,617 rows / 3.24 GB) is NOT distributed with the repository; it is
    # filtered ONCE as a SETUP step. See the full docstring of
    # ``src.engines.iedb_engine`` for the exact filtering criterion and the
    # regeneration command.
    IEDB_BCELL_REFERENCE_PATH: str = _env_str(
        "IEDB_BCELL_REFERENCE_PATH",
        str(_REPO_ROOT / "reference_db" / "iedb" / "bcell_protective_epitopes.csv"),
    )
    # The same threshold and the same rationale as LANL_CATNAP_MIN_OVERLAP.
    IEDB_MIN_OVERLAP: int = _env_int("IEDB_MIN_OVERLAP", 6)

    # --- Phase 7: automatic assembly of the multi-epitope construct ---
    # A fixed top N per class, not exposed as a CLI flag (unlike other
    # thresholds in this project). See the docstring of
    # 'construct_assembly.py' for the exact ranking criterion per class and
    # the literature sources for each linker.
    CONSTRUCT_TOP_N_PER_CLASS: int = _env_int("CONSTRUCT_TOP_N_PER_CLASS", 3)
    # Unlike HTL/CTL (a fixed window imposed by NetMHCIIpan/NetMHCpan, see
    # 'sequence_f5' in 'construct_assembly.py'), a B-cell candidate comes from
    # the Phase 3 union and may arrive merged to dozens of aa. Beyond this
    # length it is trimmed to the sub-window with the highest per-residue
    # score (see '_trim_long_bcell_candidates' in 'construct_assembly.py').
    CONSTRUCT_BCELL_MAX_LENGTH: int = _env_int("CONSTRUCT_BCELL_MAX_LENGTH", 20)
    # Unlike MAX_LENGTH (a trim backed by a real engine score), this is a
    # DESIGN assumption rather than a tool finding: no B-cell engine certifies
    # that the flanking residues added are antigenic -- see the docstring of
    # '_pad_short_bcell_candidates' in 'construct_assembly.py' for the reasoning.
    CONSTRUCT_BCELL_FLANK_THRESHOLD: int = _env_int("CONSTRUCT_BCELL_FLANK_THRESHOLD", 15)
    CONSTRUCT_BCELL_FLANK_PADDING: int = _env_int("CONSTRUCT_BCELL_FLANK_PADDING", 3)
    CONSTRUCT_LINKER_BCELL: str = _env_str("CONSTRUCT_LINKER_BCELL", "KK")
    CONSTRUCT_LINKER_HTL: str = _env_str("CONSTRUCT_LINKER_HTL", "GPGPG")
    CONSTRUCT_LINKER_CTL: str = _env_str("CONSTRUCT_LINKER_CTL", "AAY")
    CONSTRUCT_LINKER_INTERBLOCK: str = _env_str("CONSTRUCT_LINKER_INTERBLOCK", "GPGPG")
    # The rigid EAAAK linker (Arai et al. 2001), used ONLY when an adjuvant is
    # passed through the optional parameter of 'assemble_construct' -- no
    # adjuvant is chosen by default (see the module docstring).
    CONSTRUCT_LINKER_ADJUVANT: str = _env_str("CONSTRUCT_LINKER_ADJUVANT", "EAAAK")

    # --- Phase 8a: construct toxicity (ToxinPred2, LOCAL) ---
    # Unlike ToxinPred3.0 (intended for short peptides), the Raghava group
    # themselves recommend ToxinPred2 for full-length proteins and constructs.
    # Fully local: the ONNX model, the blastp binary and the MERCI motif
    # database are all EMBEDDED in the pip package (~45MB), with nothing to
    # download separately. Its venv holds Python 3.10 + pandas==1.5.3 +
    # numpy<2 (see the docstring of toxinpred_engine.py: the packaged script
    # uses 'to_csv(..., sep="\n")', which pandas>=2 rejects, and the numpy>=2
    # ABI breaks against the pandas 1.5.3 it needs).
    TOXINPRED2_PYTHON_BIN: str = _env_str(
        "TOXINPRED2_PYTHON_BIN",
        str(_REPO_ROOT / ".venv-toxinpred2" / "bin" / "python"),
    )
    TOXINPRED2_BINARY_NAME: str = _env_str("TOXINPRED2_BINARY_NAME", "toxinpred2")
    TOXINPRED2_THRESHOLD: float = _env_float("TOXINPRED2_THRESHOLD", 0.6)
    TOXINPRED2_TIMEOUT_SECONDS: int = _env_int("TOXINPRED2_TIMEOUT_SECONDS", 300)
    # 1 = pure ML (a Random Forest over amino acid composition), 2 = hybrid
    # (that same RF + BLAST against the toxin database + MERCI motifs). The
    # default is 1 ON PURPOSE: hybrid mode already works (see
    # toxinpred2_hybrid_shim.py), but enabling it adds three evidence columns
    # to '*_construct_check.csv' and turns 'toxinpred_score' from an ML
    # score into a Hybrid Score, so it is a decision that forces the
    # validation panel to be run again, as ALGPRED_MODEL did in its day.
    TOXINPRED2_MODEL: int = _env_int("TOXINPRED2_MODEL", 1)

    # --- Phase 8b: intrinsic antigenicity of the construct (IApred, LOCAL) ---
    # A replacement for VaxiJen (ruled out as not open source, with no local
    # standalone or API -- see the docstring of iapred_engine.py). A plain SVM
    # over physicochemical features, with no PyTorch or TensorFlow. It scores
    # the FULL SEQUENCE rather than each residue (unlike
    # BepiPred/EpiDope/DiscoTope/ScanNet in Phase 2) -- exactly what is needed
    # at the construct level.
    IAPRED_PYTHON_BIN: str = _env_str(
        "IAPRED_PYTHON_BIN",
        str(_REPO_ROOT / "IApred" / ".venv-iapred" / "bin" / "python"),
    )
    IAPRED_HOME: str = _env_str("IAPRED_HOME", str(_REPO_ROOT / "IApred"))
    IAPRED_SCRIPT_NAME: str = _env_str("IAPRED_SCRIPT_NAME", "IApred.py")
    IAPRED_TIMEOUT_SECONDS: int = _env_int("IAPRED_TIMEOUT_SECONDS", 300)

    # --- Phase 8c: construct allergenicity (AlgPred2, REUSES Phase 4b) ---
    # The same engine and venv as ALGPRED_PYTHON_BIN/ALGPRED_SCRIPT_PATH
    # above, with no new installation -- see
    # 'algpred_engine.predict_allergenicity', which already accepts any
    # sequence length by design.

    # --- Phase 8d: signal peptide of the construct (SignalP-6.0, LOCAL) ---
    # The same DTU Health Tech academic licence pattern as
    # BepiPred-3.0/NetMHCIIpan-4.3/NetMHCpan-4.2. Its venv holds Python 3.10 +
    # torch 1.13 + numpy<2 (an ABI constraint, see the docstring of
    # signalp_engine.py). The weights (~9.2GB, 'slow-sequential' mode: the
    # same RAM footprint as 'fast' and six times slower, intended for machines
    # without a GPU) are referenced through --model_dir pointing straight at
    # 'signalp-6.0/models/', without duplicating them inside the venv.
    SIGNALP_PYTHON_BIN: str = _env_str(
        "SIGNALP_PYTHON_BIN",
        str(_REPO_ROOT / ".venv-signalp" / "bin" / "python"),
    )
    SIGNALP_BINARY_NAME: str = _env_str("SIGNALP_BINARY_NAME", "signalp6")
    SIGNALP_MODEL_DIR: str = _env_str("SIGNALP_MODEL_DIR", str(_REPO_ROOT / "signalp-6.0" / "models"))
    SIGNALP_ORGANISM: str = _env_str("SIGNALP_ORGANISM", "other")
    SIGNALP_TIMEOUT_SECONDS: int = _env_int("SIGNALP_TIMEOUT_SECONDS", 300)

    @classmethod
    def setup_directories(cls) -> None:
        """Create the required data directories if they do not exist yet."""
        cls.BEPIPRED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.EPIDOPE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.FASTA_INPUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.FASTA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.DISCOTOPE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.DISCOTOPE_WEIGHTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cls.CONSERVATION_DB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cls.SCANNET_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
