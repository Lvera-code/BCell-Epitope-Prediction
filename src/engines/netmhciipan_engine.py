"""Phase 5: T-helper (MHC-II) presentation prediction via LOCAL NetMHCIIpan-4.3.

ADR - methodological pivot: MHC-I discarded, then reverted
--------------------------------------------------------------
All the MHC-I presentation prediction logic (cytotoxic CD8+ T
cells, previously served by MHCflurry/NetMHCpan) was removed from this
pipeline in an earlier version. Phase 5 evaluated exclusively
MHC-II presentation (helper CD4+ T cells), a requirement for activating a
sustained humoral response (T-B cross-talk) in subunit vaccine
design.

This decision was REVERTED later: the project scope grew (see
``netmhcpan_engine.py``) to also cover CD8+ immunogenicity
evaluation (MHC-I, NetMHCpan-4.2), as part of the extended set of
construct checks (tox/aller/antigenicity, N-glyco, TM/signal, bnAb cross-ref)
beyond the original 5-phase pipeline centred only on B-cell/T-helper. The
MHC-I prediction was NOT merged inside this Phase 5 (which remains
exclusively MHC-II, with its own independent module/report in
``netmhcpan_engine.py``): the original reason (a focus on the humoral, not
cytotoxic, response) remains valid for the final verdict of this specific
phase, so MHC-I is added as an additional parallel signal instead
of replacing or mixing with the T-helper promiscuity criterion
here.

This module is, just like ``blast_engine.py`` and ``bepipred_engine.py``, a
pure ``subprocess`` wrapper over a local binary with a DTU Health Tech
academic licence (``Settings.NETMHCIIPAN_HOME``, never hardcoded, resolved
from an environment variable). Neither ``requests`` nor any network call is used.

HLA-II promiscuity: instead of evaluating a single allele (insufficient for
population coverage), each candidate peptide is evaluated against
``IEDB_REFERENCE_PANEL`` -the reference panel of the 27 HLA-DR/DQ/DP alleles
most representative of the population (IEDB) to estimate broad coverage-
passed as-is to NetMHCIIpan's ``-a`` flag. A peptide is reported as
``'Valid Candidate'`` (promiscuous T-helper) only if it classifies as a
strong (SB) or weak (WB) binder, according to the DEFAULT %Rank
thresholds of NetMHCIIpan-4.3 itself, in at least
``Settings.NETMHCIIPAN_MIN_PROMISCUOUS_ALLELES`` distinct alleles of the panel
WITH A BINDING REGISTER IN NORMAL ORIENTATION.

Reliability for synthesis/experimental validation - inverted alleles are
DISCARDED completely, not just from the verdict: NetMHCIIpan marks
``Inverted=1`` on an allele when its
core alignment procedure (trained by Gibbs sampling over
mass spectrometry elution data) fits better reading the
peptide in reverse than in its real N->C direction. There is no
structural evidence that MHC-II presents peptides "backwards"; it is treated as an
artifact/limitation of the aligner, of lower confidence than a fit in
normal orientation. Since this pipeline feeds synthesis and experimental
validation (costly and irreversible once launched), an inverted allele
is treated as if it did NOT exist for reporting purposes: it does not count towards
promiscuity, and nor can it be the "winning" allele that determines
``core_9aa``/``min_rank_el`` (it is excluded from that calculation from the start,
it is not computed-and-discarded afterwards). Thus every number that reaches the
final table (console and CSV) is, by construction, from an allele in normal
orientation; there is no need to expose a normal/inverted breakdown in the output
because the inverted one never enters the count.
"""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config.settings import Settings
from src.utils.exceptions import ImmunogenicityExecutionError
from src.utils.logger_config import setup_logger
from src.utils.table_format import Column, print_fixed_width_table

logger = setup_logger(__name__)

# Reference panel of the 27 most representative HLA-DR/DQ/DP alleles, used by
# IEDB to estimate broad population coverage in T-helper (MHC-II) epitope
# design. Spaces are NEVER added between commas: NetMHCIIpan passes the string
# verbatim to its '-a' parser, and a space breaks the parsing of the following
# allele.
IEDB_REFERENCE_PANEL = (
    "DRB1_0101,DRB1_0301,DRB1_0401,DRB1_0405,DRB1_0701,DRB1_0802,DRB1_0901,"
    "DRB1_1101,DRB1_1201,DRB1_1302,DRB1_1501,DRB3_0101,DRB3_0202,DRB4_0101,DRB5_0101,"
    "HLA-DQA10501-DQB10201,HLA-DQA10501-DQB10301,HLA-DQA10301-DQB10302,"
    "HLA-DQA10401-DQB10402,HLA-DQA10101-DQB10501,HLA-DQA10102-DQB10602,"
    "HLA-DPA10201-DPB10101,HLA-DPA10103-DPB10201,HLA-DPA10103-DPB10401,"
    "HLA-DPA10301-DPB10402,HLA-DPA10201-DPB10501,HLA-DPA10201-DPB11401"
)

# Allele format accepted by NetMHCIIpan-4.3's '-a' flag for human
# HLA-DR/DQ/DP (the three patterns that actually occur in
# IEDB_REFERENCE_PANEL; verified: all 27 alleles of the panel match this
# regex without exception):
#   * DRB1/3/4/5: 'DRB[1345]_' plus four digits, e.g. 'DRB1_0101'.
#   * DQ:  'HLA-DQA1' + four digits + '-DQB1' + four digits, e.g. 'HLA-DQA10501-DQB10201'.
#   * DP:  'HLA-DPA1' + four digits + '-DPB1' + four digits, e.g. 'HLA-DPA10201-DPB10101'.
_ALLELE_PATTERN = re.compile(r"(DRB[1345]_\d{4}|HLA-DQA1\d{4}-DQB1\d{4}|HLA-DPA1\d{4}-DPB1\d{4})")


def validate_allele_extra(value: str) -> str:
    """Validate the format of a string of additional HLA-DR/DQ/DP alleles (``--extra-allele``).

    Intended for EARLY validation (as the ``type=`` of ``argparse`` in
    ``pipeline.py``, for instance), before any pipeline phase runs: without
    it, a misspelled allele is detected only at the end of Phase 5 (when
    NetMHCIIpan's ``.xls`` is parsed, see ``_parse_xls``), after
    BepiPred/EpiDope/BLASTp have run for nothing.

    Args:
        value: A string of comma-separated alleles WITHOUT spaces
            (NetMHCIIpan format), e.g. ``"DRB1_1602"`` or
            ``"DRB1_1602,HLA-DQA10501-DQB10201"``.

    Returns:
        ``value`` unchanged if it is valid (so it can be used directly as the
        ``type=`` of ``argparse.add_argument``).

    Raises:
        ValueError: If ``value`` is empty, contains spaces, contains empty
            tokens (double commas, or a comma at the start or end), or holds
            an allele NetMHCIIpan-4.3 would not accept (see
            ``_ALLELE_PATTERN``). The message names the invalid token(s) and
            the expected format.
    """
    if not value or not value.strip():
        raise ValueError("--extra-allele cannot be an empty string.")
    if " " in value:
        raise ValueError(
            f"--extra-allele ('{value}') cannot contain spaces: NetMHCIIpan passes the "
            "string straight to its '-a' flag and a space breaks the parsing of the next "
            "allele. Separate alleles with commas only, e.g. 'DRB1_1602,DRB1_1301'."
        )

    tokens = value.split(",")
    invalid = [t for t in tokens if not _ALLELE_PATTERN.fullmatch(t)]
    if invalid:
        raise ValueError(
            f"--extra-allele contains {len(invalid)} allele(s) with an invalid format: "
            f"{invalid}. Formats accepted by NetMHCIIpan-4.3 (human HLA-DR/DQ/DP): "
            "'DRB1_0101' / 'DRB3_0101' / 'DRB4_0101' / 'DRB5_0101' (4 digits after the "
            "underscore), 'HLA-DQA10501-DQB10201' or 'HLA-DPA10201-DPB10101' (4 digits "
            "in each block). A full valid example: 'DRB1_1602,HLA-DQA10501-DQB10201'."
        )
    return value

# Minimum footprint of the MHC-II binding core: NetMHCIIpan discards peptides
# shorter than this (or computes over a core shorter than the peptide,
# degrading the prediction).
_MIN_PEPTIDE_LENGTH = 9

# Maximum safe length for exact-peptide mode ('-p', -inptype 1). The
# NetMHCIIpan-4.3 binary (Linux_x86_64) crashes with "*** buffer overflow
# detected ***" (SIGABRT, core dump) in that mode for inputs that are too
# long -- against the real 27-allele panel of IEDB_REFERENCE_PANEL: 55 aa is
# fine, 56 aa crashes, reproducible with random content and independent of the
# particular sequence. The exact crash threshold may vary with the allele
# panel evaluated (the size of ``-a`` affects the binary's internal buffer),
# so this number holds specifically for the 27-allele panel this pipeline
# uses; if the reference panel changes, it is worth re-checking. The
# 'netMHCIIpan' wrapper (tcsh) does NOT propagate that crash as a non-zero
# exit code (see ``_require_xls_output``), so without this routing the
# pipeline would fail with a generic, undecipherable error. Peptides longer
# than this are evaluated in protein mode (FASTA, without '-p'): NetMHCIIpan
# slides a window internally (``-length``, 15 aa by default) and evaluates
# every candidate binding core inside the fragment -- the correct use of the
# tool for long fragments, rather than treating them as a single exact
# peptide. A sizeable safety margin is left (40, not 55) in case the binary's
# real limit varies between builds or allele panels.
_MAX_PEPTIDE_MODE_LENGTH = 40

_OUTPUT_COLUMNS = [
    "sequence", "core_9aa", "n_alleles_evaluated", "n_alleles_promiscuous", "promiscuous_alleles", "min_rank_el", "verdict",
]

# Fixed columns of the enriched final report (Phase 5 plus the traceback to
# Phases 3/4), see ``build_traceback_report``. The '{engine}_score' columns are
# NOT fixed here: they are detected dynamically from ``parent_df`` (see
# ``_traceback_columns``), because the subset of active engines -- and hence
# of '{engine}_score' columns present in the Phase 3 consensus table, see
# ``src.engines.consensus.build_annotated_union_table`` -- varies with the
# input route (Route 1: bepipred/epidope; Route 2: discotope/scannet; Route 3:
# all four). Before that generalization this list held 'bepipred_score' and
# 'epidope_score' as fixed entries, which broke with an ``AttributeError`` on
# Route 2 (where those two columns are absent altogether).
_TRACEBACK_BASE_COLUMNS = [
    "accession", "sequence_f5", "core_9aa", "start", "end", "origin",
    "n_alleles_promiscuous", "promiscuous_alleles", "n_alleles_evaluated", "min_rank_el",
]


def _traceback_columns(parent_df: pd.DataFrame) -> List[str]:
    """The fixed columns plus one '{engine}_score' for each engine present in ``parent_df``."""
    score_columns = [c for c in parent_df.columns if c.endswith("_score")]
    return _TRACEBACK_BASE_COLUMNS + score_columns


def _resolve_binary() -> Path:
    """Locate the local NetMHCIIpan-4.3 script and check that it is executable.

    Raises:
        ImmunogenicityExecutionError: With installation instructions if the
            script does not exist or lacks execute permission.
    """
    binary = Settings.NETMHCIIPAN_HOME / Settings.NETMHCIIPAN_BINARY_NAME
    if not binary.is_file():
        raise ImmunogenicityExecutionError(
            f"The local NetMHCIIpan-4.3 script was not found at '{binary}'. Because of "
            "academic licence restrictions, DTU Health Tech does not allow the package "
            "to be redistributed: download it by hand from "
            f"{Settings.NETMHCIIPAN_DOWNLOAD_URL} (the 'Downloads' section, an academic "
            "account is required), unpack it at the project root as "
            "'netMHCIIpan-4.3/' (or point the NETMHCIIPAN_HOME environment variable "
            "at its location), edit the 'NMHOME' line of the 'netMHCIIpan' script with "
            "the absolute installation path (a mandatory manual step according to DTU's "
            "own instructions) and try again. See README.md - Installation section."
        )
    if not os.access(binary, os.X_OK):
        raise ImmunogenicityExecutionError(
            f"The script '{binary}' is not executable. Run "
            f"'chmod +x {binary}' y vuelve a intentarlo."
        )
    return binary


def _parse_xls(xls_path: Path, n_alleles: int, allele_names: List[str]) -> pd.DataFrame:
    """Parse NetMHCIIpan's .xls and evaluate each peptide's promiscuity.

    NetMHCIIpan-4.3's multi-allele .xls has a two-row header format: a comment
    line ('#...'), a row holding each allele's name (one cell per block of
    four columns: Core/Inverted/Score_EL/Rank_EL) and the real column-name
    row. ``pandas`` automatically disambiguates the repeated 'Rank_EL', 'Core'
    and 'Inverted' as 'Rank_EL', 'Rank_EL.1', ... / 'Core', 'Core.1', ... /
    'Inverted', 'Inverted.1', ... (one per allele, in the same order as the
    panel passed to '-a'); since all three names come from the same block of
    four columns per allele, ``rank_cols[i]``, ``core_cols[i]`` and
    ``inverted_cols[i]`` always correspond to the same allele.

    Inverted alleles: they are discarded entirely before any computation, not
    merely from the verdict (see the module docstring, section "Reliability
    for synthesis and experimental validation"). Specifically, an allele whose
    ``Inverted == 1`` is excluded both from the search for the "winning"
    allele (the one with the lowest %Rank, which determines
    ``core_9aa``/``min_rank_el``) and from the ``n_alleles_promiscuous`` count:
    it is as if that allele had never been evaluated. This guarantees that
    ``core_9aa`` is ALWAYS a literal substring of the input peptide (it never
    needs reversing) and that every number returned comes from a binding
    record in normal orientation. If EVERY allele in a row is inverted, no
    normal allele is left as a candidate: ``min_rank_el`` stays at ``inf`` and
    ``n_alleles_promiscuous`` at 0, so the row comes out ``'Rejected'``
    naturally (a core is never invented from an inverted allele).

    Args:
        xls_path: Path to the raw .xls NetMHCIIpan produced.
        n_alleles: Number of alleles evaluated (it must match the number of
            'Rank_EL*'/'Core*'/'Inverted*' columns found; otherwise the .xls is
            corrupt or the panel was not applied as expected).
        allele_names: The panel's alleles IN THE SAME ORDER passed to '-a'
            (``allele_panel.split(",")``) -- ``rank_cols[i]``/``core_cols[i]``/
            ``inverted_cols[i]`` correspond to ``allele_names[i]`` (see the
            docstring above). Used to name ``promiscuous_alleles``.

    Returns:
        A DataFrame with the columns ``sequence``, ``core_9aa``,
        ``n_alleles_evaluated``, ``n_alleles_promiscuous``, ``promiscuous_alleles``,
        ``min_rank_el`` and ``verdict`` (``'Valid Candidate'`` /
        ``'Rejected'``). ``core_9aa`` is the 9 aa binding core (NetMHCIIpan's
        ``Core`` column) of the allele IN NORMAL ORIENTATION with the lowest
        %Rank for that peptide (inverted alleles are left out of this search
        from the start, see above); ``n_alleles_promiscuous`` counts only normal
        SB/WB alleles, which is also the criterion behind ``verdict``.
        ``promiscuous_alleles`` is the list of those same alleles
        (comma-separated, ``allele_names[i]`` for each ``i`` where
        ``is_binder_normal[row, i] == True``) -- needed to compute REAL
        population coverage per candidate later on (see
        ``src.engines.population_coverage``): the count alone does not
        distinguish a candidate that hits three very rare alleles from one
        that hits three globally common ones.

    Raises:
        ImmunogenicityExecutionError: If the .xls cannot be parsed or does not
            hold the expected number of 'Rank_EL'/'Core'/'Inverted' columns.
    """
    try:
        raw = pd.read_csv(xls_path, sep="\t", skiprows=2)
    except Exception as exc:
        raise ImmunogenicityExecutionError(f"The NetMHCIIpan output at '{xls_path}' could not be parsed: {exc}") from exc

    rank_cols = [c for c in raw.columns if c == "Rank_EL" or c.startswith("Rank_EL.")]
    core_cols = [c for c in raw.columns if c == "Core" or c.startswith("Core.")]
    inverted_cols = [c for c in raw.columns if c == "Inverted" or c.startswith("Inverted.")]
    if (
        len(rank_cols) != n_alleles
        or len(core_cols) != n_alleles
        or len(inverted_cols) != n_alleles
        or "Peptide" not in raw.columns
    ):
        raise ImmunogenicityExecutionError(
            f"The .xls output format of NetMHCIIpan does not match what was expected: "
            f"{len(rank_cols)} 'Rank_EL' column(s), {len(core_cols)} 'Core' column(s) "
            f"and {len(inverted_cols)} 'Inverted' column(s) were found for "
            f"{n_alleles} evaluated allele(s). Columns found: {list(raw.columns)}."
        )

    rank_matrix = raw[rank_cols].to_numpy()
    core_matrix = raw[core_cols].to_numpy()
    is_inverted = raw[inverted_cols].to_numpy().astype(bool)
    row_idx = np.arange(len(raw))

    # Inverted alleles are excluded BEFORE the "winner" is sought: they are
    # assigned %Rank=+inf so that argmin() never picks them, which means
    # ``best_allele_idx`` -- and hence ``core_9aa``/``min_rank_el`` -- always
    # comes from an allele in normal orientation. If EVERY allele in a row is
    # inverted, the whole row stays at +inf: ``min_rank_el`` comes out ``inf``
    # and ``core_9aa`` corresponds to an allele with no real binder, which is
    # correct because that row will be 'Rejected' in any case (its normal
    # ``n_alleles_promiscuous`` will also be 0).
    rank_matrix_normal = np.where(is_inverted, np.inf, rank_matrix)
    best_allele_idx = rank_matrix_normal.argmin(axis=1)
    best_core = core_matrix[row_idx, best_allele_idx]

    # Promiscuity: only normal (non-inverted) alleles with
    # Rank_EL <= NETMHCIIPAN_RANK_WEAK count. See the module docstring,
    # section "Reliability for synthesis and experimental validation".
    is_binder_normal = (rank_matrix_normal <= Settings.NETMHCIIPAN_RANK_WEAK)
    n_alleles_promiscuous = is_binder_normal.sum(axis=1)
    promiscuous_alleles = [
        ",".join(allele_names[j] for j in range(n_alleles) if is_binder_normal[i, j])
        for i in range(len(raw))
    ]

    result = pd.DataFrame(
        {
            "sequence": raw["Peptide"],
            "core_9aa": best_core,
            "n_alleles_evaluated": n_alleles,
            "n_alleles_promiscuous": n_alleles_promiscuous,
            "promiscuous_alleles": promiscuous_alleles,
            "min_rank_el": rank_matrix_normal.min(axis=1),
        }
    )
    result["verdict"] = result["n_alleles_promiscuous"].apply(
        lambda n: "Valid Candidate" if n >= Settings.NETMHCIIPAN_MIN_PROMISCUOUS_ALLELES else "Rejected"
    )
    return result[_OUTPUT_COLUMNS]


def _run_netmhciipan(
    binary: Path, mode_args: List[str], allele_panel: str, xls_path: Path, timeout: int
) -> subprocess.CompletedProcess:
    """Invoke the local binary with ``mode_args`` (input format) plus the panel and the .xls output."""
    cmd = [str(binary)] + mode_args + ["-a", allele_panel, "-xls", "-xlsfile", str(xls_path)]
    logger.info("Running NetMHCIIpan-4.3 locally: %s", " ".join(cmd))
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        raise ImmunogenicityExecutionError(
            f"NetMHCIIpan-4.3 finished with exit code {exc.returncode}: "
            f"{(exc.stderr or '<no stderr>')[:2000]}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ImmunogenicityExecutionError(f"NetMHCIIpan-4.3 exceeded the time limit of {timeout}s.") from exc


def _require_xls_output(xls_path: Path, proc: subprocess.CompletedProcess, mode_desc: str) -> None:
    """Check that the promised .xls exists: the tcsh wrapper does not propagate internal failures as exit != 0.

    Known causes: (a) exact-peptide mode with an input longer than 55 aa (a
    buffer overflow in the binary, see ``_MAX_PEPTIDE_MODE_LENGTH`` --
    ``predict_netmhciipan`` already routes around this), (b) the 'NMHOME' line
    inside the wrapper script pointing at a stale path (after the project
    directory has been moved or renamed, for instance).
    """
    if xls_path.is_file():
        return
    raise ImmunogenicityExecutionError(
        f"NetMHCIIpan-4.3 ({mode_desc}) finished without error (exit 0) but did not write the "
        f"expected output file at '{xls_path}'. Known causes: an input peptide exceeds "
        f"the limit of the mode in use (check Settings._MAX_PEPTIDE_MODE_LENGTH), or the "
        f"'NMHOME' line inside '{Settings.NETMHCIIPAN_HOME / Settings.NETMHCIIPAN_BINARY_NAME}' "
        f"points at a stale path (for instance if the project folder was moved) -in that "
        f"case, edit that line with the CURRENT absolute path of "
        f"'{Settings.NETMHCIIPAN_HOME.resolve()}' and try again-. "
        f"Process output: {(proc.stdout or '<empty>')[:1000]}"
    )


def predict_netmhciipan(
    peptides: List[str],
    output_dir: Path,
    allele_panel: str = IEDB_REFERENCE_PANEL,
    filename_prefix: str = "",
) -> pd.DataFrame:
    """Phase 5: evaluate T-helper (MHC-II) promiscuity through local NetMHCIIpan-4.3.

    It runs the local ``./netMHCIIpan-4.3/netMHCIIpan`` binary synchronously
    (``subprocess.run``) over the peptides that passed the Phase 4
    immunological tolerance filter (BLASTp, ``status == 'Safe'``), against
    the full panel of HLA-DR/DQ/DP alleles given. Each peptide is routed by
    its length (see ``_MAX_PEPTIDE_MODE_LENGTH``):

    * ``<= _MAX_PEPTIDE_MODE_LENGTH`` (40 aa) -> exact-peptide mode (``-p``):
      one output row per input peptide, with ``sequence`` being the whole
      peptide verbatim.
    * ``> _MAX_PEPTIDE_MODE_LENGTH`` -> protein mode (FASTA, without ``-p``):
      NetMHCIIpan slides a window internally and evaluates every candidate
      binding core inside the fragment; it may return SEVERAL rows per input
      peptide, each with ``sequence`` being the specific candidate core
      (shorter than the original fragment) rather than the whole fragment.
      This is the correct use of the tool for long fragments (exact-peptide
      mode crashes with a "buffer overflow" in the binary for inputs longer
      than 55 aa, see ``_MAX_PEPTIDE_MODE_LENGTH``).

    Args:
        peptides: Candidate peptides that passed Phase 4. Those shorter than
            the minimum MHC-II core footprint (9 aa) are skipped with a
            warning.
        output_dir: Directory in which to persist the raw .xls file(s)
            NetMHCIIpan returns, for traceability.
        allele_panel: Comma-separated HLA-DR/DQ/DP alleles without spaces
            (NetMHCIIpan format, e.g. ``"DRB1_0101,DRB1_0301"`` or
            ``"HLA-DQA10501-DQB10201"``), passed verbatim to the ``-a`` flag.
            ``IEDB_REFERENCE_PANEL`` (27 alleles) by default; if an additional
            allele needs covering (one specific to a population of interest,
            say), it is accepted without trouble by appending it to the
            default string (see ``--extra-allele`` in ``pipeline.py``).
        filename_prefix: Prefix (typically ``f"{input_stem}_"``) for the raw
            .xls files persisted in ``output_dir``. Without it, two successive
            runs with different inputs overwrite the same file
            (``netmhciipan_raw_peptide_mode.xls``/``..._protein_mode.xls``,
            with no accession in the name) -- confirmed as a real source of
            confusion while testing several PDBs/FASTAs in a row into the same
            ``outputs/``.

    Returns:
        A DataFrame with the columns ``sequence``, ``core_9aa``,
        ``n_alleles_evaluated``, ``n_alleles_promiscuous``, ``min_rank_el`` and
        ``verdict`` (``'Valid Candidate'`` / ``'Rejected'``). Inverted
        alleles are already excluded from all of these numbers in
        ``_parse_xls`` (see the module docstring), so they appear nowhere in
        the output. Empty if no input peptide reaches the minimum length.

    Raises:
        ImmunogenicityExecutionError: If the local script is not installed or
            not executable, the subprocess fails or exceeds the timeout, or
            the output .xls is not in the expected format.
    """
    binary = _resolve_binary()

    valid_peptides = [p for p in peptides if len(p) >= _MIN_PEPTIDE_LENGTH]
    skipped = len(peptides) - len(valid_peptides)
    if skipped:
        logger.warning(
            "%d peptide(s) shorter than the minimum MHC-II footprint (%d aa) were skipped.",
            skipped, _MIN_PEPTIDE_LENGTH,
        )
    if not valid_peptides:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    short_peptides = [p for p in valid_peptides if len(p) <= _MAX_PEPTIDE_MODE_LENGTH]
    long_peptides = [p for p in valid_peptides if len(p) > _MAX_PEPTIDE_MODE_LENGTH]
    if long_peptides:
        logger.info(
            "%d peptide(s) > %d aa will be evaluated in protein mode (NetMHCIIpan's own "
            "internal sliding window) to avoid the known buffer overflow of exact peptide "
            "mode with long inputs.",
            len(long_peptides), _MAX_PEPTIDE_MODE_LENGTH,
        )

    allele_names = [a for a in allele_panel.split(",") if a]
    n_alleles = len(allele_names)
    output_dir.mkdir(parents=True, exist_ok=True)

    result_frames = []
    with tempfile.TemporaryDirectory(prefix="netmhciipan_") as tmp:
        tmp_dir = Path(tmp)

        if short_peptides:
            pep_path = tmp_dir / "peptides.pep"
            pep_path.write_text("\n".join(short_peptides) + "\n", encoding="utf-8")
            xls_path = tmp_dir / "peptide_mode_output.xls"
            proc = _run_netmhciipan(
                binary, ["-p", "-f", str(pep_path)], allele_panel, xls_path, Settings.NETMHCIIPAN_TIMEOUT_SECONDS
            )
            _require_xls_output(xls_path, proc, mode_desc="exact peptide mode")
            result_frames.append(_parse_xls(xls_path, n_alleles, allele_names))
            shutil.copyfile(xls_path, output_dir / f"{filename_prefix}netmhciipan_raw_peptide_mode.xls")

        if long_peptides:
            fasta_path = tmp_dir / "fragments.fasta"
            with fasta_path.open("w", encoding="utf-8") as fh:
                for i, seq in enumerate(long_peptides):
                    fh.write(f">candidate_{i}\n{seq}\n")
            xls_path = tmp_dir / "protein_mode_output.xls"
            proc = _run_netmhciipan(binary, ["-f", str(fasta_path)], allele_panel, xls_path, Settings.NETMHCIIPAN_TIMEOUT_SECONDS)
            _require_xls_output(xls_path, proc, mode_desc="protein mode (sliding window)")
            result_frames.append(_parse_xls(xls_path, n_alleles, allele_names))
            shutil.copyfile(xls_path, output_dir / f"{filename_prefix}netmhciipan_raw_protein_mode.xls")

    if not result_frames:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)
    return pd.concat(result_frames, ignore_index=True)


def print_th_report(report_df: pd.DataFrame, allele_panel: str = IEDB_REFERENCE_PANEL) -> None:
    """Print the final T-helper (MHC-II) promiscuity report.

    It lists only the peptides/windows with ``verdict == 'Valid
    Candidate'`` -- the rejected ones (including any that would have passed only
    thanks to inverted alleles) were already discarded by ``_parse_xls`` and
    contribute nothing to a report meant for synthesis and experimental
    validation. The closing summary does use the total evaluated as its
    denominator, so it stays clear what proportion of the sweep passed the
    filter.
    """
    if report_df.empty:
        print("There are no Phase 4 candidate peptides to evaluate against the HLA-DR panel.")
        return

    valid_df = report_df[report_df["verdict"] == "Valid Candidate"]
    n_alleles = len([a for a in allele_panel.split(",") if a])

    if valid_df.empty:
        print("No peptide/window passed the T-helper promiscuity threshold (see the Summary).")
    else:
        seq_width = max(20, valid_df["sequence"].str.len().max() + 2)
        columns = [
            Column("Sequence", lambda r: r.sequence, seq_width, "<"),
            Column("Promiscuous alleles", lambda r: str(r.n_alleles_promiscuous), 19, ">"),
            Column("/", lambda r: "/", 1, ">"),
            Column("panel", lambda r, n=n_alleles: str(n), 7, "<"),
            Column("Min %Rank", lambda r: f"{r.min_rank_el:.3f}", 12, ">"),
        ]
        print_fixed_width_table(valid_df.itertuples(index=False), columns)

    n_ok = len(valid_df)
    print(f"\nPhase 5 summary: {n_ok}/{len(report_df)} promiscuous T-helper candidate(s) approved.")


def _deduplicate_protein_mode_windows(traceback_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse redundant protein-mode windows that carry no new information.

    Protein mode (``predict_netmhciipan``, fragments longer than 40 aa) slides
    a 15 aa window one residue at a time, so the same 9 aa binding core
    usually "wins" (is the allele with the best %Rank) in several consecutive
    windows -- these are not distinct epitopes but the same prediction seen
    from neighbouring offsets. Merge rule (agreed explicitly; it is NOT
    positional overlap but an EXACT match of two values):

    * Rows are grouped by ``(accession, core_9aa, n_alleles_promiscuous)`` --
      the same 9 aa core LETTER BY LETTER and the same promiscuity count. From
      each group with more than one row, only the one with the lowest
      ``min_rank_el`` (the strongest binder) is kept; the rest are discarded
      without trace (no new fragment is reconstructed, one of the original
      windows is kept as it is).
    * If the core differs by even one amino acid, or if the promiscuity
      differs (even with an identical core), the rows are NOT merged: each is
      a distinct prediction and both are reported. This is deliberate, so as
      not to lose information relevant to synthesis and experimental
      validation: two windows with the same core but different promiscuity
      reflect a real difference in how many HLA alleles recognize that exact
      binding register.

    Args:
        traceback_df: The table already traced back to Phases 3/4 (the columns
            of ``_traceback_columns``), before deduplication.

    Returns:
        The same schema as ``traceback_df``, with the redundant rows
        collapsed. Empty if ``traceback_df`` is empty.
    """
    if traceback_df.empty:
        return traceback_df

    best_idx = traceback_df.groupby(
        ["accession", "core_9aa", "n_alleles_promiscuous"], sort=False
    )["min_rank_el"].idxmin()
    return traceback_df.loc[best_idx].sort_index().reset_index(drop=True)


def build_traceback_report(report_df: pd.DataFrame, parent_df: pd.DataFrame) -> pd.DataFrame:
    """Match the 'Valid Candidate' rows of Phase 5 with their region of origin in Phases 3/4.

    In protein mode (fragments longer than ``_MAX_PEPTIDE_MODE_LENGTH``, see
    ``predict_netmhciipan``), ``report_df['sequence']`` is a core shorter than
    the Phase 3/4 fragment it came from (NetMHCIIpan obtained it by sliding a
    window internally), so there is no 1:1 positional relation between the two
    tables. To recover the real accession/origin/coordinates, each Phase 5
    ``sequence`` is sought as a literal substring inside
    ``parent_df['sequence']`` (the complete region of the annotated union,
    Phase 3) and the absolute position is recomputed by adding the index of
    the match to that region's original ``start``. In exact-peptide mode
    (short fragments) this search also works: the match falls at index 0
    because ``sequence`` is identical to the whole parent peptide.

    After the traceback, redundant protein-mode windows are collapsed through
    ``_deduplicate_protein_mode_windows`` (see its docstring for the exact
    merge rule).

    Args:
        report_df: Output of ``predict_netmhciipan`` (it includes rejected
            rows; here it is filtered to ``verdict == 'Valid Candidate'``).
        parent_df: The Phase 3/4 table (``union_df``, or Phase 4's
            ``safe_df``, which keeps all its columns): it must hold
            ``accession``, ``start``, ``sequence``, ``origin`` and at least one
            ``'{engine}_score'`` column per region (see
            ``_traceback_columns``: the exact subset of engines present varies
            with the input route, and no assumption is made about which
            exist).

    Returns:
        A DataFrame with the ``_TRACEBACK_BASE_COLUMNS`` plus one
        ``'{engine}_score'`` for each engine present in ``parent_df`` (one row
        per non-redundant candidate/region match; normally 1:1, but if the same
        core appears in more than one region of ``parent_df``, one row is
        reported for each rather than choosing arbitrarily). Candidates that
        cannot be placed in any parent region (which should not happen under
        normal conditions) are skipped with a warning in the log, so that no
        invented coordinates are reported.
    """
    columns = _traceback_columns(parent_df)

    if report_df.empty or parent_df.empty:
        return pd.DataFrame(columns=columns)

    valid_df = report_df[report_df["verdict"] == "Valid Candidate"]
    if valid_df.empty:
        return pd.DataFrame(columns=columns)

    score_columns = [c for c in columns if c.endswith("_score")]

    records = []
    for candidate in valid_df.itertuples(index=False):
        matches = parent_df[parent_df["sequence"].str.contains(candidate.sequence, regex=False, na=False)]
        if matches.empty:
            logger.warning(
                "Candidate '%s' could not be traced back to any Phase 3/4 region; "
                "it is left out of the final enriched report.",
                candidate.sequence,
            )
            continue
        for parent in matches.itertuples(index=False):
            offset = parent.sequence.find(candidate.sequence)
            start_real = parent.start + offset
            end_real = start_real + len(candidate.sequence) - 1
            record = {
                "accession": parent.accession,
                "sequence_f5": candidate.sequence,
                "core_9aa": candidate.core_9aa,
                "start": start_real,
                "end": end_real,
                "origin": parent.origin,
                "n_alleles_promiscuous": candidate.n_alleles_promiscuous,
                "promiscuous_alleles": candidate.promiscuous_alleles,
                "n_alleles_evaluated": candidate.n_alleles_evaluated,
                "min_rank_el": candidate.min_rank_el,
            }
            for score_col in score_columns:
                record[score_col] = getattr(parent, score_col)
            records.append(record)

    traceback_df = pd.DataFrame.from_records(records, columns=columns)
    return _deduplicate_protein_mode_windows(traceback_df)


# ANSI highlighting (bold plus yellow) of the 9 aa core inside the F5 sequence
# column in ``print_traceback_table``. It affects terminal printing only,
# never the persisted CSV. A single colour: there is no need to distinguish
# inverted alleles, because ``core_9aa`` (see ``_parse_xls``) never comes from
# one -- they are excluded at the computation stage rather than highlighted in
# a different colour in the output.
_CORE_ANSI_START = "\033[1;33m"
_CORE_ANSI_END = "\033[0m"


def _core_span_in_sequence(sequence: str, core: str) -> Optional[Tuple[int, int]]:
    """Locate the ``[start, end)`` range of ``sequence`` that corresponds to ``core``.

    ``core`` is not always a LITERAL substring of ``sequence`` -- NetMHCpan
    builds it by aligning a theoretical 9 aa core against the real window, and
    that alignment may hold:

    * An insertion marked with a literal hyphen (windows shorter than 9 aa,
      e.g. ``FTP-PHGGL`` for the 8 aa sequence ``FTPPHGGL``): the hyphen never
      appears in ``sequence``, so searching for it as a literal substring
      fails.
    * An UNMARKED deletion (windows longer than 9 aa, e.g. the core
      ``FFPDHQLAF`` for the 11 aa sequence ``FFPDHQLDPAF``: NetMHCpan omits
      two residues from the middle without leaving any character to mark the
      gap): this also fails as a literal substring, even though the letters of
      ``core`` DO all appear in ``sequence``, in the same order, merely not
      consecutively.

    Both cases are resolved by the same mechanism: any hyphen is stripped from
    ``core`` and its letters are sought as a SUBSEQUENCE (same order, gaps
    allowed) inside ``sequence``, left to right without backtracking. The
    range returned runs from the first matched letter to the last, INCLUDING
    the intervening residues the core skips -- the full interaction stretch is
    highlighted rather than only the core's exact letters (more legible in a
    terminal than a discontinuous highlight, and in the hyphen case the
    stretch ends up being the whole of ``sequence``, which is also the correct
    reading: in an 8 aa window the core occupies practically the entire
    peptide).

    Returns ``None`` if no letter could be aligned (which should not happen in
    practice: ``core`` always comes from the same allele/window as
    ``sequence``, never from an inverted allele -- see the class docstring --
    but it is handled for robustness).
    """
    core_letters = core.replace("-", "")
    if not core_letters:
        return None
    positions = []
    pos = 0
    for letter in core_letters:
        idx = sequence.find(letter, pos)
        if idx == -1:
            return None
        positions.append(idx)
        pos = idx + 1
    return positions[0], positions[-1] + 1


def print_traceback_table(traceback_df: pd.DataFrame, require_exact_core: bool = False) -> None:
    """Print the table of valid candidates, enriched with their traceback to Phase 3.

    The 9 aa binding core is highlighted in colour directly inside the F5
    sequence column, so it can be located at a glance without crossing to the
    'Core (9 aa)' column.

    The colour is injected AFTER ``pandas`` has already formatted and aligned
    the whole table as plain text (``to_string()``), never before: ANSI codes
    take up no visible space in the terminal but DO count towards ``len()``,
    so inserting them into the cells before formatting throws off the column
    width pandas computes (confirmed empirically: a coloured cell that is
    shorter than its neighbours in plain text looks like the longest one to
    pandas, and knocks the whole column and those to its right out of place).
    Instead, the core's exact position inside each already-formatted line is
    located -- first finding which range of that line the F5 sequence falls
    in, so the match is not confused with the 'Core (9 aa)' column itself if
    it holds the same text -- and the colour is injected there, without adding
    or removing any visible character.

    Args:
        require_exact_core: Controls HOW the core is sought inside F5, and the
            difference has a real biological reason (it is not merely a visual
            adjustment):

            * ``False`` (default, Phase 5/MHC-II): uses
              ``_core_span_in_sequence`` (subsequence, gaps allowed).
              NetMHCIIpan has an OPEN groove at both ends -- the 9 aa core it
              finds is always a REAL, contiguous stretch inside F5 (it never
              needs to insert or delete residues, it merely picks the best 9 aa
              register inside the given peptide), so the highlight remains
              partial and meaningful: what is left uncoloured is genuine
              flank, not an artefact.
            * ``True`` (Phase 5b/MHC-I): uses a LITERAL ``sequence.find(core)``
              with no fallback -- NetMHCpan has a CLOSED groove at both ends,
              so F5 and the theoretical 9 aa core almost never coincide for
              8/10/11 aa windows (a core with an inserted hyphen, or with one
              or two residues deleted from the middle, see
              ``_core_span_in_sequence``). Confirmed empirically: the
              subsequence fallback ended up highlighting 100% of F5 in EVERY
              MHC-I case (NetMHCpan's gaps and deletions never touch the P1/PΩ
              anchor positions, which are the peptide's two ends, so the first
              and last letter always match at the edge and the highlight no
              longer distinguished anything). With ``True``, colour is applied
              only when F5 is exactly a 9-mer (core = F5 letter by letter);
              the 8/10/11-mers are left uncoloured -- which is correct, as
              there is no "core within flank" to highlight there: the whole
              short peptide IS the core.

    When a run covers several input proteins (a multi-record FASTA, e.g.
    ``inputs/MonkeyPox/mpxv_targets.fasta`` with six accessions), the rows are
    sorted by ``accession``/``start`` -- rather than left in
    ``predict_netmhciipan``'s internal order (short peptides in exact mode
    first, long ones afterwards, unrelated to the order of the input proteins)
    -- and a separator line is printed whenever the accession changes, so each
    protein reads as a block of its own instead of one continuous list.

    Conditional ``NetCleave`` column: this same function is reused for Phase 5
    (MHC-II, which never runs NetCleave) and Phase 5b (MHC-I, which does) --
    the column is added only if ``traceback_df`` carries
    ``netcleave_c_term_match`` (annotated by
    ``netcleave_engine.annotate_cterm_cleavage`` BEFORE this function is
    called, see ``pipeline.phase_5b_tc_promiscuity``), so in Phase 5 the table
    looks exactly as it did before.

    Conditional ``Pop. coverage`` column (same logic): it appears if
    ``traceback_df`` carries ``population_coverage_pct`` (annotated by
    ``src.engines.population_coverage.annotate_population_coverage`` in both
    phases). ``'-'`` means the candidate has no promiscuous allele with a
    known frequency (see that module's docstring for the known data gaps), not
    that the column itself is absent.
    """
    if traceback_df.empty:
        print("There are no valid candidates with a traceback to Phase 3 to show.")
        return

    display_df = traceback_df.sort_values(["accession", "start"]).reset_index(drop=True)
    display_df["Promiscuity"] = (
        display_df["n_alleles_promiscuous"].astype(str) + "/" + display_df["n_alleles_evaluated"].astype(str)
    )
    has_netcleave = "netcleave_c_term_match" in display_df.columns
    if has_netcleave:
        display_df["NetCleave"] = display_df["netcleave_c_term_match"].map({True: "Yes", False: "No"})
    has_coverage = "population_coverage_pct" in display_df.columns
    if has_coverage:
        display_df["Pop. coverage"] = display_df["population_coverage_pct"].apply(
            lambda v: f"{v:.1f}%" if pd.notna(v) else "-"
        )
    display_df = display_df.rename(
        columns={
            "accession": "Accession",
            "sequence_f5": "15-mer/peptide (F5 sequence)",
            "core_9aa": "Core (9 aa)",
            "start": "Start",
            "end": "End",
            "origin": "Origin",
            "min_rank_el": "Min %Rank",
        }
    )
    seq_col = "15-mer/peptide (F5 sequence)"
    core_col = "Core (9 aa)"
    columns_order = [
        "Accession", seq_col, core_col, "Start", "End",
        "Origin", "Promiscuity", "Min %Rank",
    ]
    if has_netcleave:
        columns_order.append("NetCleave")
    if has_coverage:
        columns_order.append("Pop. coverage")
    display_df = display_df[columns_order].reset_index(drop=True)

    # max_colwidth=None disables pandas' '...' truncation: with the text
    # truncated, the search for the full sequence inside the line (further
    # down) would fail and the highlight would be lost.
    lines = display_df.to_string(index=False, max_colwidth=None).split("\n")
    header_line = lines[0]
    separator = "-" * len(header_line)
    print(header_line)
    print(separator)

    accessions = display_df["Accession"].tolist()
    rows = zip(lines[1:], display_df[seq_col], display_df[core_col], accessions)
    prev_accession = None
    for line, sequence, core, accession in rows:
        if prev_accession is not None and accession != prev_accession:
            print(separator)
        prev_accession = accession

        seq_start = line.find(sequence)
        if seq_start == -1:
            print(line)
            continue
        if require_exact_core:
            core_offset = sequence.find(core)
            span = (core_offset, core_offset + len(core)) if core_offset != -1 else None
        else:
            span = _core_span_in_sequence(sequence, core)
        if span is None:
            print(line)
            continue
        core_start = seq_start + span[0]
        core_end = seq_start + span[1]
        print(f"{line[:core_start]}{_CORE_ANSI_START}{line[core_start:core_end]}{_CORE_ANSI_END}{line[core_end:]}")
