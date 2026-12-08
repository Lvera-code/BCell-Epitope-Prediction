"""Cytotoxic T-cell immunogenicity (MHC-I) via LOCAL NetMHCpan-4.2.

ADR: MHC-I discarded, then reverted
----------------------------------------
See the docstring of ``netmhciipan_engine.py`` for the full history. This
module is the reintroduction of MHC-I, as part of the extended set of
construct checks (tox/aller/antigenicity, N-glyco, TM/signal,
bnAb cross-ref) beyond the original 5-phase pipeline. It is deliberately
NOT merged with Phase 5 (NetMHCIIpan, T-helper/MHC-II): they are biologically
distinct antigen presentation pathways (professional presenting
cell vs. any nucleated cell; cytotoxic CD8+ vs. helper CD4+;
different peptide length rules -8-11 aa vs. a 9 aa core inside
a flexible window-), so they are reported as independent verdicts in
parallel, never mixed into a single "promiscuity" figure.

Just like ``netmhciipan_engine.py``, ``blast_engine.py`` and
``bepipred_engine.py``: a pure ``subprocess`` wrapper over a local binary
with a DTU Health Tech academic licence (``Settings.NETMHCPAN_HOME``, never
hardcoded). Neither ``requests`` nor any network call is used.

HLA-I promiscuity: each candidate peptide is evaluated against
``Settings.NETMHCPAN_REFERENCE_PANEL`` -a reference panel of representative
HLA-A/B/C alleles, passed as-is to the ``-a`` flag. A peptide is
reported as ``'Valid Candidate'`` (promiscuous cytotoxic T-cell) only if it
classifies as a strong (SB) or weak (WB) binder, according to
``Settings.NETMHCPAN_RANK_STRONG``/``NETMHCPAN_RANK_WEAK`` (0.5/2.0 by
default, DIFFERENT from those of NetMHCIIpan, 1.0/5.0: MHC-I has its own
%Rank scale, not comparable 1:1), in at least
``Settings.NETMHCPAN_MIN_PROMISCUOUS_ALLELES`` distinct alleles of the panel.

**Panel composition:**
- **HLA-A/B (12 alleles, unchanged since the original design):**
  representative of the 12 HLA class I supertypes of Sidney et al. 2008
  ("HLA class I supertypes: a revised and updated classification",
  Immunome Res 4:2). That paper classifies ~700 HLA-A/-B alleles into 12
  supertypes, but does NOT cover HLA-C at all (confirmed by reading the
  paper). The IEDB panel of 27 alleles for MHC-II
  (``netmhciipan_engine.IEDB_REFERENCE_PANEL``) is not the precedent
  here either: the most cited HOMOLOGOUS MHC-I panel for population
  coverage (Weiskopf et al. 2013, PNAS, "Comprehensive analysis of dengue
  virus-specific responses...", the "27 allele panel" that IEDB
  popularized for class I) is ALSO exclusively HLA-A/B (16 A + 11 B),
  meaning that the historical absence of HLA-C in this module was not a
  deliberate decision of this project, but reproduced a real and
  well documented omission in the two most cited references of the field
  for MHC-I panels.
- **HLA-C (11 alleles):** `HLA-C01:02`, `HLA-C03:04`,
  `HLA-C04:01`, `HLA-C05:01`, `HLA-C06:02`, `HLA-C07:01`, `HLA-C07:02`,
  `HLA-C08:02`, `HLA-C12:03`, `HLA-C15:02`, `HLA-C16:01`. HLA-C IS a
  real CD8+ restriction element (only historically less
  characterized and expressed at the cell surface at a lower level than
  HLA-A/B). There is no classification of HLA-C "supertypes" as
  clean/unique as that of Sidney 2008 for A/B (the C1/C2 division that IS
  well established is about residues 77/80 relevant for ligands
  of NK cell KIR receptors, a classification axis different from that of
  T cell peptide binding specificity). These 11 alleles were
  chosen for being the ones that appear consistently in two
  independent sources: (a) Rasmussen et al. 2014, J Immunol 193(10):4790-4801,
  "Uncovering the Peptide-Binding Specificities of HLA-C...", 17 of the
  most globally common HLA-C alleles, chosen by population
  frequency and characterized experimentally (real binding motifs,
  not merely inferred); and (b) the criterion of a >=1% global population
  frequency threshold that IEDB recommends for population coverage
  panels, as applied by a 2020 SARS-CoV-2 vaccine design
  study that evaluated HLA-A/B/C together to maximize coverage
  (PMC7754929). The 11 chosen appear in both sources. Confirmed as
  supported by the local binary (``netMHCpan-4.2/data/allelenames`` and
  ``MHC_pseudo.dat``, verified before adding them) and validated with a
  real run against known reference epitopes (NLVPMVATV/CMV
  pp65, GILGFVFTL/Flu M1, both HLA-A*02:01) without errors.
- **``NETMHCPAN_MIN_PROMISCUOUS_ALLELES`` (3) was left UNCHANGED** when
  extending the panel from 12 to 23 alleles. This is a deliberate decision, not an
  oversight: it follows the same convention already established by
  ``netmhciipan_engine.IEDB_REFERENCE_PANEL`` (27 alleles, the same fixed
  threshold of 3, never scaled as a fraction of the panel size). That said, 3
  of 23 is a relatively more lax bar than 3 of 12. If in the future
  it is decided that "promiscuity" should scale with the panel size,
  this is the place to review; redefining that criterion is out of the scope
  of adding HLA-C to the panel.

Unlike NetMHCIIpan, the NetMHCpan-4.2 .xls does NOT have an
``Inverted`` column: the MHC-I binding core does not suffer the "backwards"
alignment artifact of the MHC-II Gibbs sampling training (a groove closed at
both ends, with no room to invert the register), so no
equivalent filter is needed here, confirmed by reading the real columns of the
.xls (see ``_parse_xls``), not assumed by analogy with NetMHCIIpan.

Buffer overflow of the binary in exact peptide mode: just like NetMHCIIpan,
NetMHCpan-4.2 (Linux_x86_64) fails with "*** buffer overflow detected ***"
(SIGABRT, core dump, exit code 0, the tcsh wrapper does NOT propagate the failure) for
peptides that are too long in ``-p`` mode: 55 aa OK, 57 aa crash, verified
both with the panel of 12 and with that of 23 alleles. The limit does NOT change with
the panel size, it is a property of the internal parsing of the peptide
length, not
of how many alleles are passed via '-a' (the same binary/buffer architecture
as NetMHCIIpan, whose limit also falls in that range). Peptides longer
than ``_MAX_PEPTIDE_MODE_LENGTH`` are routed to FASTA/protein mode (``-l``,
NetMHCpan's internal sliding window over the lengths of
``Settings.NETMHCPAN_PEPTIDE_LENGTHS``), just as ``netmhciipan_engine.py`` does.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.config.settings import Settings
from src.utils.exceptions import ImmunogenicityExecutionError
from src.utils.logger_config import setup_logger
from src.utils.table_format import Column, print_fixed_width_table

logger = setup_logger(__name__)

# Reference panel of 23 HLA-A/B/C alleles. HLA-A/B (12): representative of the
# 12 supertypes of Sidney et al. 2008 (which do not cover HLA-C). HLA-C (11):
# globally common according to Rasmussen et al. 2014, plus IEDB's criterion of
# a population frequency of at least 1% -- see the module docstring for the
# full detail and the sources.
# Spaces are NEVER added between the commas: NetMHCpan passes the string
# verbatim to its '-a' parser, and a space breaks the parsing of the next allele.
NETMHCPAN_REFERENCE_PANEL = (
    "HLA-A01:01,HLA-A02:01,HLA-A03:01,HLA-A24:02,HLA-A26:01,"
    "HLA-B07:02,HLA-B08:01,HLA-B27:05,HLA-B39:01,HLA-B40:01,HLA-B58:01,HLA-B15:01,"
    "HLA-C01:02,HLA-C03:04,HLA-C04:01,HLA-C05:01,HLA-C06:02,HLA-C07:01,"
    "HLA-C07:02,HLA-C08:02,HLA-C12:03,HLA-C15:02,HLA-C16:01"
)

# Minimum footprint of an MHC-I peptide: below 8 aa there is no viable binding
# core in any known HLA-I allele.
_MIN_PEPTIDE_LENGTH = 8

# Maximum safe length for exact-peptide mode ('-p'). The NetMHCpan-4.2 binary
# (Linux_x86_64) blows up with "*** buffer overflow detected ***" (SIGABRT,
# core dump) in that mode for over-long inputs -- verified against
# NETMHCPAN_REFERENCE_PANEL (23 alleles): 55 aa fine, 57 aa a crash. The
# 'netMHCpan' wrapper (tcsh) does NOT propagate that crash as a non-zero exit
# code (see ``_require_xls_output``). A considerable safety margin is left (40,
# not 55) in case the binary's real limit varies between builds or allele
# panels -- the same value and the same reasoning as
# ``netmhciipan_engine._MAX_PEPTIDE_MODE_LENGTH``, a coincidence because both
# binaries share the same buffer architecture, not because it was copied
# unverified.
_MAX_PEPTIDE_MODE_LENGTH = 40

_OUTPUT_COLUMNS = [
    "sequence", "core_9aa", "n_alleles_evaluated", "n_alleles_promiscuous", "promiscuous_alleles", "min_rank_el", "verdict",
]

_TRACEBACK_BASE_COLUMNS = [
    "accession", "sequence_f5", "core_9aa", "start", "end", "origin",
    "n_alleles_promiscuous", "promiscuous_alleles", "n_alleles_evaluated", "min_rank_el",
]


def _traceback_columns(parent_df: pd.DataFrame) -> List[str]:
    """The fixed columns plus '{engine}_score' for each engine present in ``parent_df``."""
    score_columns = [c for c in parent_df.columns if c.endswith("_score")]
    return _TRACEBACK_BASE_COLUMNS + score_columns


def _resolve_binary() -> Path:
    """Locate the local NetMHCpan-4.2 script and check that it is executable.

    Raises:
        ImmunogenicityExecutionError: With installation instructions if the
            script does not exist or lacks execute permission.
    """
    binary = Settings.NETMHCPAN_HOME / Settings.NETMHCPAN_BINARY_NAME
    if not binary.is_file():
        raise ImmunogenicityExecutionError(
            f"The local NetMHCpan-4.2 script was not found at '{binary}'. Because of "
            "academic licence restrictions, DTU Health Tech does not allow the package "
            "to be redistributed: download it by hand from "
            f"{Settings.NETMHCPAN_DOWNLOAD_URL} (the 'Downloads' section, an academic "
            "account is required), unpack it at the project root as "
            "'netMHCpan-4.2/' (or point the NETMHCPAN_HOME environment variable "
            "at its location), edit the 'NMHOME' line of the 'netMHCpan' script with "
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
    """Parse NetMHCpan-4.2's .xls and assess each peptide's promiscuity.

    NetMHCpan-4.2's multi-allele .xls has the same two header rows as
    NetMHCIIpan (a comment plus a row of allele names), but with DIFFERENT
    per-allele columns: ``core``/``icore``/``EL_score``/``EL_rank``
    (lowercase), without an ``Inverted`` column -- MHC-I does not suffer
    MHC-II's inverted-orientation artefact (see the module docstring), so no
    filter equivalent to ``netmhciipan_engine._parse_xls``'s is needed.
    ``pandas`` disambiguates the repeated columns as ``EL_rank``,
    ``EL_rank.1``, ... (one per allele, in the same order as the panel passed
    to '-a').

    Args:
        xls_path: Path to the raw .xls returned by NetMHCpan.
        n_alleles: Number of alleles evaluated (which must match the number of
            'EL_rank*'/'core*' columns found).
        allele_names: The panel's alleles IN THE SAME ORDER passed to '-a',
            used to name ``promiscuous_alleles`` (see the docstring of
            ``netmhciipan_engine._parse_xls``, same logic).

    Returns:
        A DataFrame with the columns ``sequence``, ``core_9aa``,
        ``n_alleles_evaluated``, ``n_alleles_promiscuous``,
        ``promiscuous_alleles``, ``min_rank_el`` and ``verdict``
        (``'Valid Candidate'`` / ``'Rejected'``). ``core_9aa`` is the binding
        core (NetMHCpan's ``core`` column) of the allele with the lowest %Rank
        for that peptide. ``promiscuous_alleles``: see the docstring of
        ``netmhciipan_engine._parse_xls`` (same logic, needed for real
        population coverage, ``src.engines.population_coverage``).

    Raises:
        ImmunogenicityExecutionError: If the .xls cannot be parsed or does not
            hold the expected number of 'EL_rank'/'core' columns.
    """
    try:
        raw = pd.read_csv(xls_path, sep="\t", skiprows=2)
    except Exception as exc:
        raise ImmunogenicityExecutionError(f"The NetMHCpan output at '{xls_path}' could not be parsed: {exc}") from exc

    rank_cols = [c for c in raw.columns if c == "EL_rank" or c.startswith("EL_rank.")]
    core_cols = [c for c in raw.columns if c == "core" or c.startswith("core.")]
    if len(rank_cols) != n_alleles or len(core_cols) != n_alleles or "Peptide" not in raw.columns:
        raise ImmunogenicityExecutionError(
            f"The .xls output format of NetMHCpan does not match what was expected: "
            f"{len(rank_cols)} 'EL_rank' column(s) and {len(core_cols)} "
            f"'core' column(s) were found for {n_alleles} evaluated allele(s). "
            f"Columns found: {list(raw.columns)}."
        )

    rank_matrix = raw[rank_cols].to_numpy()
    core_matrix = raw[core_cols].to_numpy()
    row_idx = np.arange(len(raw))

    best_allele_idx = rank_matrix.argmin(axis=1)
    best_core = core_matrix[row_idx, best_allele_idx]

    is_binder = rank_matrix <= Settings.NETMHCPAN_RANK_WEAK
    n_alleles_promiscuous = is_binder.sum(axis=1)
    promiscuous_alleles = [
        ",".join(allele_names[j] for j in range(n_alleles) if is_binder[i, j])
        for i in range(len(raw))
    ]

    result = pd.DataFrame(
        {
            "sequence": raw["Peptide"],
            "core_9aa": best_core,
            "n_alleles_evaluated": n_alleles,
            "n_alleles_promiscuous": n_alleles_promiscuous,
            "promiscuous_alleles": promiscuous_alleles,
            "min_rank_el": rank_matrix.min(axis=1),
        }
    )
    result["verdict"] = result["n_alleles_promiscuous"].apply(
        lambda n: "Valid Candidate" if n >= Settings.NETMHCPAN_MIN_PROMISCUOUS_ALLELES else "Rejected"
    )
    return result[_OUTPUT_COLUMNS]


def _run_netmhcpan(
    binary: Path, mode_args: List[str], allele_panel: str, xls_path: Path, timeout: int
) -> subprocess.CompletedProcess:
    """Invoke the local binary with ``mode_args`` (the input format) plus the panel and the .xls output."""
    cmd = [str(binary)] + mode_args + ["-a", allele_panel, "-xls", "-xlsfile", str(xls_path)]
    logger.info("Running NetMHCpan-4.2 locally: %s", " ".join(cmd))
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        raise ImmunogenicityExecutionError(
            f"NetMHCpan-4.2 finished with exit code {exc.returncode}: "
            f"{(exc.stderr or '<no stderr>')[:2000]}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ImmunogenicityExecutionError(f"NetMHCpan-4.2 exceeded the time limit of {timeout}s.") from exc


def _require_xls_output(xls_path: Path, proc: subprocess.CompletedProcess, mode_desc: str) -> None:
    """Check that the promised .xls exists: the tcsh wrapper does not propagate internal failures as exit != 0.

    Known causes: (a) exact-peptide mode with an input over about 55 aa (the
    binary's buffer overflow, see ``_MAX_PEPTIDE_MODE_LENGTH`` --
    ``predict_netmhcpan`` already routes around this), (b) the 'NMHOME' line
    inside the wrapper script pointing at a stale path.
    """
    if xls_path.is_file():
        return
    raise ImmunogenicityExecutionError(
        f"NetMHCpan-4.2 ({mode_desc}) finished without error (exit 0) but did not write the "
        f"expected output file at '{xls_path}'. Known causes: an input peptide exceeds "
        f"the limit of the mode in use (check Settings._MAX_PEPTIDE_MODE_LENGTH), or the "
        f"'NMHOME' line inside '{Settings.NETMHCPAN_HOME / Settings.NETMHCPAN_BINARY_NAME}' "
        f"points at a stale path (for instance if the project folder was moved) -in that "
        f"case, edit that line with the CURRENT absolute path of "
        f"'{Settings.NETMHCPAN_HOME.resolve()}' and try again-. "
        f"Process output: {(proc.stdout or '<empty>')[:1000]}"
    )


def predict_netmhcpan(
    peptides: List[str],
    output_dir: Path,
    allele_panel: str = NETMHCPAN_REFERENCE_PANEL,
    filename_prefix: str = "",
) -> pd.DataFrame:
    """Assess cytotoxic-T (MHC-I) promiscuity through local NetMHCpan-4.2.

    The same pattern as ``netmhciipan_engine.predict_netmhciipan``, adapted to
    NetMHCpan-4.2's differences (see the module docstring): no inverted-allele
    filter, and MHC-I peptide lengths (8-11 aa canonically) instead of
    MHC-II's fixed 15 aa window.

    Args:
        peptides: Candidate peptides to evaluate (typically the same ones that
            passed Phase 4, as with NetMHCIIpan). Those shorter than MHC-I's
            minimum footprint (8 aa) are skipped with a warning.
        output_dir: Directory in which to persist the raw .xls files, for
            traceability.
        allele_panel: HLA-A/B/C alleles separated by commas without spaces
            (NetMHCpan's format), passed verbatim to the ``-a`` flag.
            ``NETMHCPAN_REFERENCE_PANEL`` by default (23 alleles: 12 HLA-A/B
            from the Sidney 2008 supertypes plus 11 HLA-C, see the module
            docstring).
        filename_prefix: Prefix (typically ``f"{input_stem}_"``) for the raw
            .xls files persisted in ``output_dir``.

    Returns:
        A DataFrame with the columns ``sequence``, ``core_9aa``,
        ``n_alleles_evaluated``, ``n_alleles_promiscuous``, ``min_rank_el`` and
        ``verdict``. Empty if no input peptide reaches the minimum length.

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
            "%d peptide(s) shorter than the minimum MHC-I footprint (%d aa) were skipped.",
            skipped, _MIN_PEPTIDE_LENGTH,
        )
    if not valid_peptides:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    short_peptides = [p for p in valid_peptides if len(p) <= _MAX_PEPTIDE_MODE_LENGTH]
    long_peptides = [p for p in valid_peptides if len(p) > _MAX_PEPTIDE_MODE_LENGTH]
    if long_peptides:
        logger.info(
            "%d peptide(s) > %d aa will be evaluated in protein mode (NetMHCpan's sliding "
            "window over lengths %s) to avoid the known buffer overflow of exact peptide "
            "mode with long inputs.",
            len(long_peptides), _MAX_PEPTIDE_MODE_LENGTH, Settings.NETMHCPAN_PEPTIDE_LENGTHS,
        )

    allele_names = [a for a in allele_panel.split(",") if a]
    n_alleles = len(allele_names)
    output_dir.mkdir(parents=True, exist_ok=True)

    result_frames = []
    with tempfile.TemporaryDirectory(prefix="netmhcpan_") as tmp:
        tmp_dir = Path(tmp)

        if short_peptides:
            pep_path = tmp_dir / "peptides.pep"
            pep_path.write_text("\n".join(short_peptides) + "\n", encoding="utf-8")
            xls_path = tmp_dir / "peptide_mode_output.xls"
            proc = _run_netmhcpan(
                binary, ["-p", "-f", str(pep_path)], allele_panel, xls_path, Settings.NETMHCPAN_TIMEOUT_SECONDS
            )
            _require_xls_output(xls_path, proc, mode_desc="exact peptide mode")
            result_frames.append(_parse_xls(xls_path, n_alleles, allele_names))
            shutil.copyfile(xls_path, output_dir / f"{filename_prefix}netmhcpan_raw_peptide_mode.xls")

        if long_peptides:
            fasta_path = tmp_dir / "fragments.fasta"
            with fasta_path.open("w", encoding="utf-8") as fh:
                for i, seq in enumerate(long_peptides):
                    fh.write(f">candidate_{i}\n{seq}\n")
            xls_path = tmp_dir / "protein_mode_output.xls"
            proc = _run_netmhcpan(
                binary, ["-f", str(fasta_path), "-l", Settings.NETMHCPAN_PEPTIDE_LENGTHS],
                allele_panel, xls_path, Settings.NETMHCPAN_TIMEOUT_SECONDS,
            )
            _require_xls_output(xls_path, proc, mode_desc="protein mode (sliding window)")
            result_frames.append(_parse_xls(xls_path, n_alleles, allele_names))
            shutil.copyfile(xls_path, output_dir / f"{filename_prefix}netmhcpan_raw_protein_mode.xls")

    if not result_frames:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)
    return pd.concat(result_frames, ignore_index=True)


def print_tc_report(report_df: pd.DataFrame, allele_panel: str = NETMHCPAN_REFERENCE_PANEL) -> None:
    """Print the final cytotoxic-T (MHC-I) promiscuity report.

    Analogous to ``netmhciipan_engine.print_th_report``: it lists valid
    candidates only, and the closing summary uses the total evaluated as its
    denominator.
    """
    if report_df.empty:
        print("There are no candidate peptides to evaluate against the HLA-A/B/C panel.")
        return

    valid_df = report_df[report_df["verdict"] == "Valid Candidate"]
    n_alleles = len([a for a in allele_panel.split(",") if a])

    if valid_df.empty:
        print("No peptide/window passed the cytotoxic-T promiscuity threshold (see the Summary).")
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
    print(f"\nCytotoxic-T summary (MHC-I): {n_ok}/{len(report_df)} promiscuous candidate(s) approved.")


def _deduplicate_protein_mode_windows(traceback_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse redundant protein-mode windows (see the analogous docstring in netmhciipan_engine)."""
    if traceback_df.empty:
        return traceback_df

    best_idx = traceback_df.groupby(
        ["accession", "core_9aa", "n_alleles_promiscuous"], sort=False
    )["min_rank_el"].idxmin()
    return traceback_df.loc[best_idx].sort_index().reset_index(drop=True)


def build_traceback_report(report_df: pd.DataFrame, parent_df: pd.DataFrame) -> pd.DataFrame:
    """Cross-reference the MHC-I 'Valid Candidate' entries with their region of origin in Phase 3/4.

    An exact analogue of ``netmhciipan_engine.build_traceback_report`` (see
    its docstring for the full logic of traceback by literal substring).

    Args:
        report_df: Output of ``predict_netmhcpan``.
        parent_df: The Phase 3/4 table (``union_df`` or Phase 4's
            ``safe_df``), with ``accession``, ``start``, ``sequence``,
            ``origin`` and ``'{engine}_score'`` columns.

    Returns:
        A DataFrame with the ``_TRACEBACK_BASE_COLUMNS`` plus
        ``'{engine}_score'`` for each engine present in ``parent_df``.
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
                "MHC-I candidate '%s' could not be traced back to any Phase 3/4 region; "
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
