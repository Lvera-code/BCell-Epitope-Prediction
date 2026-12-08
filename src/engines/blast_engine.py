"""Phase 4: immunological tolerance filter via local BLASTp against the human proteome.

Environment requirement: this module NEVER calls a remote BLAST service.
It depends exclusively on a local 'blastp' binary (the NCBI BLAST+ package) and on
a database already indexed with 'makeblastdb', whose path is read from
``Settings.BLAST_HUMAN_DB`` (the ``BLAST_HUMAN_DB`` environment variable, never
hardcoded). If the binary or the database are missing,
``BlastExecutionError`` is raised with actionable instructions, exactly the same
graceful-exit pattern that ``BepiPredEngine`` uses in Phase 2, instead of
failing with an opaque traceback.

Dynamic selection of algorithm and E-value (per peptide): BLAST recommends a
different search mode and statistical sensitivity according to the length
of the queried sequence. Each peptide of ``epitopes_df`` (Phase 3) is
evaluated individually:

* length <= ``Settings.BLAST_SHORT_PEPTIDE_MAX_LEN`` (30 aa by default) ->
  ``-task blastp-short`` (word_size and substitution matrix adjusted for
  short sequences), ``evalue=Settings.BLAST_EVALUE_SHORT`` (50 by
  default: with the standard blastp e-value, an identical match of a
  short peptide against the human proteome is discarded as "not
  significant" by pure length statistics, ruining the autoimmunity
  filter exactly where it matters most).
* ``Settings.BLAST_SHORT_PEPTIDE_MAX_LEN`` < length <=
  ``Settings.BLAST_MEDIUM_PEPTIDE_MAX_LEN`` (100 aa by default) ->
  ``-task blastp``, ``evalue=Settings.BLAST_EVALUE_MEDIUM`` (0.1 by default).
* length > that second threshold -> ``-task blastp``,
  ``evalue=Settings.BLAST_EVALUE_LONG`` (0.05 by default: on long queries
  a lax e-value would generate noise from irrelevant homologies).

The peptides are grouped by band (same task + same E-value) and each group
is executed in its own ``subprocess.run`` invocation (a single command cannot
mix two different ``-task``/``-evalue`` values), and the results are
combined at the end.

``filter_self_tolerant`` (used in Phases 5/5b/7, not only Phase 4): it re-checks
immunological tolerance over shorter FINAL sequences (``sequence_f5``
of HTL/CTL, or an already trimmed/extended B-cell candidate). See its docstring
for why Phase 4 alone is not sufficient for those sequences.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from src.config.settings import Settings
from src.utils.exceptions import BlastExecutionError
from src.utils.logger_config import setup_logger
from src.utils.table_format import Column, print_fixed_width_table

logger = setup_logger(__name__)

# Columns of BLAST's '-outfmt 6' tabular format, in fixed order.
_OUTFMT6_COLUMNS: List[str] = [
    "qseqid", "sseqid", "pident", "length", "mismatch", "gapopen",
    "qstart", "qend", "sstart", "send", "evalue", "bitscore",
]


def _check_blast_environment(db_path: Path) -> None:
    """Check that 'blastp' is on the PATH and that the database exists.

    Raises:
        BlastExecutionError: With installation instructions if the binary or
            the local human proteome database is missing (including a reminder
            of the ``BLAST_HUMAN_DB`` environment variable).
    """
    if shutil.which("blastp") is None:
        raise BlastExecutionError(
            "The 'blastp' binary is not available on PATH. Install NCBI BLAST+ "
            "(see README.md - Installation section) and try again."
        )

    if not Path(f"{db_path}.phr").is_file():
        raise BlastExecutionError(
            f"The human proteome BLAST database was not found at '{db_path}' "
            f"('{db_path}.phr' is missing). Set the BLAST_HUMAN_DB environment variable "
            "to the prefix of a database already indexed with 'makeblastdb', "
            "or download the Homo sapiens proteome and index it at the default path "
            "'reference_db/human_proteome_db' (see README.md - Installation section) "
            "before running Phase 4."
        )


def _select_task(sequence_length: int, short_max_len: int = Settings.BLAST_SHORT_PEPTIDE_MAX_LEN) -> str:
    """Select the BLASTp algorithm dynamically according to the peptide's length.

    Args:
        sequence_length: Length (aa) of the candidate peptide.
        short_max_len: Threshold (inclusive) at or below which
            ``blastp-short`` is used instead of ``blastp``.

    Returns:
        ``"blastp-short"`` if ``sequence_length <= short_max_len``, otherwise
        ``"blastp"``.
    """
    return "blastp-short" if sequence_length <= short_max_len else "blastp"


def _select_evalue(
    sequence_length: int,
    short_max_len: int = Settings.BLAST_SHORT_PEPTIDE_MAX_LEN,
    medium_max_len: int = Settings.BLAST_MEDIUM_PEPTIDE_MAX_LEN,
) -> float:
    """Select the E-value dynamically according to the peptide's length band.

    BLAST statistics depend heavily on the query's length: a strict e-value
    (the default of about 10, or lower) discards identical hits of short
    peptides as "not significant", ruining the autoimmunity filter exactly
    where it matters most. For long queries the opposite holds: a lax e-value
    would generate noise from irrelevant homologies.

    Args:
        sequence_length: Length (aa) of the candidate peptide.
        short_max_len: Threshold (inclusive) of the "short" band.
        medium_max_len: Threshold (inclusive) of the "medium" band.

    Returns:
        ``Settings.BLAST_EVALUE_SHORT`` if ``sequence_length <= short_max_len``;
        ``Settings.BLAST_EVALUE_MEDIUM`` if ``short_max_len < sequence_length <= medium_max_len``;
        ``Settings.BLAST_EVALUE_LONG`` otherwise.
    """
    if sequence_length <= short_max_len:
        return Settings.BLAST_EVALUE_SHORT
    if sequence_length <= medium_max_len:
        return Settings.BLAST_EVALUE_MEDIUM
    return Settings.BLAST_EVALUE_LONG


def _run_blastp_batch(
    records: List[Tuple[int, str]], task: str, db: Path, evalue: float,
    max_target_seqs: Optional[int] = None,
) -> pd.DataFrame:
    """Run, through ``subprocess.run``, a homogeneous batch of peptides sharing one '-task'.

    Args:
        records: A list of ``(original_index, sequence)`` pairs to query.
        task: ``"blastp-short"`` or ``"blastp"`` (every entry in ``records``
            must correspond to the same task; grouping is the caller's
            responsibility).
        db: Prefix of the local BLAST database.
        evalue: E-value used in the search.
        max_target_seqs: Cap on the (distinct) hits BLAST may return PER
            QUERY. ``None`` (the default) leaves BLAST+'s own default (500) in
            place without passing the flag -- enough for Phase 4, where only
            the MAXIMUM identity matters, which BLAST always returns among its
            first hits by score/e-value and never beyond the first 500,
            whatever the size of the database. A caller that needs to count
            ALL hits passing a threshold (breadth, see
            ``conservation_engine.run_conservation_filter``) must pass a value
            explicitly that is at least the number of sequences in the panel
            -- otherwise the breadth count is silently truncated on highly
            conserved candidates (BLAST gives no warning, it simply stops
            reporting beyond the limit).

    Returns:
        A DataFrame in ``-outfmt 6`` format with the hits found (empty if
        ``records`` is empty or BLAST found no hit).

    Raises:
        BlastExecutionError: If the process ends in error or exceeds the timeout.
    """
    if not records:
        return pd.DataFrame(columns=_OUTFMT6_COLUMNS)

    with tempfile.TemporaryDirectory(prefix=f"blastp_{task}_") as tmp:
        tmp_dir = Path(tmp)
        query_path = tmp_dir / "candidates.fasta"
        out_path = tmp_dir / "blast_results.tsv"

        with query_path.open("w", encoding="utf-8") as fh:
            for idx, seq in records:
                fh.write(f">peptide_{idx}\n{seq}\n")

        cmd = [
            "blastp", "-task", task,
            "-query", str(query_path), "-db", str(db),
            "-outfmt", "6", "-evalue", str(evalue),
            "-out", str(out_path),
        ]
        if max_target_seqs is not None:
            cmd += ["-max_target_seqs", str(max_target_seqs)]
        logger.info("Running BLASTp (-task %s) over %d peptide(s): %s", task, len(records), " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300)
        except subprocess.CalledProcessError as exc:
            raise BlastExecutionError(
                f"blastp (-task {task}) finished with exit code {exc.returncode}: "
                f"{(exc.stderr or '<no stderr>')[:2000]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise BlastExecutionError(f"blastp (-task {task}) exceeded the 300s time limit.") from exc

        if out_path.stat().st_size == 0:
            return pd.DataFrame(columns=_OUTFMT6_COLUMNS)
        return pd.read_csv(out_path, sep="\t", names=_OUTFMT6_COLUMNS)


def _max_identity_by_query(
    hits: pd.DataFrame, query_lengths: pd.Series, min_query_coverage: float
) -> pd.Series:
    """Maximum identity per query, ignoring hits whose alignment does not cover enough.

    Pure logic (no subprocess, no binaries), kept separate from
    :func:`run_blastp_filter` so it can be tested without 'blastp' installed
    (the same criterion as the rest of this module, see the docstring of
    ``tests/test_blast_engine.py``).

    CONFIRMED EMPIRICALLY (see the ADR in
    ``Settings.BLAST_MIN_QUERY_COVERAGE``): without this filter, a 5-6 aa
    fragment at 100% identity inside a 14-31 aa peptide -- statistically
    expected by chance against the full human proteome rather than a real
    homology -- counted the same as a genuine full-length homolog, rejecting
    almost any short peptide for "Autoimmunity" regardless of whether it
    really resembled anything human.

    Args:
        hits: A DataFrame in ``-outfmt 6`` format (the ``_OUTFMT6_COLUMNS``),
            with ``qseqid`` in the form ``'peptide_{idx}'`` where ``idx`` is
            an index present in ``query_lengths``.
        query_lengths: ``index -> length (aa)`` of the queried peptide
            (``epitopes_df["sequence"].str.len()`` in
            :func:`run_blastp_filter`).
        min_query_coverage: Minimum fraction (0-1) of the peptide's length an
            alignment must cover to count towards the maximum identity
            (``Settings.BLAST_MIN_QUERY_COVERAGE`` by default).

    Returns:
        A Series indexed by ``qseqid`` holding the maximum identity among the
        hits that exceed ``min_query_coverage``. Empty if ``hits`` is empty or
        no hit covers enough.
    """
    if hits.empty:
        return pd.Series(dtype=float)

    hit_query_idx = hits["qseqid"].str.replace("peptide_", "", regex=False).astype(int)
    hit_query_length = hit_query_idx.map(query_lengths)
    coverage = hits["length"] / hit_query_length
    covered_hits = hits[coverage >= min_query_coverage]

    if covered_hits.empty:
        return pd.Series(dtype=float)
    return covered_hits.groupby("qseqid")["pident"].max()


def run_blastp_filter(
    epitopes_df: pd.DataFrame,
    db_path: str = Settings.BLAST_HUMAN_DB,
    identity_threshold: float = Settings.BLAST_IDENTITY_THRESHOLD,
    min_query_coverage: float = Settings.BLAST_MIN_QUERY_COVERAGE,
) -> pd.DataFrame:
    """Run local BLASTp over each peptide of ``epitopes_df`` and annotate tolerance.

    Each peptide is routed dynamically into a (``-task``, E-value) band
    according to its length (see :func:`_select_task` / :func:`_select_evalue`),
    in batches separated by band:

    * ``<= Settings.BLAST_SHORT_PEPTIDE_MAX_LEN`` aa -> ``blastp-short``,
      ``evalue=Settings.BLAST_EVALUE_SHORT`` (lax: BLAST statistics penalize
      short peptides and would discard real identical hits).
    * ``Settings.BLAST_SHORT_PEPTIDE_MAX_LEN`` < length ``<=
      Settings.BLAST_MEDIUM_PEPTIDE_MAX_LEN`` aa -> ``blastp``,
      ``evalue=Settings.BLAST_EVALUE_MEDIUM``.
    * ``> Settings.BLAST_MEDIUM_PEPTIDE_MAX_LEN`` aa -> ``blastp``,
      ``evalue=Settings.BLAST_EVALUE_LONG`` (strict: it avoids noise from
      irrelevant homologies on long queries).

    Args:
        epitopes_df: Output of Phase 3 (``extract_epitopes``); it must hold a
            ``sequence`` column with each row's candidate peptide.
        db_path: Prefix (without extension) of the local BLAST database
            (``Settings.BLAST_HUMAN_DB`` by default).
        identity_threshold: Identity percentage (exclusive) above which a
            peptide is discarded for autoimmunity risk.
        min_query_coverage: Minimum fraction (0-1) of the peptide's length a
            BLAST alignment must cover to count towards ``max_pident`` (see
            :func:`_max_identity_by_query` and the ADR in
            ``Settings.BLAST_MIN_QUERY_COVERAGE``): without this filter, a
            minuscule fragment at 100% identity (statistically expected by
            chance against a full proteome) rejected peptides that do not
            really resemble anything human.

    Returns:
        A copy of ``epitopes_df`` with new columns: ``blast_task`` (the task
        used for that peptide), ``blast_evalue`` (the E-value of the band
        applied), ``max_pident`` (the maximum identity found against the human
        proteome, 0.0 if there were no hits) and ``status`` (``"Safe"`` or
        ``"Autoimmunity"``).

    Raises:
        BlastExecutionError: If 'blastp' is not installed, the database does
            not exist, or a subprocess ends in error or times out.
    """
    db = Path(db_path)
    _check_blast_environment(db)

    if epitopes_df.empty:
        return epitopes_df.assign(
            blast_task=pd.Series(dtype=str),
            blast_evalue=pd.Series(dtype=float),
            max_pident=pd.Series(dtype=float),
            status=pd.Series(dtype=str),
        )

    result = epitopes_df.reset_index(drop=True).copy()
    lengths = result["sequence"].str.len()
    result["blast_task"] = lengths.apply(_select_task)
    result["blast_evalue"] = lengths.apply(_select_evalue)

    hits_frames = []
    for task, evalue in result[["blast_task", "blast_evalue"]].drop_duplicates().itertuples(index=False):
        tier_mask = (result["blast_task"] == task) & (result["blast_evalue"] == evalue)
        records = list(zip(result.index[tier_mask], result.loc[tier_mask, "sequence"]))
        hits_frames.append(_run_blastp_batch(records, task, db, evalue))
    non_empty_frames = [df for df in hits_frames if not df.empty]
    hits = pd.concat(non_empty_frames, ignore_index=True) if non_empty_frames else pd.DataFrame(columns=_OUTFMT6_COLUMNS)

    max_identity_per_query = _max_identity_by_query(hits, lengths, min_query_coverage)

    result["max_pident"] = [
        float(max_identity_per_query.get(f"peptide_{idx}", 0.0)) for idx in result.index
    ]
    result["status"] = result["max_pident"].apply(
        lambda pid: "Autoimmunity" if pid > identity_threshold else "Safe"
    )
    return result


def print_blast_report(blast_df: pd.DataFrame) -> None:
    """Print the immunological tolerance report: safe versus autoimmune."""
    if blast_df.empty:
        print("There are no Phase 3 candidate peptides to evaluate against the human proteome.")
        return

    seq_width = max(30, blast_df["sequence"].str.len().max() + 2)
    columns = [
        Column("Sequence", lambda r: r.sequence, seq_width, "<"),
        Column("BLAST task", lambda r: r.blast_task, 14, "<"),
        Column("E-value", lambda r: f"{r.blast_evalue:.3g}", 10, ">"),
        Column("Max identity (%)", lambda r: f"{r.max_pident:.2f}", 18, ">"),
        Column("Verdict", lambda r: r.status, 16, ">"),
    ]
    print_fixed_width_table(blast_df.itertuples(index=False), columns)

    n_safe = int((blast_df["status"] == "Safe").sum())
    n_rejected = int((blast_df["status"] == "Autoimmunity").sum())
    print(f"\nPhase 4 summary: {n_safe} safe / {n_rejected} rejected for homology with the human proteome.")


def filter_self_tolerant(
    df: pd.DataFrame,
    sequence_col: str,
    db_path: str = Settings.BLAST_HUMAN_DB,
    identity_threshold: float = Settings.BLAST_IDENTITY_THRESHOLD,
) -> pd.DataFrame:
    """Recheck immunological tolerance over the FINAL sequence at its real length (not Phase 4's parent region).

    Phase 4 runs BLASTp over the merged regions of Phase 3 (the B-cell union,
    up to ``Settings.CONSTRUCT_BCELL_MAX_LENGTH`` aa after trimming, or longer
    before that). ``Settings.BLAST_MIN_QUERY_COVERAGE`` (0.9 by default)
    requires a hit to cover at least that fraction of the length of the WHOLE
    QUERY to count -- designed so that short peptides are not rejected over a
    minuscule fragment identical by pure chance (see the ADR in
    ``Settings.BLAST_MIN_QUERY_COVERAGE`` and ``_max_identity_by_query``).

    Unintended side effect: a short motif (8-15 aa) almost identical to a
    human protein and BURIED inside a longer merged B-cell region has coverage
    over the whole query far below 0.9 (9 aa inside a 71 aa region = 12.7%
    coverage, for instance) -- Phase 4 never detects it at that scale. Yet
    those very short motifs are the sequences that END UP in the final
    construct: the ``sequence_f5`` of HTL (a 15-mer) or CTL (8-11 aa), or the
    already trimmed/extended B-cell candidate of Phase 7 (up to 20 aa). This
    function runs ``run_blastp_filter`` again over those FINAL sequences, with
    coverage computed over THEIR OWN length rather than the parent region's --
    the same logic as Phase 4, at the scale where it really matters.

    A REAL BUG, corrected (found while checking the input of Project
    3/BoltzGen rather than from a symptom in Project 1:
    ``max_pident``/``blast_task``/``blast_evalue`` were never shown in any
    Project 1 report, so nobody had noticed): if ``df`` already carried
    ``max_pident``/``blast_task``/``blast_evalue`` columns from an earlier
    phase (Phase 4, computed over the wider PARENT region), this function
    recomputed them internally for the ``status``/survivor decision but
    DISCARDED the fresh result, leaving the old parent-region values in
    ``df``. Verified with real BLAST against the human proteome (a 40 aa
    parent region versus its real 20 aa final sub-window): the value left on
    the final candidate was ``max_pident=0.0``, while the real value for that
    20 aa sequence (computed, then discarded) was ``57.9%`` -- both below the
    threshold, which is why the candidate correctly survived, but the figure
    displayed was misleadingly more optimistic than the real one. Now
    ``max_pident``/``blast_task``/``blast_evalue`` are OVERWRITTEN with the
    fresh values computed over the final sequence before filtering.

    Args:
        df: Candidates already filtered/selected by their phase of origin
            (Phase 5 'Valid Candidate', Phase 5b likewise, or Phase 7's top-N
            B-cell already trimmed/extended). Empty -> returned unchanged.
        sequence_col: Name of the column holding the FINAL sequence to
            recheck (``'sequence_f5'`` for HTL/CTL, ``'sequence'`` for
            B-cell).
        db_path/identity_threshold: The same parameters as
            ``run_blastp_filter`` (by default the SAME database and threshold
            as Phase 4 -- a candidate should not survive under a laxer
            criterion merely because it arrived by a different route through
            the pipeline).

    Returns:
        The subset of ``df`` whose ``sequence_col`` passed the check
        (``status == 'Safe'``), preserving all its original columns and row
        order -- except ``max_pident``/``blast_task``/``blast_evalue``, which,
        if they already existed in ``df``, are OVERWRITTEN with the fresh
        values computed over the final sequence (see "A REAL BUG" above).
        Empty if ``df`` is empty or no candidate survives.
    """
    if df.empty:
        return df

    probe = df[[sequence_col]].rename(columns={sequence_col: "sequence"})
    checked = run_blastp_filter(probe, db_path=db_path, identity_threshold=identity_threshold)
    # 'checked' is guaranteed to be in the same positional order as 'df' (the
    # same construction of 'probe', and 'run_blastp_filter' preserves the input
    # order through 'reset_index(drop=True)' -- see its docstring and
    # implementation). Assignment through '.values' (positional, not by index)
    # is therefore safe.
    refreshed = df.copy()
    refreshed["blast_task"] = checked["blast_task"].values
    refreshed["blast_evalue"] = checked["blast_evalue"].values
    refreshed["max_pident"] = checked["max_pident"].values
    survivors = refreshed[checked["status"].values == "Safe"].reset_index(drop=True)

    n_total = len(df)
    n_survivors = len(survivors)
    n_discarded = n_total - n_survivors
    # ALWAYS prints, even with 0 discarded (the same criterion as Phase 4's
    # 'print_blast_report'): without this, "it ran and found nothing" and "it
    # did not run" are indistinguishable in the console -- a real confusion
    # confirmed while running GP120.fasta (Phase 5/MHC-II with 0 discarded
    # printed nothing, and the whole phase looked as if it had been skipped).
    detail = (
        f"{n_discarded} discarded for human homology not detected at the scale of the Phase 4 parent region"
        if n_discarded else "none discarded"
    )
    print(f"[Phase 4-bis] Self-tolerance re-check at real resolution: {n_survivors}/{n_total} candidate(s) survive ({detail}).")
    return survivors
