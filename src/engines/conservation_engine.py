"""Phase 6b (OPTIONAL): sequence conservation breadth against a local reference panel.

Rationale: an epitope that is poorly conserved between strains/variants of the same
pathogen protects only against the exact variant used to design it. Prioritizing
conserved epitopes broadens coverage (a single construct protects against more
circulating variants) and puts harder pressure on the pathogen (conserved
regions are usually conserved because they are functionally constrained, so mutating them
has a real fitness cost for the pathogen).

Unlike Phase 4 (BLAST_HUMAN_DB, a fixed human proteome shared by
any run), there is no universal conservation panel: conservation
is relative to the strains/variants of the specific PATHOGEN under analysis, which
changes from run to run. That is why this phase is entirely OPTIONAL and has
no default database. It is activated only if the user passes
`--conservation-panel <fasta>` (see `pipeline.py`), an UNindexed multi-FASTA
with reference sequences (other strains/clades/variants) of the same
pathogen. Without the flag, the phase is skipped completely: unlike Phase 6
(bnAb, which always runs and can legitimately return empty), here not
even 'blastp'/'makeblastdb' is invoked if there is no panel. There is no sense in
attempting it without knowing what to compare against.

Indexing: the panel FASTA is indexed once with 'makeblastdb' (the same
NCBI BLAST+ package that Phase 4 already requires) and the result is cached in
``Settings.CONSERVATION_DB_CACHE_DIR``, with the name of the cache directory
derived from a hash of the file CONTENT. If the user reuses the same
panel between runs, it is not indexed again; if they edit it, the hash changes and it is
reindexed automatically without manual intervention.

Metric, BREADTH, not best-hit: it counts, per candidate, how many
DISTINCT sequences of the panel match above
``Settings.CONSERVATION_IDENTITY_THRESHOLD`` (with the same minimum query
coverage filter as Phase 4, see
``Settings.BLAST_MIN_QUERY_COVERAGE``), not just the maximum identity against
any one of them. A candidate identical to a single rare strain of the panel is
not "conserved" in the sense that matters here (protecting against MANY
circulating variants); one with an acceptable match against 80% of the panel is,
even if none of those individual matches is 100% identity.

Purely informative, just like Phase 6 (bnAb): it does NOT discard any candidate,
it only annotates it (``conservation_pct`` in the construct metadata, Phase 7),
the same criterion already applied to N-glycosylation (see
``src.engines.construct_assembly``): the decision to prioritize conservation
is left for future work, once the point of
"regions of interest" is also resolved (Phase 7 does not today compose multiple signals into a single
ranking).

It reuses the batch BLASTp execution (``_select_task``/
``_select_evalue``/``_run_blastp_batch``) of ``blast_engine.py`` as-is, without
duplicating it, the same mechanics of dynamic task/E-value choice by
peptide length that Phase 4 already uses.

ADR: detection of the "terminal coverage cliff" (peptides with a non-native
crystallization/cloning tail)
----------------------------------------------------------------------
The real case that motivates this mechanism (verified on the panel of 17
structures, PDB 4XAW, gp41 MPER): the crystallized B-cell candidate includes
a non-native tail of 2-3 residues (`KKK`) added for crystallization.
When querying it as-is against the conservation panel, the minimum query
coverage filter (``min_query_coverage``) discards almost all the real
hits (the tail never aligns), sinking the measured breadth to 0.23%
even though the native motif (without the tail) is conserved in 60.09% of the
panel, a completely different figure, not a margin of error.

Resolving this by reading the PDB deposition header was investigated and
discarded (the ``ENGINEERED``/``SYNTHETIC`` flags, or the absence of a
UniProt reference): it was verified over the complete panel that ``ENGINEERED`` does not
discriminate (15 of 17 structures carry it, including 100% native chains)
and ``SYNTHETIC`` gives a real false positive in this same panel (8FDD:
chemically synthesized, but 100% native in sequence). "Synthesized"
is not equivalent to "contains non-native residues", and moreover neither of the 2
available parsing routes (legacy PDB vs. modern mmCIF) exposes these
flags with the same consistency. Comparing against the canonical UniProt of the
source protein would fail precisely in the case that motivates this (4XAW has no
UniProt reference in its header) and would add a network dependency to a
deliberately 100% local pipeline.

Instead of depending on deposition metadata (non-existent or unreliable),
the signal is detected directly in this phase's own BLASTp
hits: for each candidate with enough hits (``_TERMINAL_TRIM_MIN_HITS``)
above ``identity_threshold``, the fractional coverage
per query POSITION is computed (what fraction of those hits aligns each residue). A
non-native residue typically crystallized as a tail shows a real
cliff: ~100% coverage in the interior and ~0-1% in a contiguous stretch of >=2
residues at one end, unlike a native candidate (verified
with the 2 control candidates of gp120/3NGB in the same panel: coverage
uniformly high or with a gradual decline, never a clean terminal
cliff). When detected, it is annotated (``conservation_query_trim_start``/
``_end``, 1-indexed over ``sequence``) and BLASTp is re-queried on ONLY that
sub-range to obtain ``conservation_pct_native_core``, verified on
4XAW: it recovers the real 60.09%, without touching ``conservation_pct`` (which remains
the honest value over the candidate as-is, informative, not a
replacement).

Mechanistically, this ONLY makes sense for B-CELL candidates: they are the
only ones that can come from a construct crystallized with a real added
tail. The HTL/CTL candidates are sequence scanning windows
over the complete protein (Phase 5/5b), never a laboratory construct,
so any "cliff" in one of them is, by construction, real conservation
variability at the arbitrary border of that window, not
a non-native tail. Verified exhaustively over the 62 real
B-cell/HTL/CTL conservation candidates of the validation panel (3NGB, 4XAW,
the only 2 antigens with a LANL/CATNAP panel available): activating the
detection in HTL/CTL as well generates 4 real false positives, one per
candidate (e.g. ``ENFNMWKNNMVEQMQ``, a 15aa HTL where only the 2
initial residues fall to low coverage, real gp120 variability, not
an artifact). That is why ``run_conservation_filter`` exposes
``detect_terminal_trim`` as a parameter (``False`` by default) and
``pipeline.py`` (Phase 6b) activates it only for the B-cell block.

Purely informative, like the rest of the phase: it never
discards or trims the candidate itself, it only exposes the corrected figure and a
warning in the log so that the researcher decides.
"""

import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config.settings import Settings
from src.engines.blast_engine import _OUTFMT6_COLUMNS, _run_blastp_batch, _select_evalue, _select_task
from src.utils.exceptions import BlastExecutionError
from src.utils.logger_config import setup_logger
from src.utils.table_format import Column, print_fixed_width_table

logger = setup_logger(__name__)

# Thresholds of the terminal coverage cliff (see the module ADR). These are
# not production parameters to be calibrated per panel -- they describe the
# SHAPE of a crystallization/cloning tail artefact (a solid interior, an
# almost empty end), verified over the panel of 17 structures (the 4XAW case
# and two negative controls from 3NGB).
_TERMINAL_TRIM_LOW_COVERAGE = 0.10
_TERMINAL_TRIM_HIGH_COVERAGE = 0.80
_TERMINAL_TRIM_MIN_RUN = 2
_TERMINAL_TRIM_MAX_RUN = 5
_TERMINAL_TRIM_MIN_HITS = 10


def _panel_cache_dir(panel_fasta: Path) -> Path:
    """Cache directory for this panel's indexed BLAST database, keyed by CONTENT hash.

    A content hash rather than one of the path or mtime: if the user reuses
    the same path with a different FASTA, or edits the panel between runs, the
    hash changes and it reindexes by itself -- there is no way for a stale
    index to be served silently.
    """
    content_hash = hashlib.sha256(panel_fasta.read_bytes()).hexdigest()[:16]
    return Settings.CONSERVATION_DB_CACHE_DIR / content_hash


def _count_panel_sequences(panel_fasta: Path) -> int:
    """Count the sequences in the panel FASTA (one '>' line per sequence)."""
    with panel_fasta.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.startswith(">"))


def ensure_panel_db(panel_fasta_path: str) -> Tuple[Path, int]:
    """Index the reference panel with 'makeblastdb' if needed, and cache the result.

    Args:
        panel_fasta_path: Path to an UNINDEXED multi-FASTA (reference
            sequences -- other strains, clades or variants -- of the same
            pathogen under analysis in this run).

    Returns:
        The tuple ``(db_prefix, n_panel_sequences)``: the prefix of the
        indexed BLAST database (cached by content hash, see
        ``_panel_cache_dir`` -- if the file has not changed since the last
        run, the existing index is reused without calling 'makeblastdb'
        again), and the total number of sequences in the panel (the
        denominator of ``conservation_pct``).

    Raises:
        BlastExecutionError: If the panel FASTA does not exist or is empty,
            'makeblastdb' is not on the PATH, or the indexing process fails.
    """
    panel_fasta = Path(panel_fasta_path)
    if not panel_fasta.is_file():
        raise BlastExecutionError(
            f"The conservation panel FASTA was not found at '{panel_fasta}'."
        )
    if shutil.which("makeblastdb") is None:
        raise BlastExecutionError(
            "The 'makeblastdb' binary is not available on PATH (the same NCBI BLAST+ "
            "package that 'blastp' already needs for Phase 4 -- see README.md - Installation "
            "section)."
        )

    n_sequences = _count_panel_sequences(panel_fasta)
    if n_sequences == 0:
        raise BlastExecutionError(
            f"The conservation panel FASTA '{panel_fasta}' contains no sequence at all."
        )

    cache_dir = _panel_cache_dir(panel_fasta)
    db_prefix = cache_dir / "panel_db"
    if Path(f"{db_prefix}.phr").is_file():
        logger.info("Conservation panel already indexed (cache hit): %s", db_prefix)
        return db_prefix, n_sequences

    cache_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["makeblastdb", "-in", str(panel_fasta), "-dbtype", "prot", "-out", str(db_prefix)]
    logger.info("Indexing the conservation panel (%d sequence(s)): %s", n_sequences, " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300)
    except subprocess.CalledProcessError as exc:
        raise BlastExecutionError(
            f"makeblastdb finished with exit code {exc.returncode}: {(exc.stderr or '<no stderr>')[:2000]}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise BlastExecutionError("makeblastdb exceeded the 300s time limit.") from exc

    return db_prefix, n_sequences


def _panel_breadth_by_query(
    hits: pd.DataFrame, query_lengths: pd.Series, identity_threshold: float, min_query_coverage: float
) -> pd.Series:
    """Count, per query, how many DISTINCT panel sequences match above the thresholds.

    Unlike ``blast_engine._max_identity_by_query``, which looks for the BEST
    individual hit for autoimmunity purposes, this function measures breadth:
    how many distinct members of the panel (unique ``sseqid``) a candidate
    passes, not merely the most similar one -- see the breadth versus best-hit
    rationale in the module docstring.

    Args:
        hits: A DataFrame in ``-outfmt 6`` format (the same columns as
            ``blast_engine._OUTFMT6_COLUMNS``).
        query_lengths: ``index -> length (aa)`` of the queried candidate.
        identity_threshold: Minimum identity percentage (inclusive) for a hit
            to count against a panel sequence.
        min_query_coverage: Minimum fraction (0-1) of the candidate's length
            an alignment must cover to count (the same anti-noise criterion as
            Phase 4, see the ADR in
            ``Settings.BLAST_MIN_QUERY_COVERAGE``): without this filter, a
            minuscule fragment at 100% identity by pure chance would count the
            same as a real full-length match.

    Returns:
        A Series indexed by ``qseqid`` holding the number of distinct panel
        sequences matched. Empty if ``hits`` is empty.
    """
    if hits.empty:
        return pd.Series(dtype=int)

    hit_query_idx = hits["qseqid"].str.replace("peptide_", "", regex=False).astype(int)
    hit_query_length = hit_query_idx.map(query_lengths)
    coverage = hits["length"] / hit_query_length
    qualifying = hits[(coverage >= min_query_coverage) & (hits["pident"] >= identity_threshold)]

    if qualifying.empty:
        return pd.Series(dtype=int)
    return qualifying.groupby("qseqid")["sseqid"].nunique()


def _query_position_coverage(group: pd.DataFrame, length: int) -> np.ndarray:
    """Fractional coverage (0-1) per 0-indexed position of a query, over the hits in ``group``.

    Args:
        group: The subset of ``hits`` (``-outfmt 6`` format) for ONE query,
            already filtered by ``pident >= identity_threshold``.
        length: Length (aa) of the query.
    """
    coverage = np.zeros(length, dtype=float)
    for qstart, qend in zip(group["qstart"], group["qend"]):
        start0 = max(int(qstart) - 1, 0)
        end0 = min(int(qend), length)
        coverage[start0:end0] += 1.0
    return coverage / len(group)


def _detect_terminal_trim(coverage_frac: np.ndarray) -> Optional[Tuple[int, int]]:
    """The 0-indexed inclusive core (start, end) supported by the panel, or ``None`` if there is no cliff.

    See the module ADR. It requires a contiguous stretch, at ONE end, of
    between ``_TERMINAL_TRIM_MIN_RUN`` and ``_TERMINAL_TRIM_MAX_RUN`` residues
    with coverage below ``_TERMINAL_TRIM_LOW_COVERAGE``, and the rest of the
    query (the core) to have coverage uniformly above
    ``_TERMINAL_TRIM_HIGH_COVERAGE``.

    The upper bound (``_TERMINAL_TRIM_MAX_RUN``) is the correction to a real
    false positive found on the validation panel itself (the native candidate
    312-324 of gp120/3NGB, a hypervariable region of the CD4bs): a stretch of
    five nearly universal residues (a real short anchor) followed by eight
    residues with uniformly low coverage (~5-6%, NOT close to 0%) looks
    superficially like a cliff, but it is real biological variability of a
    hypervariable region -- most of the peptide rather than a brief tail --
    and not a non-native crystallization/cloning tail (which in this same
    panel measures two residues, the 4XAW case). A low-coverage stretch longer
    than ``_TERMINAL_TRIM_MAX_RUN`` is treated as real biological signal and
    is NOT trimmed (that end of the query is kept, rather than forcing a short
    core and discarding most of the candidate).
    """
    n = len(coverage_frac)
    lead = 0
    while lead < n and coverage_frac[lead] < _TERMINAL_TRIM_LOW_COVERAGE:
        lead += 1
    trail = 0
    while trail < n - lead and coverage_frac[n - 1 - trail] < _TERMINAL_TRIM_LOW_COVERAGE:
        trail += 1

    lead_is_tag = _TERMINAL_TRIM_MIN_RUN <= lead <= _TERMINAL_TRIM_MAX_RUN
    trail_is_tag = _TERMINAL_TRIM_MIN_RUN <= trail <= _TERMINAL_TRIM_MAX_RUN
    if not lead_is_tag and not trail_is_tag:
        return None

    core_start = lead if lead_is_tag else 0
    core_end = (n - 1 - trail) if trail_is_tag else n - 1
    if core_start > core_end:
        return None
    if coverage_frac[core_start : core_end + 1].min() < _TERMINAL_TRIM_HIGH_COVERAGE:
        return None
    return core_start, core_end


def _native_core_conservation(
    result: pd.DataFrame,
    trim_by_index: Dict[int, Tuple[int, int]],
    db_prefix: Path,
    n_panel_total: int,
    identity_threshold: float,
    min_query_coverage: float,
) -> Dict[int, float]:
    """Re-query BLASTp over ONLY the native sub-range detected for each trimmed candidate.

    A second BLASTp pass kept deliberately separate from the main one (the
    same pattern as the self-tolerance recheck over ``sequence_f5`` in
    ``pipeline.py``): these are different queries (a subsequence, not the
    candidate's full sequence), and there is no sense in mixing them into the
    same batch.
    """
    trimmed_lengths = pd.Series(
        {idx: end - start + 1 for idx, (start, end) in trim_by_index.items()}
    )
    tasks = trimmed_lengths.apply(_select_task)
    evalues = trimmed_lengths.apply(_select_evalue)

    hits_frames = []
    tiers = pd.DataFrame({"task": tasks, "evalue": evalues}).drop_duplicates()
    for task, evalue in tiers.itertuples(index=False):
        tier_idx = trimmed_lengths.index[(tasks == task) & (evalues == evalue)]
        records = [
            (idx, result.loc[idx, "sequence"][trim_by_index[idx][0] : trim_by_index[idx][1] + 1])
            for idx in tier_idx
        ]
        hits_frames.append(_run_blastp_batch(records, task, db_prefix, evalue, max_target_seqs=n_panel_total))
    non_empty_frames = [df for df in hits_frames if not df.empty]
    trimmed_hits = (
        pd.concat(non_empty_frames, ignore_index=True) if non_empty_frames else pd.DataFrame(columns=_OUTFMT6_COLUMNS)
    )

    breadth = _panel_breadth_by_query(trimmed_hits, trimmed_lengths, identity_threshold, min_query_coverage)
    return {
        idx: round(int(breadth.get(f"peptide_{idx}", 0)) / n_panel_total * 100.0, 2)
        for idx in trim_by_index
    }


def run_conservation_filter(
    candidates_df: pd.DataFrame,
    panel_fasta_path: str,
    identity_threshold: float = Settings.CONSERVATION_IDENTITY_THRESHOLD,
    min_query_coverage: float = Settings.BLAST_MIN_QUERY_COVERAGE,
    detect_terminal_trim: bool = False,
) -> pd.DataFrame:
    """Run local BLASTp of ``candidates_df`` against the panel and annotate breadth of conservation.

    It reuses the same dynamic selection of (``-task``, E-value) by length
    band as Phase 4 (``blast_engine._select_task``/``_select_evalue``), in
    batches of homogeneous band -- see the docstring of
    ``blast_engine.run_blastp_filter`` for the detail of that logic, which is
    not duplicated here.

    Args:
        candidates_df: Candidates to annotate, with a ``sequence`` column
            (used verbatim with B-cell/HTL/CTL from Phases 4/5/5b -- it
            filters no rows, it only adds columns).
        panel_fasta_path: Path to the unindexed multi-FASTA of the reference
            panel (see ``ensure_panel_db``).
        identity_threshold: Minimum identity percentage (inclusive) for a hit
            to count against a panel sequence (default
            ``Settings.CONSERVATION_IDENTITY_THRESHOLD``).
        min_query_coverage: Minimum fraction (0-1) of query coverage for a hit
            to count (default ``Settings.BLAST_MIN_QUERY_COVERAGE``, the same
            criterion as Phase 4).
        detect_terminal_trim: Enables detection of the terminal coverage cliff
            (see the module ADR). ``False`` by default: it only makes
            mechanistic sense for B-cell candidates derived from a PDB
            structure (the only ones that can carry a non-native
            crystallization/cloning tail) -- verified exhaustively over the 62
            real B-cell/HTL/CTL conservation candidates of the validation
            panel (3NGB, 4XAW): enabling it for HTL/CTL generates four real
            false positives, one per candidate (sequence sweep windows over
            the whole protein, never a crystallized construct -- any "cliff"
            there is real sequence variability at that window's arbitrary
            edge, not a non-native tail). The caller (``pipeline.py``, Phase
            6b) enables it for the B-cell block alone.

    Returns:
        A copy of ``candidates_df`` with three new columns:
        ``n_panel_matches`` (distinct panel sequences matched),
        ``n_panel_total`` (the panel's size) and ``conservation_pct``
        (``n_panel_matches / n_panel_total * 100``, rounded to two decimals);
        plus three informative columns that are almost always empty
        (``pd.NA``/``NaN``) and populated only when a terminal coverage cliff
        is detected (see the module ADR):
        ``conservation_query_trim_start``/``_end`` (1-indexed over
        ``sequence``, the sub-range actually supported by the panel) and
        ``conservation_pct_native_core`` (conservation recomputed over that
        sub-range ALONE). ``conservation_pct`` is never altered by this -- it
        remains the honest value over the whole candidate.

    Raises:
        BlastExecutionError: See ``ensure_panel_db`` and
            ``blast_engine._run_blastp_batch``.
    """
    if candidates_df.empty:
        return candidates_df.assign(
            n_panel_matches=pd.Series(dtype=int),
            n_panel_total=pd.Series(dtype=int),
            conservation_pct=pd.Series(dtype=float),
        )

    db_prefix, n_panel_total = ensure_panel_db(panel_fasta_path)

    result = candidates_df.reset_index(drop=True).copy()
    lengths = result["sequence"].str.len()
    tasks = lengths.apply(_select_task)
    evalues = lengths.apply(_select_evalue)

    hits_frames = []
    tiers = pd.DataFrame({"task": tasks, "evalue": evalues}).drop_duplicates()
    for task, evalue in tiers.itertuples(index=False):
        tier_mask = (tasks == task) & (evalues == evalue)
        records = list(zip(result.index[tier_mask], result.loc[tier_mask, "sequence"]))
        # Unlike Phase 4, where only the MAXIMUM identity matters, this phase
        # counts the full breadth -- ALL panel sequences that pass the
        # threshold, not merely the best -- so BLAST's default limit (500
        # hits per query) would silently truncate the count of any candidate
        # conserved in more than 17% of the panel (see the docstring of
        # ``blast_engine._run_blastp_batch``). Covering the whole panel is
        # therefore requested explicitly.
        hits_frames.append(_run_blastp_batch(records, task, db_prefix, evalue, max_target_seqs=n_panel_total))
    non_empty_frames = [df for df in hits_frames if not df.empty]
    hits = pd.concat(non_empty_frames, ignore_index=True) if non_empty_frames else pd.DataFrame(columns=_OUTFMT6_COLUMNS)

    breadth = _panel_breadth_by_query(hits, lengths, identity_threshold, min_query_coverage)

    result["n_panel_matches"] = [int(breadth.get(f"peptide_{idx}", 0)) for idx in result.index]
    result["n_panel_total"] = n_panel_total
    result["conservation_pct"] = (result["n_panel_matches"] / n_panel_total * 100.0).round(2)

    # Detection of the terminal coverage cliff (see the module ADR and the
    # docstring of ``detect_terminal_trim``): ONLY when the caller enables it
    # explicitly (B-cell candidates), over the hits that already pass
    # identity_threshold and BEFORE the minimum query coverage filter, which
    # is precisely what the cliff explains away.
    trim_by_index: Dict[int, Tuple[int, int]] = {}
    if detect_terminal_trim and not hits.empty:
        pident_hits = hits[hits["pident"] >= identity_threshold]
        if not pident_hits.empty:
            hit_query_idx = pident_hits["qseqid"].str.replace("peptide_", "", regex=False).astype(int)
            for idx, group in pident_hits.groupby(hit_query_idx):
                if len(group) < _TERMINAL_TRIM_MIN_HITS or idx not in lengths.index:
                    continue
                length = int(lengths.loc[idx])
                coverage_frac = _query_position_coverage(group, length)
                trim = _detect_terminal_trim(coverage_frac)
                if trim is not None and trim != (0, length - 1):
                    trim_by_index[idx] = trim

    result["conservation_query_trim_start"] = pd.Series(dtype="Int64")
    result["conservation_query_trim_end"] = pd.Series(dtype="Int64")
    result["conservation_pct_native_core"] = pd.Series(dtype="float64")

    if trim_by_index:
        native_core_pct = _native_core_conservation(
            result, trim_by_index, db_prefix, n_panel_total, identity_threshold, min_query_coverage
        )
        for idx, (start0, end0) in trim_by_index.items():
            result.loc[idx, "conservation_query_trim_start"] = start0 + 1
            result.loc[idx, "conservation_query_trim_end"] = end0 + 1
            result.loc[idx, "conservation_pct_native_core"] = native_core_pct[idx]
            logger.warning(
                "Candidate '%s' (row %d): terminal coverage cliff detected in the conservation "
                "panel -- only residues %d-%d (of %d) are really supported. "
                "conservation_pct=%.2f%% (whole candidate) vs. conservation_pct_native_core=%.2f%% "
                "(supported sub-range). Possibly a non-native crystallization/cloning tail; check it "
                "before reporting the figure for the whole candidate.",
                result.loc[idx, "sequence"], idx, start0 + 1, end0 + 1, len(result.loc[idx, "sequence"]),
                result.loc[idx, "conservation_pct"], native_core_pct[idx],
            )

    return result


def print_conservation_report(conservation_df: pd.DataFrame) -> None:
    """Print the breadth-of-conservation report: candidates ordered from most to least conserved.

    The console table omits candidates with ``conservation_pct == 0`` (0%
    conservation is not actionable information row by row -- those are visual
    noise rather than findings). The persisted CSV (``final_path`` in
    ``pipeline.py``) ALWAYS holds 100% of the candidates, 0% included, the
    same mechanism as the truncation to ``_MAX_CONSOLE_ROWS`` in Phases 6/6c.
    The mean conservation is computed over ALL candidates (not only those
    displayed), as a real metric of the complete set.
    """
    if conservation_df.empty:
        print("There are no candidates whose conservation could be evaluated.")
        return

    n_panel_total = int(conservation_df["n_panel_total"].iloc[0])
    mean_pct = conservation_df["conservation_pct"].mean()

    displayed = conservation_df[conservation_df["conservation_pct"] > 0]
    n_omitted = len(conservation_df) - len(displayed)

    if displayed.empty:
        print(f"No conserved candidate (0% across the {len(conservation_df)} evaluated). Full detail in the CSV.")
        print(f"\nReference panel: {n_panel_total} sequence(s). Mean conservation: {mean_pct:.2f}%.")
        return

    seq_width = max(30, displayed["sequence"].str.len().max() + 2)
    columns = [
        Column("Sequence", lambda r: r.sequence, seq_width, "<"),
        Column("Matches", lambda r: f"{r.n_panel_matches}/{r.n_panel_total}", 12, ">"),
        Column("Conservation (%)", lambda r: f"{r.conservation_pct:.2f}", 18, ">"),
    ]
    ordered = displayed.sort_values("conservation_pct", ascending=False)
    print_fixed_width_table(ordered.itertuples(index=False), columns)
    if n_omitted:
        print(f"({n_omitted} candidate(s) with 0% conservation left out of the table -- see the CSV for the full detail.)")

    print(f"\nReference panel: {n_panel_total} sequence(s). Mean conservation: {mean_pct:.2f}%.")

    if "conservation_pct_native_core" in conservation_df.columns:
        trimmed = conservation_df[conservation_df["conservation_pct_native_core"].notna()]
        for row in trimmed.itertuples():
            print(
                f"  [WARNING] '{row.sequence}': terminal coverage cliff detected -- only "
                f"{row.conservation_query_trim_start}-{row.conservation_query_trim_end} is supported "
                f"by the panel. conservation_pct={row.conservation_pct:.2f}% (whole candidate) vs. "
                f"conservation_pct_native_core={row.conservation_pct_native_core:.2f}% (native sub-range)."
            )
