"""Generic Phase 3 logic: epitope region mapping by sliding window.

Extracted from ``bepipred_engine.py`` so that it can be reused as-is across different
antigenicity engines (BepiPred-3.0, EpiDope): both produce a DataFrame
of raw per-residue scores (one row per residue, groupable by accession),
and this same gap-tolerant sliding window applies to either of
the two, changing only the score/accession/residue column name.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.utils.logger_config import setup_logger
from src.utils.table_format import Column, print_fixed_width_table

logger = setup_logger(__name__)


def resolve_residue_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    logger.warning(
        "No residue column was found among %s. Available columns: %s. "
        "Epitope regions will be reported with no amino acid sequence.",
        candidates,
        list(df.columns),
    )
    return None


def find_valid_windows(
    scores: List[float], threshold: float, window_size: int, max_gap_residues: int
) -> List[Tuple[int, int]]:
    """Slide a window of ``window_size`` (step 1) and return the valid ranges.

    A window ``[i, i + window_size - 1]`` (0-indexed, inclusive) is valid if,
    at once: (a) at most ``max_gap_residues`` of its residues have an
    individual score below ``threshold``, and (b) the mean score of the whole
    window is ``>= threshold``.

    Returns:
        A list of valid ``(start, end)`` ranges, in order of appearance (not
        yet merged).
    """
    n = len(scores)
    valid_windows = []
    for i in range(0, n - window_size + 1):
        window = scores[i : i + window_size]
        below_count = sum(1 for score in window if score < threshold)
        if below_count <= max_gap_residues and (sum(window) / window_size) >= threshold:
            valid_windows.append((i, i + window_size - 1))
    return valid_windows


def merge_overlapping_windows(windows: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping or adjacent valid windows into continuous regions.

    It assumes ``windows`` is ordered by start position (guaranteed by the
    sequential sweep of :func:`find_valid_windows`).
    """
    if not windows:
        return []

    merged = [windows[0]]
    for start, end in windows[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end + 1:  # overlapping or adjacent
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def extract_epitope_regions(
    raw_scores_df: pd.DataFrame,
    accession_col: str,
    score_col: str,
    residue_col_candidates: Sequence[str],
    threshold: float,
    min_length: int,
    window_size: int,
    max_gap_residues: int,
) -> pd.DataFrame:
    """Map epitope regions with a gap-tolerant sliding window.

    Entirely local logic, generic over any DataFrame of raw per-residue scores
    (one row per residue, groupable by ``accession_col``). Each residue's
    position is derived from the order of the rows within each accession
    (1-indexed) rather than from a position column.

    The algorithm (per accession, with a window step of 1 residue):

    1. For each position, it evaluates the window of ``window_size`` residues
       starting there: it is "valid" if at most ``max_gap_residues``
       individual residues fall below ``threshold`` AND the mean score of the
       whole window is ``>= threshold``.
    2. Valid windows that overlap or are adjacent are merged into a single
       continuous antigenic region.
    3. Each merged region is reported as an epitope if its final length is
       ``>= min_length``.

    Returns:
        A DataFrame with the columns ``accession``, ``start``, ``end``,
        ``length``, ``mean_score``, ``max_score`` and ``sequence``.
    """
    missing = {accession_col, score_col} - set(raw_scores_df.columns)
    if missing:
        raise ValueError(
            f"The input DataFrame does not hold the required columns {sorted(missing)}. "
            f"Columns found: {list(raw_scores_df.columns)}."
        )

    residue_col = resolve_residue_column(raw_scores_df, residue_col_candidates)
    records = []

    for accession, group in raw_scores_df.groupby(accession_col, sort=False):
        group = group.reset_index(drop=True)
        scores = group[score_col].tolist()

        valid_windows = find_valid_windows(scores, threshold, window_size, max_gap_residues)
        merged_regions = merge_overlapping_windows(valid_windows)

        for start, end in merged_regions:
            length = end - start + 1
            if length < min_length:
                continue

            block = group.iloc[start : end + 1]
            sequence = "".join(block[residue_col].astype(str)) if residue_col else ""
            records.append(
                {
                    "accession": accession,
                    "start": start + 1,
                    "end": end + 1,
                    "length": length,
                    "mean_score": float(block[score_col].mean()),
                    "max_score": float(block[score_col].max()),
                    "sequence": sequence,
                }
            )

    return pd.DataFrame.from_records(
        records,
        columns=["accession", "start", "end", "length", "mean_score", "max_score", "sequence"],
    )


def build_sequence_lookup(
    raw_scores_df: pd.DataFrame, accession_col: str, residue_col_candidates: Sequence[str]
) -> Dict[str, str]:
    """Reconstruct the full sequence per accession from raw per-residue scores.

    It concatenates the residue column in the row order of each group (the
    same 1-indexed positional order :func:`extract_epitope_regions` uses to
    compute ``start``/``end``). Used by ``src.engines.consensus`` to
    reconstruct the subsequence of MERGED regions whose final span may exceed
    the interval detected by any one engine on its own.

    Returns:
        A dictionary ``accession -> full sequence``. Empty if the residue
        column could not be resolved (see :func:`resolve_residue_column`).
    """
    residue_col = resolve_residue_column(raw_scores_df, residue_col_candidates)
    if residue_col is None:
        return {}
    return {
        accession: "".join(group[residue_col].astype(str))
        for accession, group in raw_scores_df.groupby(accession_col, sort=False)
    }


def print_epitope_table(epitopes_df: pd.DataFrame, empty_message: str) -> None:
    """Print a table of epitope regions to the console.

    With ``group_by``: each time the accession changes, a separator line is
    printed before that row, the same pattern as Phases 3/3b so that a
    multi-record FASTA (HIV clades, say) reads as blocks per protein rather
    than one continuous list.
    """
    if epitopes_df.empty:
        print(empty_message)
        return

    columns = [
        Column("accession", lambda r: r.accession, 28, "<"),
        Column("start", lambda r: str(r.start), 7, ">"),
        Column("end", lambda r: str(r.end), 7, ">"),
        Column("len", lambda r: str(r.length), 6, ">"),
        Column("mean", lambda r: f"{r.mean_score:.4f}", 8, ">"),
        Column("max", lambda r: f"{r.max_score:.4f}", 8, ">"),
        Column("sequence", lambda r: r.sequence, 0, "<", prefix="  "),
    ]
    print_fixed_width_table(
        epitopes_df.itertuples(index=False), columns, group_by=lambda r: r.accession
    )
