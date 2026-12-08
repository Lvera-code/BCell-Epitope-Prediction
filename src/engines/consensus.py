"""Phase 3 (final table): annotated logical union of epitope regions across N engines.

SUPERSEDED MECHANISM: since the move to continuous score fusion, the pipeline no
longer invokes this module. Phase 3 is served by
``src.engines.score_fusion`` (see the ADR in that module). This file is kept,
together with its tests, as the reference for the previous mechanism.

A generalization of the original union (BepiPred U EpiDope, 2 fixed engines) to
an arbitrary number of antigenicity engines (2, 3 or 4 according to the input
path: pure FASTA, PDB in 'structure_only' mode, or PDB in
'structure_and_sequence' mode, see ``pipeline.py``/``src.engines.engine_registry``).

The "Annotated Logical Union" directive (unchanged with respect to the original
design):

* Data preservation: EVERY region detected by ANY of the engines
  advances to Phase 4, not only those that coincide between several.
* Overlap merging: if regions from different engines OVERLAP
  (sharing at least one residue), they are not trimmed to the intersection; they are
  merged taking the minimum ``start`` and the maximum ``end`` of all of them,
  preserving the complete peptide (this includes transitive merging: a chain of
  regions A-B-C linked by successive overlaps is merged into a
  single final region, even though A and C on their own do not overlap).
* Analytical labelling: each final region is marked in the
  ``origin`` column according to its contributing engines, using 2-letter
  abbreviations (see ``_origin_label``): ``Bp`` (BepiPred), ``Ed`` (EpiDope), ``Dt``
  (DiscoTope-3.0), ``Sn`` (ScanNet). A single engine is reported alone (for example
  ``'Bp'``); two or three engines are joined with ``'+'`` in the same order in which
  the keys of ``engine_dfs`` appear (for example ``'Bp+Ed'``, ``'Dt+Sn'``,
  ``'Bp+Dt'``, ``'Bp+Ed+Dt'``), which allows ANY
  partial combination to be distinguished unambiguously, whichever they are.
  The only exception: when all 4 engines contribute at once, the label is
  ``'Full consensus'`` instead of ``'Bp+Ed+Dt+Sn'``.

Since transitive merging can extend a final region beyond the span
detected by any of the engines separately, the subsequence of
each final region is reconstructed from a complete per-accession sequence
lookup (``sequence_lookup``, see
``src.engines.epitope_mapping.build_sequence_lookup`` for sequence
engines and ``src.utils.structure_parser.StructureRecord.sequence`` for
structural engines) instead of trimming the individual subsequences that
each engine already carries.

ADR: structural engine coordinates and ``position_mapping``
----------------------------------------------------------------------
DiscoTope-3.0 and ScanNet run on the single-chain PDB that
Phase 1.5 writes (``StructureRecord.chain_pdb_path``) and both renumber their
results from 1 over that same chain (documented in DiscoTope-3.0's own README:
"Relative residue index, re-numbered from 1"). That numbering
is, by construction, the SAME positional convention as
``StructureRecord.position_mapping.fasta_position`` (also sequential from
1 over the chosen chain): in the expected case, a structural engine's
``start``/``end`` ALREADY match the position in ``sequence_lookup`` without
needing any arithmetic transformation. ``position_mapping`` is used here
as a VERIFICATION of that assumption, not as an arithmetic translation
table: if an engine reports coordinates beyond the length of the derived
sequence (a signal that that engine parsed a different subset of residues
from the one ``structure_parser`` used, for example because of a different
incomplete-backbone rule), an explicit WARNING is logged instead of failing
silently or fabricating an unverified translation. If a structure triggers
this warning, this is the exact point in the code to review.
"""

from typing import Dict, List, Optional, Sequence

import pandas as pd

from src.utils.logger_config import setup_logger
from src.utils.table_format import Column, print_fixed_width_table

logger = setup_logger(__name__)

MIN_FINAL_PEPTIDE_LENGTH = 9

_BASE_COLUMNS = ["accession", "start", "end", "length", "sequence", "origin"]

# Display names for the 'origin' column. Engines not listed here (any new key
# added to ENGINE_REGISTRY in the future) fall back to `key.capitalize()` as a
# reasonable default, see `_display_name`.
_ENGINE_DISPLAY_NAMES = {
    "bepipred": "BepiPred",
    "epidope": "EpiDope",
    "discotope": "DiscoTope-3.0",
    "scannet": "ScanNet",
}

# Two-letter abbreviations for the 'origin' column (see `_origin_label`).
# Engines not listed here (any new key added to ENGINE_REGISTRY in the future)
# fall back to `key[:2].capitalize()` as a reasonable default.
_ENGINE_ABBREVIATIONS = {
    "bepipred": "Bp",
    "epidope": "Ed",
    "discotope": "Dt",
    "scannet": "Sn",
}

# The set of engines for which 'origin' uses the special label 'Full
# total' instead of the abbreviations joined by '+' (see `_origin_label`).
# Fixed to ENGINE_REGISTRY's current four engines.
_ALL_ENGINES = frozenset({"bepipred", "epidope", "discotope", "scannet"})


def _engine_abbreviation(engine_key: str) -> str:
    return _ENGINE_ABBREVIATIONS.get(engine_key, engine_key[:2].capitalize())


def _origin_label(contributing_keys: Sequence[str]) -> str:
    """The 'origin' label for a set of contributing engines.

    ``'Full consensus'`` if EXACTLY the four engines of ``_ALL_ENGINES``
    contribute; otherwise the two-letter abbreviations of the contributing
    engines joined by ``'+'``, preserving the order of ``contributing_keys``
    (a single engine is reported on its own, without a '+').
    """
    if frozenset(contributing_keys) == _ALL_ENGINES:
        return "Full consensus"
    return "+".join(_engine_abbreviation(key) for key in contributing_keys)


def _display_name(engine_key: str) -> str:
    return _ENGINE_DISPLAY_NAMES.get(engine_key, engine_key.capitalize())


def accession_id(accession: str) -> str:
    """Normalize an accession to its first space-separated token.

    BepiPred-3.0 keeps the whole FASTA header as the accession, whereas
    EpiDope (through its own CLI, flags ``--idpos 0 --delim ' '`` by default)
    keeps only the first token as the gene ID. The structural engines
    (DiscoTope-3.0/ScanNet) already report a single-token accession
    (``Path(pdb_path).stem``, see
    ``discotope_engine.py``/``scannet_engine.py``), so this normalization is a
    no-op for them. Without it the cross-reference between engines never finds
    a match for any header of more than one word.
    """
    return accession.split()[0] if accession else accession


def _build_columns(engine_keys: Sequence[str]) -> List[str]:
    per_engine: List[str] = []
    for key in engine_keys:
        per_engine += [f"{key}_score", f"{key}_region"]
    return _BASE_COLUMNS + per_engine


def _warn_if_out_of_bounds(
    accession: str,
    engine_groups: Dict[str, Optional[pd.DataFrame]],
    full_sequence: str,
) -> None:
    """Check that no engine reports coordinates beyond ``full_sequence``.

    See the module ADR: for structural engines this verifies the assumption
    "the engine's numbering == fasta_position" rather than performing an
    arithmetic translation.
    """
    if not full_sequence:
        return
    expected_len = len(full_sequence)
    for engine_key, group in engine_groups.items():
        if group is None or group.empty:
            continue
        max_end = int(group["end"].max())
        if max_end > expected_len:
            logger.warning(
                "Accession '%s': engine '%s' reports coordinates up to position %d, beyond "
                "the length of the derived sequence (%d aa). Each engine's numbering is assumed "
                "to map 1:1 onto 'fasta_position' (see the ADR in consensus.py); this "
                "discrepancy suggests the engine parsed a different subset of residues from the "
                "one structure_parser used for this accession -- check it by hand before "
                "trusting this region's coordinates.",
                accession, _display_name(engine_key), max_end, expected_len,
            )


def _merge_accession_intervals(
    engine_groups: Dict[str, Optional[pd.DataFrame]], full_sequence: str
) -> List[dict]:
    """Merge by overlap the intervals of ALL engines for ONE accession.

    A standard line sweep: it gathers the intervals of every engine present in
    ``engine_groups``, sorts them by ``start`` and merges those sharing at
    least one residue (``next.start <= current_end``), whatever engine they
    come from. Each merged group keeps, per contributing engine, the mean of
    ``mean_score`` and the list of original regions (``start-end``
    coordinates) for traceability.
    """
    intervals = []
    for engine_key, group in engine_groups.items():
        if group is None:
            continue
        for row in group.itertuples(index=False):
            intervals.append((row.start, row.end, engine_key, row.mean_score))

    if not intervals:
        return []

    intervals.sort(key=lambda iv: (iv[0], iv[1]))

    def _new_bucket_map(start: int, end: int, engine_key: str, score: float) -> dict:
        return {engine_key: {"scores": [score], "regions": [f"{start}-{end}"]}}

    first_start, first_end, first_engine, first_score = intervals[0]
    merged_groups = [[first_start, first_end, _new_bucket_map(first_start, first_end, first_engine, first_score)]]

    for start, end, engine_key, score in intervals[1:]:
        group = merged_groups[-1]
        if start <= group[1]:  # overlap: it shares at least one residue with the open group
            group[1] = max(group[1], end)
            bucket = group[2].setdefault(engine_key, {"scores": [], "regions": []})
            bucket["scores"].append(score)
            bucket["regions"].append(f"{start}-{end}")
        else:
            merged_groups.append([start, end, _new_bucket_map(start, end, engine_key, score)])

    engine_order = list(engine_groups.keys())
    records = []
    for group_start, group_end, members in merged_groups:
        contributing = [key for key in engine_order if key in members]
        origin = _origin_label(contributing)
        length = group_end - group_start + 1

        record = {
            "start": group_start,
            "end": group_end,
            "length": length,
            "sequence": full_sequence[group_start - 1 : group_end] if full_sequence else "",
            "origin": origin,
        }
        for engine_key in engine_order:
            info = members.get(engine_key)
            record[f"{engine_key}_score"] = (sum(info["scores"]) / len(info["scores"])) if info else float("nan")
            record[f"{engine_key}_region"] = ";".join(info["regions"]) if info else ""
        records.append(record)
    return records


def build_annotated_union_table(
    engine_dfs: Dict[str, pd.DataFrame],
    sequence_lookup: Dict[str, str],
    position_mapping: Optional[pd.DataFrame] = None,
    min_length: int = MIN_FINAL_PEPTIDE_LENGTH,
) -> pd.DataFrame:
    """Unite (not intersect) the epitope regions of N engines, merging overlaps.

    It works correctly with any non-empty subset of engines: the three
    scenarios the pipeline supports are ``{bepipred, epidope}`` (Route 1),
    ``{discotope, scannet}`` (Route 2, structural only -- it does NOT assume
    there is always at least one sequence engine contributing) and all four
    engines together (Route 3).

    Args:
        engine_dfs: A dictionary ``engine_name -> DataFrame`` of epitopes
            already extracted (the output of each engine's
            ``extract_epitopes``: the columns ``accession``, ``start``,
            ``end``, ``mean_score``, ...). The keys must match those of
            ``ENGINE_REGISTRY`` (``'bepipred'``, ``'epidope'``,
            ``'discotope'``, ``'scannet'``); the order of the keys determines
            the order in which the contributing engines are listed in the
            ``origin`` column. A ``None`` or empty DataFrame for a key is
            treated as "that engine did not run for any accession" (not an
            error).
        sequence_lookup: ``accession -> full sequence``. For sequence engines
            see ``src.engines.epitope_mapping.build_sequence_lookup``; for
            structure input, ``StructureRecord.sequence`` (ATMSEQ). It is
            needed because a merged region may exceed the span detected by any
            one engine on its own.
        position_mapping: Optional. The ``DataFrame`` of
            ``StructureRecord.position_mapping`` (one row per
            structure-type accession), used SOLELY to verify that the
            structural engines' coordinates do not exceed the length of the
            derived sequence (see the module ADR) -- it is not used to
            translate coordinates arithmetically. If ``None``, that check is
            skipped.
        min_length: An unbreakable length filter applied at the end
            (``MIN_FINAL_PEPTIDE_LENGTH`` by default, 9 aa).

    Returns:
        A DataFrame with one row per final region (merged or individual):
        ``accession``, ``start``/``end``/``length``, ``sequence``, ``origin``
        (see :func:`_origin_label`: two-letter abbreviations joined by ``'+'``
        -- ``'Bp'``, ``'Ed'``, ``'Dt'``, ``'Sn'``, or combinations such as
        ``'Bp+Ed'``/``'Dt+Sn'``/``'Bp+Dt'`` and so on -- except ``'Full
        total'`` when all four engines contribute at once) and, for each
        engine of ``engine_dfs``, ``{engine}_score``/``{motor}_region``
        (``NaN``/empty if that engine did not contribute to the region). Rows
        with ``length < min_length`` are excluded.

    Raises:
        ValueError: If ``engine_dfs`` is empty (at least one engine is needed
            to build the union).
    """
    if not engine_dfs:
        raise ValueError("engine_dfs cannot be empty: at least one antigenicity engine is needed.")

    columns = _build_columns(engine_dfs.keys())

    by_engine_by_accession: Dict[str, Dict[str, pd.DataFrame]] = {}
    for engine_key, df in engine_dfs.items():
        if df is None or df.empty:
            by_engine_by_accession[engine_key] = {}
        else:
            by_engine_by_accession[engine_key] = {
                aid: group for aid, group in df.groupby(df["accession"].map(accession_id), sort=False)
            }

    all_ids = list(dict.fromkeys(aid for groups in by_engine_by_accession.values() for aid in groups.keys()))
    if not all_ids:
        return pd.DataFrame(columns=columns)

    records = []
    for accession in all_ids:
        full_sequence = sequence_lookup.get(accession, "")
        engine_groups = {key: by_engine_by_accession[key].get(accession) for key in engine_dfs.keys()}

        if position_mapping is not None:
            _warn_if_out_of_bounds(accession, engine_groups, full_sequence)

        for rec in _merge_accession_intervals(engine_groups, full_sequence):
            rec["accession"] = accession
            records.append(rec)

    union_df = pd.DataFrame.from_records(records, columns=columns)
    if union_df.empty:
        return union_df

    union_df = union_df[union_df["length"] >= min_length].reset_index(drop=True)
    union_df = union_df.sort_values(["accession", "start", "end"]).reset_index(drop=True)
    return union_df


def print_union_table(union_df: pd.DataFrame, engine_keys: Optional[Sequence[str]] = None) -> None:
    """Print the annotated union table (contributing engines per region) to the console.

    Args:
        union_df: Output of :func:`build_annotated_union_table`.
        engine_keys: Explicit order of the ``{engine}_score`` columns to show.
            If ``None`` (the default), they are derived from the columns
            present in ``union_df`` that end in ``'_score'``, preserving their
            order of appearance.
    """
    if union_df.empty:
        print(
            f"No epitope regions (from any engine) of at least "
            f"{MIN_FINAL_PEPTIDE_LENGTH} aa were found after the union."
        )
        return

    if engine_keys is None:
        engine_keys = [c[: -len("_score")] for c in union_df.columns if c.endswith("_score")]

    def _score(value: float) -> str:
        return f"{value:.4f}" if pd.notna(value) else "-"

    columns = [
        Column("accession", lambda r: r.accession, 28, "<"),
        Column("start", lambda r: str(r.start), 7, ">"),
        Column("end", lambda r: str(r.end), 7, ">"),
        Column("len", lambda r: str(r.length), 6, ">"),
        Column("origin", lambda r: r.origin, 18, "<", prefix="  "),
    ]
    for key in engine_keys:
        header = f"{key[:8]}_sc"
        columns.append(Column(header, lambda r, k=key: _score(getattr(r, f"{k}_score")), 10, ">", prefix="  "))
    columns.append(Column("sequence", lambda r: r.sequence, 0, "<", prefix="  "))

    print_fixed_width_table(union_df.itertuples(index=False), columns, group_by=lambda r: r.accession)

    origin_counts: Dict[str, int] = {}
    for value in union_df["origin"]:
        origin_counts[value] = origin_counts.get(value, 0) + 1
    summary = ", ".join(f"{count} {origin}" for origin, count in origin_counts.items())
    print(
        f"\nPhase 3 summary: {len(union_df)} region(s) after the length filter (>= "
        f"{MIN_FINAL_PEPTIDE_LENGTH} aa) -> {summary}."
    )
