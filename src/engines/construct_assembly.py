"""Phase 7: automatic assembly of the multi-epitope vaccine construct.

It takes the candidates that already survived the rest of the pipeline (B-cell from
Phase 4/4b/4c, HTL from Phase 5, CTL from Phase 5b), selects the best
``Settings.CONSTRUCT_TOP_N_PER_CLASS`` per class, and concatenates them with the
standard linkers of the multi-epitope vaccine design field into a single
FASTA, together with a 100% traceable metadata table (which individual peptide
contributed each stretch, in what order, which linker was used at each junction). The logic is
ALMOST 100% pure (no subprocess): Phase 6b (``conservation_engine``,
OPTIONAL, only if the user passed ``--conservation-panel``) runs BLASTp
BEFORE getting here and delivers ``conservation_df`` already computed, exactly
like ``algpred_df``/``stackgly_df``. This invariant is what allows
most of this module to be tested with synthetic DataFrames. The ONLY deliberate
exception: ``_pad_short_bcell_candidates`` DOES invoke AlgPred2/StackGlyEmbed
for real (a re-check of the extended sequence with flanks, see its
docstring), justified because that extended sequence is new content
that Phase 4b/4c never evaluated, not something that came precomputed.

Assembly rules (standard convention of the field, with multiple sources
that agree):

* CTL intra-block linker: ``AAY``, a proteasome cleavage site in
  mammalian cells, it releases each epitope correctly during
  antigen processing and avoids spurious junctional binding epitopes.
* HTL intra-block linker: ``GPGPG``, a universal spacer (Livingston
  et al. 2002), it breaks junctional immunogenicity and preserves the ability
  of each epitope to induce a Th response.
* B-cell intra-block linker: ``KK``, it maintains the specificity of each
  individual epitope.
* Linker between blocks of different classes: ``GPGPG`` (the same universal
  spacer, used consistently in the literature as a bridge between
  blocks, not only intra-HTL).
* Block order: B-cell -> HTL -> CTL. Final decision: there is no strong
  consensus in the literature on the optimal order (the linkers already guarantee
  correct release by antigen processing, independently of
  position); it is anchored on B-cell because that was the project's original
  humoral focus (bnAb/HIV).
* Without adjuvant: an ACTIVE decision not to include one in this version. The
  choice (beta-defensin, PADRE, flagellin, L7/L12, etc.) requires
  biological/strategic criteria specific to the pathogen/host, out of
  scope for this pipeline. ``assemble_construct`` accepts an
  optional ``adjuvant_sequence`` (``None`` by default) to insert it at
  the N-terminus with its own rigid EAAAK linker (Arai et al. 2001) without
  redesigning anything, if it is decided to add one later.

Top-N selection per class (necessary in practice: a real run with
GP120 gave 18 valid candidates in HTL/Phase 5 alone, too many for a
manageable construct):

* B-cell: from ``safe_df`` (Phase 4 'Safe'), ALL candidates enter the
  ranking, including those marked 'Allergen' by AlgPred2 (Phase 4b).
  They used to be discarded here; this was reverted
  because that same AlgPred2 verdict turned out not to correspond with real
  clinical/population data in most of the 9 candidates
  evaluated in the publication validation (7 of 9 marked 'Allergen'
  without a documented allergenicity correlate, correlating instead
  with the width of the region reaching them from Phase 3, not with the real
  chemistry of the antigen). Excluding automatically on the basis of that verdict
  lost real and safe candidates. Just as with glycosylation
  (next paragraph): there are also described antibodies that
  recognize regions with sequence similarity to known allergens
  without that implying real risk, so there is no longer a
  universal mechanistic reason to exclude. Instead, each candidate is
  annotated with its allergenicity verdict (the ``allergen`` column, visible
  in ``source_score_note`` of the final construct) so that the decision
  is informed, not automatic. N-glycosylation (StackGlyEmbed,
  Phase 4c) does not exclude candidates either:
  there are described antibodies that specifically recognize glycosylated
  regions (e.g. HIV envelope epitopes), so discarding
  by glycosylation lost biologically valid candidates without a
  universal mechanistic reason. Instead, each candidate is annotated with
  its glycosylation status (the ``glycosylated`` column, visible in
  ``source_score_note`` of the final construct). A peptide WITHOUT any
  sequon in the Phase 4c report is annotated as ``glycosylated=False``
  (Phase 4c only produces rows for real sequons). The top-N is chosen
  by the HIGHEST of its available ``'{engine}_score'`` values (BepiPred/EpiDope/
  DiscoTope/ScanNet, whichever exists for that row), without a prior filter
  by allergenicity or glycosylation. ``documented_region`` is also annotated
  (Phase 6c, IEDB): ``True`` if the candidate overlaps
  with a protection/neutralization epitope ALREADY DOCUMENTED in some
  studied pathogen, purely informative, just like
  ``conservation_pct``, it does NOT influence the ranking yet. It only applies to
  B-cell (not HTL/CTL, see the docstring of ``src.engines.iedb_engine``).
* HTL/CTL: from the ``'Valid Candidate'`` entries of Phase 5/5b (``build_traceback_report``
  already filters to those), ALL windows are kept regardless
  of whether they overlap a 'Glycosylated' sequon from Phase 4c, the same reasoning
  as B-cell above. ``_glycosylated_regions``/``_overlaps_glyco_region``
  (the same positional overlap mechanism that ``tmbed_engine`` uses
  to mask TM/signal in Phase 3b) now only ANNOTATE the
  ``glycosylated`` column per row, they do not discard. The windows are collapsed by
  ``core_9aa`` (the same binding core evaluated in neighbouring position
  windows is the same prediction, not distinct epitopes, the same criterion
  as ``_deduplicate_protein_mode_windows`` of
  ``netmhciipan_engine.py``/``netmhcpan_engine.py``, but here collapsing
  ALL promiscuity, not only by exact triple), keeping the best
  row (more promiscuous alleles, then lower %Rank; in CTL it additionally prioritizes
  ``netcleave_c_term_match == True`` first). Top-N over those deduplicated
  rows, the same ordering criterion.
* HTL/CTL are NOT excluded by allergenicity (AlgPred2), unlike
  B-cell: AlgPred2 predicts IgE/mast cell potential, which depends on the
  epitope circulating INTACT and exposed to be recognized by an antibody,
  exactly the B-cell scenario. A core of 8-11 aa that lives hidden
  in the MHC groove never circulates free in that way, so the
  mechanistic basis for discarding it as "allergenic" is much
  weaker. That filter is deliberately not applied there, so as not to discard
  valid MHC candidates without a solid biological reason.

Design decision: the "epitope" inserted into the HTL/CTL blocks is
``sequence_f5`` (the complete evaluated window, a 15-mer for HTL, the
complete evaluated peptide for CTL), NOT just ``core_9aa`` (the real binding
core evaluated by NetMHCIIpan/NetMHCpan). The flanking
residues around the core also contribute to recognition
(stability of the peptide-MHC/TCR interaction, correct antigen
processing), so reducing the inserted block to the minimal core
discarded that contribution unnecessarily. ``core_9aa`` is still used
to deduplicate overlapping candidates (the same binding core = the same
prediction, whatever the complete window containing it) and is
recorded in the traceability, but the sequence that enters the final
construct is the complete window.

Handling of overlaps between candidate epitopes: the user's FINAL decision
NOT to merge epitopes of DIFFERENT CLASSES even if they overlap in
position within the source protein (e.g. a B-cell that overlaps
with an HTL). Merging them would break the semantics of the linkers, since
each block expects a peptide of that specific class, not a hybrid. The
INTRA-class merge (two candidates of the SAME class that overlap) is already
resolved by Phase 3 (annotated union of overlapping regions of the same engine
type, before the classes separate in Phase 4b/4c/5/5b), so there is no
need to resolve it again here.

Maximum length of B-cell candidates (``Settings.CONSTRUCT_BCELL_MAX_LENGTH``,
20 aa): unlike HTL/CTL (a fixed-size window imposed by
NetMHCIIpan/NetMHCpan), a B-cell candidate comes from the annotated union of
Phase 3, which can transitively merge overlapping regions of several
engines into a single sequence of tens of aa, longer than a typical linear
B-cell epitope, and without individually evaluating each sub-stretch by
AlgPred2/glycosylation. If the selected candidate exceeds the maximum,
``_trim_long_bcell_candidates`` trims it to the sub-window with the highest
per-residue score (re-reading the raw Phase 2 CSVs, the same anti-scale-bias
criterion of per-engine percentile as the ranking of ``_select_bcell_candidates``)
instead of inserting the complete merged region. The trim happens AFTER
the top-N (the ranking is still by the strength of the complete region), and
is recorded in ``trimmed_from_length`` for traceability.

Native flanks on SHORT B-cell candidates (``Settings.
CONSTRUCT_BCELL_FLANK_THRESHOLD``, 15 aa / ``Settings.
CONSTRUCT_BCELL_FLANK_PADDING``, 3 aa per side): a B-cell candidate at the
length floor (9 aa, ``MIN_FINAL_PEPTIDE_LENGTH`` of ``consensus.py``) does NOT
have the same cushion of context as HTL/CTL. There, the flanks of
``sequence_f5`` were ALREADY evaluated by NetMHCIIpan/NetMHCpan alongside the
core (real computational evidence, we merely decided not to discard it). The
B-cell engines do not have that two-level structure: the limit of the
Phase 3 union IS ALREADY the complete limit of what any engine marked
as antigenic. There is no smaller "core" hidden inside a
larger window that the engine evaluated and we are not using.
Extending a short candidate adds native residues that NO engine flagged as
antigenic: it is a DESIGN assumption (structural context/exposure of the
paratope beyond an arbitrary statistical threshold, a practice recognized
in the multi-epitope vaccine literature), not a tool finding like
the rest of this pipeline. That is why it is annotated separately
(``flanked_from_length``) and is NOT mixed with the same level of certainty as
``bepipred_score``/etc. ``_pad_short_bcell_candidates`` re-checks the
ALREADY extended sequence with AlgPred2/StackGlyEmbed for real (it is new
content, Phase 4b/4c never saw it) and annotates the allergenicity verdict of
the extended version in the ``allergen`` column. The padding is ALWAYS
applied, it is no longer discarded if the extended version comes out 'Allergen'
(this reverts the previous invariant: allergenicity no longer
excludes anything in B-cell, see the paragraph above). Glycosylation,
as before, is only re-annotated (it never excluded in B-cell). It applies only to candidates <15 aa: those that already measure 15-20 aa
are not touched (there is no evidence that they lack context), and those that
exceed 20 aa go to the trim above, never to padding (disjoint ranges
by construction).
"""

from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from src.config.settings import Settings
from src.engines import bepipred_engine, discotope_engine, epidope_engine, scannet_engine
from src.engines.algpred_engine import predict_allergenicity
from src.engines.blast_engine import filter_self_tolerant
from src.engines.stackglyembed_engine import predict_nglycosylation
from src.utils.table_format import Column, print_fixed_width_table

# Engines that produce a PER-RESIDUE score cached in '{input_stem}_{motor}_raw.csv'
# (the same file name '_cached_raw_scores'/'_cached_structural_raw_scores' write
# in pipeline.py) -- used by '_trim_long_bcell_candidates' to find the
# highest-scoring real sub-window inside an over-long merged B-cell region. It
# reuses each engine's ACCESSION_COLUMN/SCORE_COLUMN constants rather than
# hardcoding column names, so it does not fall out of step if an engine renames
# its output column.
_RAW_SCORE_ENGINES = {
    "bepipred": (bepipred_engine.ACCESSION_COLUMN, bepipred_engine.SCORE_COLUMN),
    "epidope": (epidope_engine.ACCESSION_COLUMN, epidope_engine.SCORE_COLUMN),
    "discotope": (discotope_engine.ACCESSION_COLUMN, discotope_engine.SCORE_COLUMN),
    "scannet": (scannet_engine.ACCESSION_COLUMN, scannet_engine.SCORE_COLUMN),
}


class _Block(NamedTuple):
    label: str
    rows: List
    intra_linker: str
    sequence_getter: object  # Callable[[row], str]


def _load_per_residue_scores(output_dir: Path, input_stem: str, accession: str) -> pd.DataFrame:
    """Combine the per-residue score of ``accession`` across every engine with a cached raw CSV.

    Each engine contributes its score normalized to a percentile WITHIN its
    own column (the same anti-scale-bias criterion as the ranking in
    ``_select_bcell_candidates``), averaged across the available engines. The
    raw CSVs are already cached by Phase 2
    (``_cached_raw_scores``/``_cached_structural_raw_scores`` in
    ``pipeline.py``): this function only re-reads them, it does not run any
    engine again. The (1-indexed) position is inferred from the ORDER of the
    rows within each ``accession`` -- the raw CSVs of these four engines carry
    no explicit position column, only residues in sequence order.

    Returns:
        A DataFrame with the columns ``position``/``combined_score``, or empty
        if no engine has a cached raw CSV for this ``input_stem`` (if Phase 2
        has not run yet, for instance, which should not happen in Phase 7).
    """
    per_engine_percentiles = []
    for engine_key, (accession_col, score_col) in _RAW_SCORE_ENGINES.items():
        raw_path = output_dir / f"{input_stem}_{engine_key}_raw.csv"
        if not raw_path.is_file():
            continue
        raw_df = pd.read_csv(raw_path)
        if accession_col not in raw_df.columns or score_col not in raw_df.columns:
            continue
        acc_rows = raw_df[raw_df[accession_col] == accession].reset_index(drop=True)
        if acc_rows.empty:
            continue
        percentile = acc_rows[score_col].rank(pct=True)
        percentile.index = acc_rows.index + 1  # 1-indexed position
        per_engine_percentiles.append(percentile)

    if not per_engine_percentiles:
        return pd.DataFrame(columns=["position", "combined_score"])

    combined = pd.concat(per_engine_percentiles, axis=1).mean(axis=1, skipna=True)
    return combined.rename("combined_score").rename_axis("position").reset_index()


# STRUCTURAL engines whose epitope may be conformational and discontinuous in
# linear sequence (see Section 3.2 and the Discussion of the paper): 'origin'
# holds their short label when that engine contributed to the merged region.
# threshold_fn receives the accession's list of raw scores and returns the real
# production threshold used in Phase 3 for THAT accession (fixed for
# DiscoTope-3.0; adaptive by percentile for ScanNet, as in 'extract_epitopes').
_STRUCTURAL_ENGINES = {
    "discotope": ("Dt", lambda scores: Settings.DISCOTOPE_THRESHOLD),
    "scannet": ("Sn", lambda scores: float(np.percentile(scores, Settings.SCANNET_THRESHOLD_PERCENTILE))),
}


def _annotate_conformational_coverage(
    selected: pd.DataFrame, output_dir: Path, input_stem: str,
) -> pd.DataFrame:
    """Annotate what fraction of the real conformational patch fell inside the synthesized window.

    DiscoTope-3.0 and ScanNet score conformational epitopes that may be
    discontinuous in linear sequence (Section 3.2). Collapsing that signal
    into a contiguous window in order to produce a synthesizable peptide is a
    deliberate design decision rather than a real biological property -- this
    function does NOT change what is synthesized, it only makes explicit how
    much of the real patch was left out: for each candidate whose 'origin'
    includes 'Dt' and/or 'Sn', it computes what percentage of the residues
    THAT engine scored above its own production threshold, ACROSS THE WHOLE
    PROTEIN, falls inside the [start, end] range finally synthesized (after
    padding/trimming). If the candidate combines both structural engines, the
    coverage of each is averaged. It requires Phase 2's raw CSV to be cached
    already (the same source as ``_load_per_residue_scores``); when that is
    unavailable, it annotates nothing for that engine rather than failing.
    """
    if selected.empty or "origin" not in selected.columns:
        return selected
    annotated = selected.copy()
    annotated["conformational_coverage_pct"] = pd.NA

    for engine_key, (engine_label, threshold_fn) in _STRUCTURAL_ENGINES.items():
        accession_col, score_col = _RAW_SCORE_ENGINES[engine_key]
        raw_path = output_dir / f"{input_stem}_{engine_key}_raw.csv"
        if not raw_path.is_file():
            continue
        raw_df = pd.read_csv(raw_path)
        if accession_col not in raw_df.columns or score_col not in raw_df.columns:
            continue

        for idx, row in annotated.iterrows():
            if engine_label not in str(row.get("origin", "")):
                continue
            acc_rows = raw_df[raw_df[accession_col] == row["accession"]].reset_index(drop=True)
            if acc_rows.empty:
                continue
            scores = acc_rows[score_col].tolist()
            threshold = threshold_fn(scores)
            over_threshold_positions = [i + 1 for i, s in enumerate(scores) if s >= threshold]  # 1-indexed
            if not over_threshold_positions:
                continue
            inside = sum(1 for p in over_threshold_positions if row["start"] <= p <= row["end"])
            pct = 100.0 * inside / len(over_threshold_positions)
            prev = annotated.at[idx, "conformational_coverage_pct"]
            annotated.at[idx, "conformational_coverage_pct"] = pct if pd.isna(prev) else (prev + pct) / 2.0

    return annotated


def _best_subwindow(sequence: str, start: int, per_residue: pd.DataFrame, max_length: int) -> Tuple[str, int, int]:
    """Trim ``sequence`` (which starts at the absolute position ``start``) to ``max_length`` aa.

    It slides a window of ``max_length`` and picks the one with the highest
    combined score (the sum of ``per_residue['combined_score']`` inside the
    range). If ``per_residue`` is empty (no engine with a cached raw CSV for
    that ``accession`` -- which should not happen in normal use), it trims
    centred as a last resort rather than failing.

    Returns:
        The tuple ``(sub_sequence, new_start, new_end)``, both 1-indexed and
        absolute (the same convention as ``start``/``end`` in ``safe_df``).
    """
    length = len(sequence)
    if length <= max_length:
        return sequence, start, start + length - 1

    if per_residue.empty:
        offset = (length - max_length) // 2
    else:
        scores = per_residue.set_index("position")["combined_score"]
        window_sums = [
            scores.reindex(range(start + i, start + i + max_length)).sum(skipna=True)
            for i in range(length - max_length + 1)
        ]
        offset = max(range(len(window_sums)), key=lambda i: window_sums[i])

    new_start = start + offset
    new_end = new_start + max_length - 1
    return sequence[offset:offset + max_length], new_start, new_end


def _load_native_residues(output_dir: Path, input_stem: str, accession: str) -> Optional[pd.Series]:
    """Return the full native sequence of ``accession`` (1-indexed position -> residue).

    It re-reads the first available Phase 2 raw CSV for that ``accession`` --
    the same source as ``_load_per_residue_scores`` rather than an independent
    copy (which keeps padding and scoring from falling out of step should an
    engine differ in which positions it parsed, see the ``position_mapping``
    ADR in ``consensus.py``). It serves both the FASTA route
    (BepiPred/EpiDope) and the structure route (DiscoTope/ScanNet, single
    chain) -- all four raw CSVs carry a ``Residue`` column with the amino acid
    at each position.

    Returns:
        A ``pd.Series`` indexed by 1-indexed position, or ``None`` if no
        engine has a cached raw CSV for that accession (which should not
        happen in normal use).
    """
    for engine_key, (accession_col, _) in _RAW_SCORE_ENGINES.items():
        raw_path = output_dir / f"{input_stem}_{engine_key}_raw.csv"
        if not raw_path.is_file():
            continue
        raw_df = pd.read_csv(raw_path)
        if accession_col not in raw_df.columns or "Residue" not in raw_df.columns:
            continue
        acc_rows = raw_df[raw_df[accession_col] == accession].reset_index(drop=True)
        if acc_rows.empty:
            continue
        residues = acc_rows["Residue"].copy()
        residues.index = acc_rows.index + 1  # 1-indexed position
        return residues
    return None


def _pad_short_bcell_candidates(
    candidates: pd.DataFrame, output_dir: Path, input_stem: str, threshold: int, padding: int,
) -> pd.DataFrame:
    """Extend with native flanking residues every B-cell candidate shorter than ``threshold``.

    See the "Native flanks..." section of the module docstring for the full
    reasoning (why this is NOT the same as ``sequence_f5`` in HTL/CTL).
    Operationally:

    1. For each candidate with ``len(sequence) < threshold``, it proposes
       extending it by ``padding`` aa on each side using the real native
       sequence (``_load_native_residues``), clipped to the protein's bounds.
    2. It rechecks ALL proposals in one go with AlgPred2
       (``predict_allergenicity``) and StackGlyEmbed
       (``predict_nglycosylation``) -- this module's only exception to "no
       real subprocess", see the module docstring.
    3. The padding is ALWAYS applied: the allergenicity verdict of the
       extended version is annotated in ``allergen``, just as glycosylation is
       annotated in ``glycosylated`` -- neither excludes anything in B-cell.

    Candidates already at the protein's edge (``new_start == start`` and
    ``new_end == end``, with nowhere to extend) are left untouched. If
    ``_load_native_residues`` finds no cached raw CSV for an accession, that
    candidate is also left untouched (the same conservative fallback as
    ``_trim_long_bcell_candidates``: prefer not touching it to failing).

    It annotates ``flanked_from_length`` (the original length before padding,
    ``NaN`` if it was not extended) for traceability in ``source_score_note``.
    """
    if candidates.empty or output_dir is None or input_stem is None:
        return candidates

    padded = candidates.copy()
    short_rows = padded[padded["sequence"].str.len() < threshold]
    if short_rows.empty:
        padded["flanked_from_length"] = pd.NA
        return padded

    proposals: Dict[int, Tuple[str, int, int]] = {}
    for idx, row in short_rows.iterrows():
        residues = _load_native_residues(output_dir, input_stem, row["accession"])
        if residues is None or residues.empty:
            continue
        new_start = max(int(residues.index.min()), int(row["start"]) - padding)
        new_end = min(int(residues.index.max()), int(row["end"]) + padding)
        if new_start == row["start"] and new_end == row["end"]:
            continue
        new_seq = "".join(residues.loc[new_start:new_end])
        proposals[idx] = (new_seq, new_start, new_end)

    padded["flanked_from_length"] = pd.NA
    if not proposals:
        return padded

    proposal_seqs = sorted({seq for seq, _, _ in proposals.values()})
    algpred_check = predict_allergenicity(proposal_seqs, output_dir, filename_prefix=f"{input_stem}_bcell_flank_")
    glyco_check = predict_nglycosylation(proposal_seqs, output_dir, filename_prefix=f"{input_stem}_bcell_flank_")
    allergen_seqs = set(algpred_check[algpred_check["algpred_verdict"] == "Allergen"]["sequence"]) \
        if not algpred_check.empty else set()
    glyco_risky_seqs = set(glyco_check[glyco_check["stackglyembed_verdict"] == "Glycosylated"]["sequence"]) \
        if not glyco_check.empty else set()

    for idx, (new_seq, new_start, new_end) in proposals.items():
        original_length = len(padded.at[idx, "sequence"])
        padded.at[idx, "sequence"] = new_seq
        padded.at[idx, "start"] = new_start
        padded.at[idx, "end"] = new_end
        padded.at[idx, "allergen"] = new_seq in allergen_seqs
        padded.at[idx, "glycosylated"] = new_seq in glyco_risky_seqs
        padded.at[idx, "flanked_from_length"] = original_length

    return padded


def _trim_long_bcell_candidates(
    candidates: pd.DataFrame, output_dir: Path, input_stem: str, max_length: int,
) -> pd.DataFrame:
    """Trim every B-cell candidate exceeding ``max_length`` to its best sub-window (see ``_best_subwindow``).

    This applies only to the candidates ALREADY SELECTED (top N), not to the
    whole of ``safe_df``: the ranking still runs on the complete merged region
    (``_select_bcell_candidates``), and the trim is purely for the sequence
    that actually enters the construct. It annotates ``trimmed_from_length``
    (the original length, ``NaN`` if it was not trimmed) for traceability in
    ``source_score_note``.
    """
    if candidates.empty:
        return candidates
    trimmed = candidates.copy()
    original_lengths = trimmed["sequence"].str.len()
    for idx, row in trimmed.iterrows():
        if len(row["sequence"]) <= max_length:
            continue
        per_residue = _load_per_residue_scores(output_dir, input_stem, row["accession"])
        new_seq, new_start, new_end = _best_subwindow(row["sequence"], int(row["start"]), per_residue, max_length)
        trimmed.at[idx, "sequence"] = new_seq
        trimmed.at[idx, "start"] = new_start
        trimmed.at[idx, "end"] = new_end
    trimmed["trimmed_from_length"] = original_lengths.where(original_lengths > max_length)
    return trimmed


def _select_bcell_candidates(
    safe_df: pd.DataFrame, algpred_df: pd.DataFrame, stackgly_df: pd.DataFrame, top_n: int,
    conservation_map: Optional[Dict[str, float]] = None,
    iedb_matched_seqs: Optional[set] = None,
    output_dir: Optional[Path] = None,
    input_stem: Optional[str] = None,
    max_length: Optional[int] = None,
    flank_threshold: Optional[int] = None,
    flank_padding: Optional[int] = None,
    blast_db: str = Settings.BLAST_HUMAN_DB,
    identity_threshold: float = Settings.BLAST_IDENTITY_THRESHOLD,
) -> pd.DataFrame:
    """Annotate ``safe_df`` with allergenicity/glycosylation/conservation/documented-region (without excluding), rank by consensus across engines, top N.

    It no longer filters on 'Non-Allergen' -- every candidate in ``safe_df``
    enters the ranking, annotated with its AlgPred2 verdict in the
    ``allergen`` column (``True`` = 'Allergen'). See the allergenicity
    paragraph of the module docstring for the reasoning.

    The ranking uses each candidate's percentile WITHIN the ``{engine}_score``
    column it belongs to (``rank(pct=True)``) rather than the raw score: the
    engines do not share a scale (DiscoTope-3.0 is a calibrated score that may
    exceed 1, whereas BepiPred/EpiDope/ScanNet are probabilities in [0,1]), so
    averaging or maximizing the raw values biased the ranking towards the
    engine with the largest numeric range rather than towards the strongest
    candidate. Averaging percentiles (``mean``, not ``max``) rewards CONSENSUS
    across engines: a candidate seen as strong by several engines beats one
    that a single engine sees as exceptional.
    """
    if safe_df.empty:
        return safe_df

    allergen_seqs = set(algpred_df[algpred_df["algpred_verdict"] == "Allergen"]["sequence"]) \
        if not algpred_df.empty else set()
    glyco_risky_seqs = set(stackgly_df[stackgly_df["stackglyembed_verdict"] == "Glycosylated"]["sequence"]) \
        if not stackgly_df.empty else set()

    candidates = safe_df.copy()
    if candidates.empty:
        return candidates
    candidates["allergen"] = candidates["sequence"].isin(allergen_seqs)
    candidates["glycosylated"] = candidates["sequence"].isin(glyco_risky_seqs)
    if conservation_map:
        candidates["conservation_pct"] = candidates["sequence"].map(conservation_map)
    if iedb_matched_seqs:
        candidates["documented_region"] = candidates["sequence"].isin(iedb_matched_seqs)

    score_cols = [c for c in candidates.columns if c.endswith("_score")]
    if score_cols:
        percentiles = candidates[score_cols].rank(pct=True, na_option="keep")
        candidates["_rank_score"] = percentiles.mean(axis=1, skipna=True)
    else:
        candidates["_rank_score"] = 0.0
    candidates = candidates.sort_values("_rank_score", ascending=False)
    selected = candidates.head(top_n).drop(columns="_rank_score")

    if output_dir is not None and input_stem is not None:
        selected = _pad_short_bcell_candidates(
            selected, output_dir, input_stem,
            flank_threshold or Settings.CONSTRUCT_BCELL_FLANK_THRESHOLD,
            flank_padding or Settings.CONSTRUCT_BCELL_FLANK_PADDING,
        )
        selected = _trim_long_bcell_candidates(
            selected, output_dir, input_stem, max_length or Settings.CONSTRUCT_BCELL_MAX_LENGTH
        )
        # Coverage of the real conformational patch (Dt/Sn) inside the window
        # ALREADY trimmed/extended -- this must come AFTER padding/trimming, over
        # the [start, end] range that is actually synthesized, not over the
        # original merged region of Phase 3 (see the docstring of
        # '_annotate_conformational_coverage').
        selected = _annotate_conformational_coverage(selected, output_dir, input_stem)
        # Self-tolerance recheck over the FINAL sequence (already trimmed or
        # extended), AFTER padding/trimming: neither the original Phase 4 (which
        # ran over the parent region, potentially longer) nor the flank padding
        # (which rechecks only AlgPred2/StackGlyEmbed) covers this -- see the
        # docstring of 'blast_engine.filter_self_tolerant'.
        selected = filter_self_tolerant(selected, "sequence", db_path=blast_db, identity_threshold=identity_threshold)
    return selected


def _dedupe_by_core(candidate_df: pd.DataFrame, sort_columns: List[Tuple[str, bool]]) -> pd.DataFrame:
    """Collapse rows sharing the same 'core_9aa', keeping the 'best' according to ``sort_columns``.

    ``sort_columns``: a list of ``(column, ascending)`` in order of priority
    (the first being the main tie-breaking criterion).
    """
    if candidate_df.empty:
        return candidate_df
    by_cols = [c for c, _ in sort_columns]
    ascending = [asc for _, asc in sort_columns]
    ordered = candidate_df.sort_values(by=by_cols, ascending=ascending)
    return ordered.drop_duplicates(subset="core_9aa", keep="first")


def _glycosylated_regions(safe_df: pd.DataFrame, stackgly_df: pd.DataFrame) -> pd.DataFrame:
    """Translate each 'Glycosylated' sequon of Phase 4c to its ABSOLUTE position in the full protein.

    ``stackgly_df['sequon_position']`` is 1-indexed but LOCAL to the parent
    'Safe' peptide (see
    ``stackglyembed_engine.print_glycosylation_report``), not to the full
    protein -- in order to compare it against the (absolute) ``start``/``end``
    of ``htl_df``/``ctl_df``, that parent peptide's ``start`` in ``safe_df``
    must be added to it.

    Returns:
        A DataFrame with the columns ``accession``/``start``/``end``
        (1-indexed, the three residues of the N-X-[S/T] motif), one row per
        glycosylated sequon. Empty if there is no 'Glycosylated' sequon at all.
    """
    if stackgly_df.empty or safe_df.empty:
        return pd.DataFrame(columns=["accession", "start", "end"])
    glyco = stackgly_df[stackgly_df["stackglyembed_verdict"] == "Glycosylated"]
    if glyco.empty:
        return pd.DataFrame(columns=["accession", "start", "end"])
    parent = safe_df[["accession", "start", "sequence"]].rename(columns={"start": "parent_start"})
    merged = glyco.merge(parent, on="sequence", how="inner")
    merged["start"] = merged["parent_start"] + merged["sequon_position"] - 1
    merged["end"] = merged["start"] + 2
    return merged[["accession", "start", "end"]]


def _overlaps_any_region(row, regions: pd.DataFrame) -> bool:
    """Report whether ``row`` (with ``accession``/``start``/``end``) overlaps any row of ``regions``.

    The same positional overlap mechanism
    ``tmbed_engine.discard_overlapping_regions`` uses to mask TM/signal
    regions in Phase 3b, generalized to any set of native regions
    (glycosylated sequons -- see :func:`_overlaps_glyco_region` -- or blocks
    already selected from another class -- see
    :func:`_deduplicate_cross_class`).
    """
    if regions.empty:
        return False
    acc_regions = regions[regions["accession"] == row["accession"]]
    if acc_regions.empty:
        return False
    return bool(((acc_regions["start"] <= row["end"]) & (acc_regions["end"] >= row["start"])).any())


def _overlaps_glyco_region(row, glyco_regions: pd.DataFrame) -> bool:
    """Report whether ``row`` (with ``accession``/``start``/``end``) overlaps a glycosylated sequon.

    Applied at the level of the individual HTL/CTL candidate (see
    :func:`_overlaps_any_region` for the generic mechanism).
    """
    return _overlaps_any_region(row, glyco_regions)


def _deduplicate_cross_class(candidates: pd.DataFrame, already_selected: pd.DataFrame) -> pd.DataFrame:
    """Exclude from ``candidates`` any row that overlaps (same accession, same
    native ``start``-``end`` range) a block ALREADY selected from a
    higher-priority class in the assembly order (B-cell -> HTL -> CTL).

    This corrects a real limitation found during validation of the system: the
    earlier overlap deduplication (``_dedupe_by_core``) operated only WITHIN
    each class and never across classes -- one and the same stretch of the
    native antigen could appear duplicated in the final construct, once as a
    B-cell block and again nested inside an HTL or CTL window (observed in 9
    of the 17 structures of the validation panel, not only in the two cases
    documented originally). It is applied BEFORE the ``top_n`` cut (not after)
    so that, when a candidate is excluded for overlapping, the next best
    non-overlapping candidate takes its place instead of leaving the class
    with fewer than ``top_n`` blocks.

    Args:
        candidates: Candidates of the current class (HTL or CTL), before
            ``top_n`` is applied.
        already_selected: Blocks ALREADY selected from higher-priority classes
            (B-cell when filtering HTL; B-cell plus HTL when filtering CTL).
            Empty -- nothing is excluded.

    Returns:
        ``candidates`` without the rows that overlap ``already_selected``.
    """
    if candidates.empty or already_selected.empty:
        return candidates
    mask = ~candidates.apply(lambda r: _overlaps_any_region(r, already_selected), axis=1)
    return candidates[mask]


def _select_htl_candidates(
    htl_df: pd.DataFrame, glyco_regions: pd.DataFrame, top_n: int,
    conservation_map: Optional[Dict[str, float]] = None,
    exclude_overlapping: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Collapse by 'core_9aa' (best promiscuity/%Rank), annotate glycosylation/conservation (without excluding), top N.

    A glycan inside the 9 aa core that enters the MHC-II groove could in
    theory interfere with binding, but antibodies and T cells are described
    that recognize glycosylated epitopes specifically (the same reasoning as
    for B-cell, see the module docstring) -- nothing is discarded for this any
    longer, it is merely annotated in the ``glycosylated`` column for informed
    decisions. ``conservation_map`` (``sequence_f5`` -> ``conservation_pct``,
    from Phase 6b) is mapped the same way, and is absent if
    ``--conservation-panel`` was not passed. ``exclude_overlapping`` (B-cell
    blocks already selected) is applied BEFORE the ``top_n`` cut, see
    :func:`_deduplicate_cross_class`.
    """
    if htl_df.empty:
        return htl_df
    candidates = htl_df.copy()
    candidates["glycosylated"] = candidates.apply(lambda r: _overlaps_glyco_region(r, glyco_regions), axis=1)
    if conservation_map:
        candidates["conservation_pct"] = candidates["sequence_f5"].map(conservation_map)
    if exclude_overlapping is not None:
        candidates = _deduplicate_cross_class(candidates, exclude_overlapping)
    sort_columns = [("n_alleles_promiscuous", False), ("min_rank_el", True)]
    deduped = _dedupe_by_core(candidates, sort_columns)
    deduped = deduped.sort_values(by=[c for c, _ in sort_columns], ascending=[a for _, a in sort_columns])
    return deduped.head(top_n)


def _select_ctl_candidates(
    ctl_df: pd.DataFrame, glyco_regions: pd.DataFrame, top_n: int,
    conservation_map: Optional[Dict[str, float]] = None,
    exclude_overlapping: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Collapse by 'core_9aa', annotate glycosylation/conservation (without excluding), prioritize NetCleave/promiscuity/%Rank, top N.

    The same criterion as ``_select_htl_candidates`` (see that docstring):
    nothing is discarded for glycosylation any longer, only annotated; the
    same optional conservation mapping; the same ``exclude_overlapping``
    mechanism BEFORE the ``top_n`` cut (here, typically B-cell plus HTL blocks
    already selected).
    """
    if ctl_df.empty:
        return ctl_df
    candidates = ctl_df.copy()
    candidates["glycosylated"] = candidates.apply(lambda r: _overlaps_glyco_region(r, glyco_regions), axis=1)
    if conservation_map:
        candidates["conservation_pct"] = candidates["sequence_f5"].map(conservation_map)
    if exclude_overlapping is not None:
        candidates = _deduplicate_cross_class(candidates, exclude_overlapping)
    sort_columns = [("netcleave_c_term_match", False), ("n_alleles_promiscuous", False), ("min_rank_el", True)]
    deduped = _dedupe_by_core(candidates, sort_columns)
    deduped = deduped.sort_values(by=[c for c, _ in sort_columns], ascending=[a for _, a in sort_columns])
    return deduped.head(top_n)


def _score_note(row, fields: List[str]) -> str:
    parts = []
    for field in fields:
        value = getattr(row, field, None)
        # pd.isna() covers both float NaN (from 'trimmed_from_length' through
        # Series.where, say) and pd.NA (from 'flanked_from_length') -- the earlier
        # check (isinstance(value, float)) caught only the first.
        if value is not None and not pd.isna(value):
            parts.append(f"{field}={value}")
    return ", ".join(parts)


def assemble_construct(
    safe_df: pd.DataFrame,
    algpred_df: pd.DataFrame,
    stackgly_df: pd.DataFrame,
    htl_df: pd.DataFrame,
    ctl_df: pd.DataFrame,
    output_dir: Optional[Path] = None,
    input_stem: Optional[str] = None,
    top_n_per_class: int = None,
    bcell_max_length: Optional[int] = None,
    bcell_flank_threshold: Optional[int] = None,
    bcell_flank_padding: Optional[int] = None,
    adjuvant_sequence: Optional[str] = None,
    conservation_df: Optional[pd.DataFrame] = None,
    iedb_df: Optional[pd.DataFrame] = None,
    blast_db: str = Settings.BLAST_HUMAN_DB,
    identity_threshold: float = Settings.BLAST_IDENTITY_THRESHOLD,
) -> Tuple[str, pd.DataFrame]:
    """Select the top N candidates per class and assemble the final construct.

    Args:
        safe_df: Output of Phase 4 (``status == 'Safe'``).
        algpred_df: Output of Phase 4b (``predict_allergenicity``).
        stackgly_df: Output of Phase 4c (``predict_nglycosylation``).
        htl_df: Output of Phase 5 (``final_candidates.csv`` /
            ``build_traceback_report``).
        ctl_df: Output of Phase 5b (``final_candidates_mhc1.csv``, with the
            NetCleave annotation).
        output_dir: The ``outputs`` directory -- used ONLY to re-read Phase
            2's per-residue raw CSVs and trim B-cell candidates exceeding
            ``Settings.CONSTRUCT_BCELL_MAX_LENGTH`` (see
            ``_trim_long_bcell_candidates``). ``None`` disables the trim (for
            compatibility with callers and tests that do not need it).
        input_stem: Name of the input file without its extension, used to
            locate those same raw CSVs (``{input_stem}_{motor}_raw.csv``).
        top_n_per_class: Maximum number of epitopes per class (default
            ``Settings.CONSTRUCT_TOP_N_PER_CLASS``, 3).
        bcell_max_length: Maximum length of a B-cell candidate before it is
            trimmed to its best sub-window (default
            ``Settings.CONSTRUCT_BCELL_MAX_LENGTH``, 20). Without effect if
            ``output_dir``/``input_stem`` are ``None`` (trimming disabled).
        bcell_flank_threshold: Length below which a B-cell candidate is
            extended with native flanks (default
            ``Settings.CONSTRUCT_BCELL_FLANK_THRESHOLD``, 15).
            bcell_flank_padding: how many native aa to add on each side
            (default ``Settings.CONSTRUCT_BCELL_FLANK_PADDING``, 3). See
            ``_pad_short_bcell_candidates`` -- it rechecks the extended
            version with AlgPred2/StackGlyEmbed for real, this module's only
            exception to "no subprocess". Without effect if
            ``output_dir``/``input_stem`` are ``None``.
        adjuvant_sequence: Optional adjuvant sequence to prepend at the
            N-terminus (with the rigid EAAAK linker). ``None`` by default --
            see the module docstring, no adjuvant is chosen automatically.
        conservation_df: OPTIONAL output of Phase 6b
            (``conservation_engine``), with the columns
            ``sequence``/``conservation_pct``. ``None`` by default (the user
            did not pass ``--conservation-panel``) -- in that case nothing is
            annotated, the same behaviour as before this parameter existed.
            Like ``glycosylated`` it is purely informative (visible in
            ``source_score_note``) and does NOT influence the top-N selection:
            whether to use it as a ranking criterion is left to future work.
        iedb_df: Output of Phase 6c (``iedb_engine``, which always runs), with
            the columns ``sequence``/``epitope_sequence``/... It annotates
            ``documented_region`` (bool) ONLY on B-cell candidates -- IEDB
            here is specifically antibody assays, which do not apply to the
            HTL/CTL mechanism (see the docstring of ``iedb_engine``). Like
            ``conservation_pct``, purely informative.
        blast_db/identity_threshold: The same parameters as Phase 4, for the
            self-tolerance recheck of the B-cell candidate ALREADY
            trimmed/extended (``filter_self_tolerant``, applied AFTER
            ``bcell_max_length``/``bcell_flank_*`` inside
            ``_select_bcell_candidates``). Unlike those other parameters, this
            one CAN exclude a candidate from the top N (it is not
            informative): Phase 4 ran over the parent region, potentially much
            longer, so it does not cover the final sequence on its own.
            Without effect if ``output_dir``/``input_stem`` are ``None``.

    Returns:
        The tuple ``(construct_sequence, metadata_df)``: the assembled
        construct's sequence (a string), and a DataFrame with one row per
        SEGMENT (epitope or linker, in order) holding the columns ``block``,
        ``sequence``, ``start``/``end`` (1-indexed, the position in the final
        construct), ``source_accession``, ``source_start``, ``source_end``
        (``None`` for linker and adjuvant segments) and ``source_score_note``
        (a readable summary of the scores behind the selection, empty for
        linkers). Concatenating ``metadata_df['sequence']`` in order
        reconstructs ``construct_sequence`` exactly.

        If all three classes come out empty after selection, it returns
        ``("", empty DataFrame)`` -- there is no candidate with which to
        assemble anything.
    """
    top_n = top_n_per_class if top_n_per_class is not None else Settings.CONSTRUCT_TOP_N_PER_CLASS
    conservation_map = (
        dict(zip(conservation_df["sequence"], conservation_df["conservation_pct"]))
        if conservation_df is not None and not conservation_df.empty else None
    )
    iedb_matched_seqs = (
        set(iedb_df["sequence"]) if iedb_df is not None and not iedb_df.empty else None
    )

    glyco_regions = _glycosylated_regions(safe_df, stackgly_df)
    bcell_selected = _select_bcell_candidates(
        safe_df, algpred_df, stackgly_df, top_n, conservation_map, iedb_matched_seqs,
        output_dir=output_dir, input_stem=input_stem, max_length=bcell_max_length,
        flank_threshold=bcell_flank_threshold, flank_padding=bcell_flank_padding,
        blast_db=blast_db, identity_threshold=identity_threshold,
    )
    # Cross-class deduplication (see _deduplicate_cross_class): an HTL/CTL
    # candidate overlapping a block ALREADY selected from a higher-priority
    # class (B-cell -> HTL -> CTL) is excluded BEFORE the top_n cut, so that
    # the next best non-overlapping candidate takes its place.
    htl_selected = _select_htl_candidates(
        htl_df, glyco_regions, top_n, conservation_map, exclude_overlapping=bcell_selected,
    )
    bcell_and_htl = pd.concat([bcell_selected, htl_selected], ignore_index=True, sort=False)
    ctl_selected = _select_ctl_candidates(
        ctl_df, glyco_regions, top_n, conservation_map, exclude_overlapping=bcell_and_htl,
    )

    blocks: List[_Block] = []
    if not bcell_selected.empty:
        blocks.append(_Block(
            "B-cell", list(bcell_selected.itertuples(index=False)),
            Settings.CONSTRUCT_LINKER_BCELL, lambda r: r.sequence,
        ))
    if not htl_selected.empty:
        blocks.append(_Block(
            "HTL", list(htl_selected.itertuples(index=False)),
            Settings.CONSTRUCT_LINKER_HTL, lambda r: r.sequence_f5,
        ))
    if not ctl_selected.empty:
        blocks.append(_Block(
            "CTL", list(ctl_selected.itertuples(index=False)),
            Settings.CONSTRUCT_LINKER_CTL, lambda r: r.sequence_f5,
        ))

    if not blocks and not adjuvant_sequence:
        return "", pd.DataFrame(columns=[
            "block", "sequence", "start", "end", "source_accession",
            "source_start", "source_end", "source_score_note",
        ])

    segments = []
    cursor = 1

    def _add(block_label: str, sequence: str, source_row=None, score_note: str = "") -> None:
        nonlocal cursor
        start = cursor
        end = cursor + len(sequence) - 1
        segments.append(
            {
                "block": block_label,
                "sequence": sequence,
                "start": start,
                "end": end,
                "source_accession": getattr(source_row, "accession", None),
                "source_start": getattr(source_row, "start", None),
                "source_end": getattr(source_row, "end", None),
                "source_score_note": score_note,
            }
        )
        cursor = end + 1

    if adjuvant_sequence:
        _add("Adjuvante", adjuvant_sequence)
        _add("Linker", Settings.CONSTRUCT_LINKER_ADJUVANT)

    bcell_score_fields = [
        "bepipred_score", "epidope_score", "discotope_score", "scannet_score",
        "allergen", "glycosylated", "conservation_pct", "documented_region",
        "trimmed_from_length", "flanked_from_length", "conformational_coverage_pct",
    ]
    htl_ctl_score_fields = [
        "n_alleles_promiscuous", "n_alleles_evaluated", "population_coverage_pct",
        "min_rank_el", "glycosylated", "conservation_pct",
    ]

    for block_idx, block in enumerate(blocks):
        score_fields = bcell_score_fields if block.label == "B-cell" else htl_ctl_score_fields
        if block.label == "CTL":
            score_fields = score_fields + ["netcleave_c_term_match", "netcleave_c_term_score"]

        for i, row in enumerate(block.rows):
            _add(block.label, block.sequence_getter(row), row, _score_note(row, score_fields))
            if i < len(block.rows) - 1:
                _add(f"Linker (intra-{block.label})", block.intra_linker)
        if block_idx < len(blocks) - 1:
            _add("Linker (inter-block)", Settings.CONSTRUCT_LINKER_INTERBLOCK)

    construct_sequence = "".join(s["sequence"] for s in segments)
    metadata_df = pd.DataFrame(segments)
    return construct_sequence, metadata_df


def print_construct_breakdown(metadata_df: pd.DataFrame) -> None:
    """Print the construct broken down: Block/Start/End/Origin, one segment per row, in order.

    Analogous to the pipeline's other breakdown tables (see
    ``algpred_engine.print_allergenicity_report``): the console previously
    showed only the concatenated sequence of the whole construct, without
    showing which individual peptides and linkers it is made of or where each
    came from. Each segment's sequence is shown in colour by
    ``print_construct_colored`` (linkers in red) rather than repeated here as
    plain text -- this table is the traceability alone (position plus origin);
    the full detail (the score behind the selection, the position in the
    protein of origin) remains persisted in ``constructo_metadata.csv``.
    """
    if metadata_df.empty:
        return

    def _origin(r) -> str:
        return r.source_accession if pd.notna(r.source_accession) else "-"

    columns = [
        Column("Block", lambda r: r.block, 22, "<"),
        Column("Start", lambda r: str(r.start), 6, ">"),
        Column("End", lambda r: str(r.end), 6, ">"),
        # prefix="  ": "End" is right-aligned, and without this explicit
        # separator it would sit flush against "Origin" (the same case as
        # tmbed_engine.py/signalp_engine.py).
        Column("Origin", _origin, 0, "<", prefix="  "),
    ]
    print_fixed_width_table(metadata_df.itertuples(index=False), columns)


# Yellow and bold for the linkers inside the printed construct -- the SAME
# colour as the MHC core (netmhciipan_engine.py) and the sequon
# (stackglyembed_engine.py), so a single consistent highlighting scheme holds
# across the whole pipeline.
_LINKER_ANSI_START = "\033[1;33m"
_LINKER_ANSI_END = "\033[0m"


def print_construct_colored(metadata_df: pd.DataFrame) -> None:
    """Print the construct's full sequence with the linkers in yellow.

    This complements ``print_construct_breakdown`` (which gives start, end and
    origin per segment but not the sequence): here the whole construct is seen
    as it stands in the FASTA, with each linker stretch coloured so it can be
    told apart at a glance from the real epitope stretches. It is not a
    fixed-width table -- it is a single concatenated line, so
    ``table_format.Column``'s alignment problem does not arise (ANSI codes
    only matter for ``len()`` when column padding is involved).
    """
    if metadata_df.empty:
        return
    parts = [
        f"{_LINKER_ANSI_START}{row.sequence}{_LINKER_ANSI_END}" if row.block.startswith("Linker") else row.sequence
        for row in metadata_df.itertuples(index=False)
    ]
    print("".join(parts))


def print_multi_accession_warning(metadata_df: pd.DataFrame) -> None:
    """Warn if the construct was assembled from candidates of more than one accession.

    A simple check on the NUMBER of distinct accessions, without assessing
    sequence similarity between them -- it does not tell "related strains of
    the same pathogen" (different HIV strains, say, an expected and correct
    result) from "unrelated antigens" (mixing two different pathogens in one
    input FASTA). That is left to whoever reads the warning: review the
    'Origin' column of ``print_construct_breakdown`` to decide whether the
    result makes biological sense.
    """
    accessions = metadata_df["source_accession"].dropna().unique()
    if len(accessions) > 1:
        print(f"\n[WARNING] Construct built out of different accessions: {', '.join(sorted(accessions))}")
