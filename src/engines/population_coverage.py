"""REAL population coverage of HTL/CTL candidates, weighted by allele frequency.

Rationale: ``n_alleles_promiscuous`` (Phase 5/5b) counts how many alleles of the
reference panel classify SB/WB for a candidate, treating each allele equally.
But the real frequencies of HLA alleles vary enormously between each other:
3 globally very common alleles is not the same as 3 rare alleles. The first
candidate would protect a much larger fraction of the real population than the
second, even though both have ``n_alleles_promiscuous == 3``. This module
computes that real fraction using the same methodology as the IEDB
Population Coverage tool (Bui HH, Sidney J, Dinh K, Southwood S, Newman
MJ, Sette A. "Predicting population coverage of T-cell epitope-based
diagnostics and vaccines." BMC Bioinformatics. 2006).

Formula (it assumes Hardy-Weinberg equilibrium, standard Mendelian inheritance):
for a given locus (e.g. HLA-A) and a SUBSET of its alleles (those that a
specific candidate hits SB/WB), the "phenotypic frequency" -the probability
that an individual carries AT LEAST ONE of those alleles at that locus- is:

    phenotypic_frequency = 1 - (1 - sum(frequencies of those alleles)) ** 2

(the binomial formula for "at least one of two independent alleles,
inherited one from each parent, falls in the subset"). Combining several
loci (e.g. HLA-A + HLA-B + HLA-C for MHC-I; DR + DQ + DP for MHC-II),
assuming independence BETWEEN loci (the standard simplification of IEDB's
basic calculation, it does not correct for linkage disequilibrium between genes of
different loci):

    population_coverage = 1 - product(1 - phenotypic_frequency_locus)

Source of allele frequencies: ``reference_db/allele_frequencies/world_pooled_afnd.csv``,
derived from the Allele Frequency Net Database (allelefrequencies.net) via the
MIT-licensed mirror github.com/slowkow/allelefrequencies. For each allele of ``NETMHCPAN_REFERENCE_PANEL``/
``IEDB_REFERENCE_PANEL``, the frequency is the sample-size-weighted average
(``n``) across ALL studies/populations available in AFND
for that allele, a pooled worldwide average, NOT stratified by region/
ethnicity (unlike IEDB's own tool, which does allow choosing a specific
population). Documented as a deliberate simplification, not an
attempt to replicate IEDB's methodology exactly.

2 known gaps in the data, documented in the CSV (the ``method`` column):
* DRB3_0101/DRB3_0202/DRB4_0101/DRB5_0101: no data in AFND (secondary DR
  genes, linked to specific DRB1 haplotypes, reported with far
  less consistency between population studies than the primary genes).
  ``frequency`` is left empty for these 4 alleles. They are EXCLUDED from the calculation
  (frequency 0 is not assumed, which would underestimate the real coverage).
* The panel's DQ/DP alleles are alpha-beta combos (e.g. 'HLA-DQA10501-DQB10201'):
  AFND reports DQA1/DQB1 (or DPA1/DPB1) frequencies SEPARATELY, not those of the
  joint heterodimer. The combo frequency is approximated as the
  PRODUCT of the 2 gene frequencies (an independence assumption; in
  practice DQA1 and DQB1 are in real linkage disequilibrium, so
  this is an approximation, not a directly measured value).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.config.settings import Settings


def phenotypic_frequency(allele_frequencies: List[float]) -> float:
    """P(an individual carries AT LEAST ONE of these alleles at a locus), Hardy-Weinberg.

    ``allele_frequencies``: the frequencies (0-1) of the subset's alleles
    WITHIN one locus. The sum may exceed 1 if the subset is large relative to
    the whole locus; it is clipped to 1 before the formula is applied (a sum
    above 1 can only come from rounding or overlap in the source data, never
    from a real probability above 1).
    """
    total = min(sum(allele_frequencies), 1.0)
    return 1 - (1 - total) ** 2


def combined_population_coverage(phenotypic_frequencies_by_locus: List[float]) -> float:
    """Population coverage combining several loci, assuming independence between them."""
    coverage = 1.0
    for pf in phenotypic_frequencies_by_locus:
        coverage *= (1 - pf)
    return 1 - coverage


def load_allele_frequencies(path: str = None) -> pd.DataFrame:
    """Load the frequency table (``panel_allele``/``locus``/``frequency``).

    Args:
        path: Path to the CSV (``Settings.ALLELE_FREQUENCY_PATH`` by default).
            Rows with an empty ``frequency`` (known data gaps, see the module
            docstring) are kept as ``NaN`` --
            ``population_coverage_for_alleles`` excludes them explicitly
            rather than treating them as 0.

    Returns:
        A DataFrame indexed by ``panel_allele``, with the columns
        ``locus``/``frequency``. Empty if ``path`` does not exist or is empty
        (population coverage is then disabled, which is not an error).
    """
    resolved = path or Settings.ALLELE_FREQUENCY_PATH
    if not resolved or not Path(resolved).is_file():
        return pd.DataFrame(columns=["locus", "frequency"]).rename_axis("panel_allele")
    table = pd.read_csv(resolved)
    return table.set_index("panel_allele")[["locus", "frequency"]]


def population_coverage_for_alleles(
    alleles: List[str], freq_table: pd.DataFrame
) -> Tuple[Optional[float], List[str]]:
    """A candidate's population coverage, given the subset of alleles it hits as SB/WB.

    Args:
        alleles: The panel's alleles this candidate classified as SB/WB
            (``'promiscuous_alleles'``, see
            ``netmhciipan_engine``/``netmhcpan_engine``).
        freq_table: Output of ``load_allele_frequencies``.

    Returns:
        The tuple ``(coverage_pct, excluded_alleles)``: ``coverage_pct`` in
        [0,100], or ``None`` if NONE of the alleles has a known frequency
        (there is then no basis on which to compute anything).
        ``excluded_alleles`` is the list of ``alleles`` without a frequency in
        ``freq_table`` (known data gaps, see the module docstring) -- they are
        excluded from the computation rather than assumed to have frequency 0
        (which would underestimate the real coverage).
    """
    if not alleles or freq_table.empty:
        return None, list(alleles)

    known = freq_table.reindex(alleles).dropna(subset=["frequency"])
    excluded = [a for a in alleles if a not in known.index]
    if known.empty:
        return None, excluded

    phenotypic_by_locus = [
        phenotypic_frequency(group["frequency"].tolist())
        for _, group in known.groupby("locus")
    ]
    coverage = combined_population_coverage(phenotypic_by_locus)
    return round(coverage * 100, 2), excluded


def annotate_population_coverage(
    df: pd.DataFrame, promiscuous_alleles_col: str = "promiscuous_alleles", freq_table: pd.DataFrame = None,
) -> pd.DataFrame:
    """Annotate ``df`` with ``population_coverage_pct`` per row, from ``promiscuous_alleles_col``.

    Purely informative (it filters nothing and changes neither the order nor
    the selection of candidates) -- the same criterion as
    ``conservation_pct``/``documented_region`` in Phases 6b/6c. If
    ``freq_table`` is empty (``Settings.ALLELE_FREQUENCY_PATH`` unconfigured
    or the file absent), ``population_coverage_pct`` stays ``NaN`` in every
    row -- the pipeline carries on working exactly as it did before this
    module existed.
    """
    result = df.copy()
    if result.empty:
        result["population_coverage_pct"] = pd.Series(dtype=float)
        return result

    table = freq_table if freq_table is not None else load_allele_frequencies()
    if table.empty:
        result["population_coverage_pct"] = pd.NA
        return result

    coverages = []
    for alleles_str in result[promiscuous_alleles_col]:
        alleles = [a for a in str(alleles_str).split(",") if a]
        coverage, _excluded = population_coverage_for_alleles(alleles, table)
        coverages.append(coverage)
    result["population_coverage_pct"] = coverages
    return result
