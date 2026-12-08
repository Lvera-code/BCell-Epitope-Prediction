"""Cross-reference of candidates against known bnAb epitopes (LANL Immunology DB + CATNAP), 100% local.

bNAber (the original reference source for this cross-reference) is no longer
available: the domain is parked/hijacked, confirmed via the Wayback Machine from before
May 2025. It is replaced by data already downloaded into ``reference_db/``:

- ``reference_db/lanl_immunology/ab_all.csv``: the LANL HIV Molecular Immunology
  Database, 1790+ antibody records (the same origin that fed
  bNAber). This is the engine's PRIMARY source: its ``Epitope`` column carries the
  linear sequence of the epitope when it is known (771 of 3799 records;
  the rest are conformational epitopes without a reportable linear sequence
  and are skipped without attempting to guess one).
- ``reference_db/catnap/`` (CATNAP): neutralization (IC50/IC80),
  sequences and germlines. Only ``abs_2026-07-01.txt`` is used here, to
  append neutralization potency/breadth (``Mean panel IC50``, the number
  of viruses in the panel) when the antibody name of a match in
  ``ab_all.csv`` coincides (best effort by exact normalized name, without
  fuzzy matching: a silent miss is preferable to a potency attributed
  to the wrong antibody).

This engine does NOT perform structural alignment or HXB2 coordinate mapping:
it compares the candidates' linear sequences directly against those
of ``ab_all.csv`` by substring overlap. It is deliberately simple
(no network, no new dependencies, over already downloaded local CSVs
with pure pandas) at the cost of not capturing conformational
epitopes (out of scope: they would require 3D structure, not sequence
alone).
"""

import csv
import re
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import pandas as pd

from src.utils.logger_config import setup_logger
from src.utils.table_format import Column, print_fixed_width_table

logger = setup_logger(__name__)

_OUTPUT_COLUMNS = [
    "sequence", "antibody_name", "epitope_sequence", "match_length", "epitope_name",
    "hxb2_location", "neutralizing", "antibody_type", "subtype", "binding_region",
    "catnap_mean_ic50", "catnap_n_viruses",
]

_AA_ONLY = re.compile(r"[A-Zx]+")

# LANL leaves raw HTML markup in free text (antibody_name
# "m66.6 Y100c<sub>HC</sub>S-F100d<sub>HC</sub>S", heavy/light chain Kabat
# notation, for instance): confirmed in 445 rows of ab_all.csv. Only the tag
# is stripped (<sub>/</sub>/<sup> and so on), never the text it wraps (which
# usually holds real information, such as "HC"), so that nothing is lost and
# no visual rubbish is left in the console.
_HTML_TAG = re.compile(r"<[^>]+>")

# Below this, a substring overlap is statistical noise (it appears by chance
# in any protein): see the real distribution of epitope lengths in ab_all.csv
# (min 3, median 12, max 47) -- for epitopes ALREADY SHORTER than this
# threshold, the complete match is required all the same (not a laxer
# threshold), never one shorter than the reference epitope itself.
_DEFAULT_MIN_OVERLAP = 6


def _load_bnab_epitopes(lanl_ab_all_path: Path) -> pd.DataFrame:
    """Parse ``ab_all.csv`` and keep only records with a linear epitope (a single-chain AA sequence)."""
    with lanl_ab_all_path.open(encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)

    idx = {name: i for i, name in enumerate(header)}
    required = ["Antibody name (alias)", "Epitope", "Epitope name", "HXB2 protein location",
                "Neutralizing", "Antibody type", "Binding region", "Subtype"]
    missing = [c for c in required if c not in idx]
    if missing:
        raise ValueError(f"'{lanl_ab_all_path}' does not have the expected columns: missing {missing}.")

    records = []
    for row in rows:
        epitope = row[idx["Epitope"]].strip()
        if not epitope or not _AA_ONLY.fullmatch(epitope):
            continue  # a conformational epitope, with composite notation ('A + B'), or empty -- out of scope
        records.append(
            {
                "antibody_name": row[idx["Antibody name (alias)"]].strip(),
                "epitope_sequence": epitope.upper(),
                "epitope_name": row[idx["Epitope name"]].strip(),
                "hxb2_location": row[idx["HXB2 protein location"]].strip(),
                "neutralizing": row[idx["Neutralizing"]].strip(),
                "antibody_type": row[idx["Antibody type"]].strip(),
                "binding_region": row[idx["Binding region"]].strip(),
                "subtype": row[idx["Subtype"]].strip(),
            }
        )
    return pd.DataFrame.from_records(records)


def _load_catnap_potency(catnap_abs_path: Path) -> pd.DataFrame:
    """Parse ``abs_2026-07-01.txt`` (CATNAP) to attach neutralization potency and breadth per antibody."""
    raw = pd.read_csv(catnap_abs_path, sep="\t", dtype=str)
    required = ["Name", "Mean panel IC50", "# of viruses tested"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"'{catnap_abs_path}' does not have the expected columns: missing {missing}.")

    result = raw[required].copy()
    result.columns = ["antibody_name_norm", "catnap_mean_ic50", "catnap_n_viruses"]
    result["antibody_name_norm"] = result["antibody_name_norm"].str.strip().str.upper()
    result["catnap_mean_ic50"] = pd.to_numeric(result["catnap_mean_ic50"], errors="coerce")
    result["catnap_n_viruses"] = pd.to_numeric(result["catnap_n_viruses"], errors="coerce")
    return result.drop_duplicates(subset="antibody_name_norm", keep="first")


def _longest_common_substring_len(a: str, b: str) -> int:
    """Length of the longest common substring of ``a`` and ``b`` (DP, O(len(a)*len(b)); both strings are short here)."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for i in range(1, len(a) + 1):
        curr = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
                best = max(best, curr[j])
        prev = curr
    return best


def query_bnab_crossref(
    sequences: List[str],
    lanl_ab_all_path: Path,
    catnap_abs_path: Optional[Path] = None,
    min_overlap: int = _DEFAULT_MIN_OVERLAP,
) -> pd.DataFrame:
    """Cross-reference ``sequences`` against known bnAb linear epitopes (LANL Immunology DB).

    Args:
        sequences: Candidate peptides/sequences to evaluate. Empty -> empty DataFrame.
        lanl_ab_all_path: Path to ``reference_db/lanl_immunology/ab_all.csv``.
        catnap_abs_path: Path to ``reference_db/catnap/abs_YYYY-MM-DD.txt`` (optional). If
            omitted, ``catnap_mean_ic50``/``catnap_n_viruses`` stay NA for every match.
        min_overlap: Minimum substring overlap length for a match to be reported. For
            reference epitopes SHORTER than this threshold, a complete match of the whole
            epitope is required (never a threshold laxer than the epitope itself).

    Returns:
        A DataFrame with one row per (candidate, reference epitope) pair that overlaps
        enough (see ``min_overlap``), holding the columns ``_OUTPUT_COLUMNS``. Empty if
        there is no match at all or ``sequences`` is empty.
    """
    if not sequences:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    bnab_df = _load_bnab_epitopes(lanl_ab_all_path)
    if bnab_df.empty:
        logger.warning("'%s' contributed no usable linear epitope.", lanl_ab_all_path)
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    potency_df = _load_catnap_potency(catnap_abs_path) if catnap_abs_path is not None else None

    rows = []
    for seq in sequences:
        seq_upper = seq.upper()
        for ref in bnab_df.itertuples(index=False):
            required_overlap = min(min_overlap, len(ref.epitope_sequence))
            match_len = _longest_common_substring_len(seq_upper, ref.epitope_sequence)
            if match_len < required_overlap:
                continue

            record = {
                "sequence": seq,
                "antibody_name": ref.antibody_name,
                "epitope_sequence": ref.epitope_sequence,
                "match_length": match_len,
                "epitope_name": ref.epitope_name,
                "hxb2_location": ref.hxb2_location,
                "neutralizing": ref.neutralizing,
                "antibody_type": ref.antibody_type,
                "subtype": ref.subtype,
                "binding_region": ref.binding_region,
                "catnap_mean_ic50": pd.NA,
                "catnap_n_viruses": pd.NA,
            }
            if potency_df is not None:
                hit = potency_df[potency_df["antibody_name_norm"] == ref.antibody_name.strip().upper()]
                if not hit.empty:
                    record["catnap_mean_ic50"] = hit.iloc[0]["catnap_mean_ic50"]
                    record["catnap_n_viruses"] = hit.iloc[0]["catnap_n_viruses"]
            rows.append(record)

    return pd.DataFrame(rows, columns=_OUTPUT_COLUMNS) if rows else pd.DataFrame(columns=_OUTPUT_COLUMNS)


_MAX_CONSOLE_ROWS = 30

# The same yellow and bold as the MHC core, the sequon and the construct's
# linkers -- a single consistent highlighting scheme across the whole pipeline.
_MATCH_ANSI_START = "\033[1;33m"
_MATCH_ANSI_END = "\033[0m"


def _find_match_span(sequence: str, epitope_sequence: str, match_length: int) -> Optional[Tuple[int, int]]:
    """Locate inside ``sequence`` the first stretch of ``match_length`` aa that also appears in ``epitope_sequence``.

    ``query_bnab_crossref`` persists only the LENGTH of the match
    (``match_length``, through ``_longest_common_substring_len``) and not its
    position -- to highlight it, it has to be located again. With
    ``match_length`` already confirmed by that function, it is enough to try
    each window of that length inside ``sequence`` and see which also appears
    in ``epitope_sequence`` (there is no need to repeat the full dynamic
    programming).
    """
    if match_length <= 0 or match_length > len(sequence):
        return None
    for start in range(len(sequence) - match_length + 1):
        if sequence[start:start + match_length] in epitope_sequence:
            return start, start + match_length
    return None


_SEQ_WRAP = 40


def _wrap_sequence(sequence: str, wrap: int) -> List[Tuple[int, str]]:
    """Cut ``sequence`` into stretches of at most ``wrap`` characters: ``[(absolute_offset, stretch), ...]``.

    This is the mechanism for "wrapping the Sequence downwards": instead of
    the column stretching as wide as the longest peptide (up to 76+ aa in real
    HIV runs, pushing the other columns off the right of the screen), each row
    occupies several LINES with a fixed-width stretch, and the other columns
    are printed only once, on that row's first line.
    """
    if not sequence:
        return [(0, "")]
    return [(i, sequence[i:i + wrap]) for i in range(0, len(sequence), wrap)]


def _highlight_chunk(padded_cell: str, chunk_offset: int, chunk_len: int, span: Optional[Tuple[int, int]]) -> str:
    """Inject yellow into ``padded_cell`` (a Sequence stretch ALREADY padded to a fixed width).

    As in ``netmhciipan_engine.print_traceback_table``: the colour is injected
    AFTER the plain text has been padded, never before -- ANSI codes count
    towards ``len()`` even though they take up no visible space, so colouring
    before applying the fixed width throws the column out of alignment.
    """
    if span is None:
        return padded_cell
    local_start = max(span[0], chunk_offset) - chunk_offset
    local_end = min(span[1], chunk_offset + chunk_len) - chunk_offset
    if local_start >= local_end:
        return padded_cell
    return f"{padded_cell[:local_start]}{_MATCH_ANSI_START}{padded_cell[local_start:local_end]}{_MATCH_ANSI_END}{padded_cell[local_end:]}"


def _truncate(text: str, max_len: int) -> str:
    """Cut ``text`` to ``max_len`` characters (ending in '...') -- a last-resort safety
    net for the handful of values that not even ``_short_name``/``_short_domain`` manage
    to shorten enough (see ``_display``), never the main mechanism."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def _short_name(value: str) -> str:
    """Keep the part of ``antibody_name`` BEFORE the first ' (' (aliases and variants in
    parentheses, e.g. ``'1F10 (VHH 1F10, H2, VHH H2)'`` -> ``'1F10'``) -- it never cuts a
    word in half, and the full name remains in the CSV."""
    return value.split(" (", 1)[0].strip()


def _short_domain(value: str) -> str:
    """Reduce ``binding_region`` to the domain (``'gp120'``/``'gp41'``) alone, unless the
    sub-region is short and specific (``'V2'``/``'V3'``/``'MPER'``, at most four characters,
    without '/') -- there it is kept whole (``'gp120 V3'``). For anything else (lists with
    '/', 'constant regions', 'other/undefined', compositions of several regions) the rest is
    dropped and only the domain is left -- never a word cut in half, and never a '...'."""
    tokens = value.split()
    if not tokens:
        return value
    if len(tokens) == 2 and len(tokens[1]) <= 4 and "/" not in tokens[1]:
        return value
    return tokens[0]


def _display(value, max_len: Optional[int] = None, shorten: Optional[Callable[[str], str]] = None) -> str:
    """Format a LANL text field for the console: '-' if it is NaN OR an empty string.

    ``_load_bnab_epitopes`` leaves these fields as an empty string (``''``)
    for 'no data' (never ``NaN``, see its docstring) -- they only become
    ``NaN`` if the report is saved to CSV and read back with
    ``pd.read_csv``, where pandas does convert empty fields to ``NaN``. A
    check that looks only at ``pd.notna`` lets the empty string through as it
    is (a blank cell instead of '-'), so both cases have to be covered.

    Args:
        shorten: An optional SEMANTIC reduction
            (``_short_name``/``_short_domain``) applied BEFORE any truncation
            by characters -- the aim is for the short version to remain a
            complete, legible word or code, never a 'gp41 NHR/CH...' cut in
            half. ``max_len`` still acts as a last-resort safety net after
            ``shorten``, for the handful of values that do not fit even then.
    """
    if pd.isna(value) or value == "":
        return "-"
    value = _HTML_TAG.sub("", value)
    text = shorten(value) if shorten else value
    return _truncate(text, max_len) if max_len else text


def _antibody_type_label(antibody_type) -> str:
    """Simplify ``antibody_type`` to 'mono'/'poly' for the compact console column (the CSV keeps the original value)."""
    if pd.isna(antibody_type):
        return "-"
    normalized = str(antibody_type).lower()
    if "monoclonal" in normalized:
        return "mono"
    if normalized == "polyclonal":
        return "poly"
    return "-"


def print_bnab_crossref_report(report_df: pd.DataFrame, csv_path: Optional[Path] = None) -> None:
    """Print the detail of the bnAb cross-reference: analogous to ``algpred_engine.print_allergenicity_report``.

    It truncates the console to ``_MAX_CONSOLE_ROWS`` rows: one candidate
    peptide can match against tens or hundreds of reference antibodies
    (444/440 real matches in HIV-1 clade B/C runs), and dumping all of that to
    the terminal pushes the result of EARLIER phases out of the scrollback --
    repeating the header is not enough (that helps in reading this particular
    table, but does not keep other tables further up from being lost). The
    persisted CSV (``<input_stem>_bnab_crossref.csv``) always holds 100% of
    the matches AND every column (including
    ``epitope_sequence``/``epitope_name``/``hxb2_location``, which are not
    printed to the console), so no information is ever lost; the console
    merely stops being flooded.

    The rows displayed are prioritized (it is not simply "the first N" in the
    order they came out of ``query_bnab_crossref``): confirmed neutralizing
    antibodies first, then by greater overlap length -- these are the
    biologically most relevant matches, the ones worth seeing if truncation is
    needed.

    ``Sequence`` is wrapped DOWNWARDS rather than stretching the table
    sideways (see ``_wrap_sequence``): a candidate HIV Env peptide can be 70+
    aa long, and a single column that wide pushes the other columns off the
    right of the screen -- the aim is to be able to read the row from left to
    right without overlap. The stretch matching the bnAb epitope is
    highlighted in yellow (it may fall in any of the stretches of a given
    row, see ``_highlight_chunk``). For the same reason of space, the
    ``Epitopo`` column (the full ``epitope_sequence``) is not printed to the
    console -- it is used internally only to locate the stretch to highlight,
    and remains complete in the CSV.

    ``Ab``/``Domain`` (the CSV's ``antibody_name``/``binding_region``) are
    shortened SEMANTICALLY rather than by character count -- a word is never
    left cut in half with a dangling '...':

    * ``Ab`` (``_short_name``): only the part before the first ' ' -- e.g.
      ``'1F10 (VHH 1F10, H2, VHH H2)'`` -> ``'1F10'`` (there are real
      ``antibody_name`` values of up to 193 characters, compound aliases in
      parentheses, against a real median of about 5-8).
    * ``Domain`` (``_short_domain``): only the domain
      (``'gp120'``/``'gp41'``), unless the sub-region is short and specific
      (``'V2'``/``'V3'``/``'MPER'``) -- there it is kept whole (``'gp120
      V3'``). For anything else (``'gp41 cluster I/II/III'``, ``'gp120
      other/undefined'``, compositions with '/') the rest is dropped.

    ``_AB_MAX``/``_DOMAIN_MAX``/``_SUBTYPE_MAX`` (see ``_display``) are a
    last-resort safety net by characters rather than the main mechanism --
    with the semantic shortening already applied they rarely fire. The CSV
    always holds the complete value, never shortened. ``Type`` simplifies
    ``antibody_type`` to 'mono'/'poly' (see ``_antibody_type_label``).

    Args:
        report_df: Output of ``query_bnab_crossref``.
        csv_path: Path of the persisted CSV holding the complete report, so it
            can be referenced in the truncation notice. If omitted, the notice
            names no specific file.
    """
    if report_df.empty:
        print("No peptide matches a known bnAb linear epitope (expected if the input is not HIV Env).")
        return

    _DOMAIN_MAX = 14
    _SUBTYPE_MAX = 10
    _AB_MAX = 16

    ab_width = max(6, report_df["antibody_name"].apply(lambda v: len(_display(v, _AB_MAX, _short_name))).max() + 2)
    domain_width = max(
        9, report_df["binding_region"].apply(lambda v: len(_display(v, _DOMAIN_MAX, _short_domain))).max() + 2
    )
    subtype_width = max(9, report_df["subtype"].apply(lambda v: len(_display(v, _SUBTYPE_MAX))).max() + 2)

    seq_col = Column("Sequence", lambda r: r.sequence, _SEQ_WRAP, "<")
    rest_columns = [
        # prefix="  ": a Sequence stretch of EXACTLY _SEQ_WRAP characters
        # leaves no padding at all (Column.width is a minimum, see
        # table_format.py), so without this explicit separator the sequence's
        # last character sits flush against the antibody's name (e.g.
        # "...TSEIYTLIm66.6").
        Column("Ab", lambda r: _display(r.antibody_name, _AB_MAX, _short_name), ab_width, "<", prefix="  "),
        Column("Neutr", lambda r: _display(r.neutralizing), 8, ">"),
        Column("Subtype", lambda r: _display(r.subtype, _SUBTYPE_MAX), subtype_width, ">"),
        # prefix="  ": "Subtype" is right-aligned, and without this explicit
        # separator it sits flush against "Domain" (the same case as tmbed_engine.py).
        Column("Domain", lambda r: _display(r.binding_region, _DOMAIN_MAX, _short_domain), domain_width, "<", prefix="  "),
        Column("Type", lambda r: _antibody_type_label(r.antibody_type), 5, "<"),
        Column("IC50", lambda r: f"{r.catnap_mean_ic50:.3f}" if pd.notna(r.catnap_mean_ic50) else "-", 7, ">"),
        Column("Nvir", lambda r: str(int(r.catnap_n_viruses)) if pd.notna(r.catnap_n_viruses) else "-", 5, ">"),
    ]

    header_line = "".join(c._cell(c.header) for c in [seq_col] + rest_columns)
    separator = "-" * len(header_line)
    blank_rest = "".join(c._cell("") for c in rest_columns)

    def _print_header() -> None:
        print(header_line)
        print(separator)

    n_total = len(report_df)
    if n_total > _MAX_CONSOLE_ROWS:
        priority = (report_df["neutralizing"] == "yes").astype(int)
        display_df = (
            report_df.assign(_priority=priority)
            .sort_values(["_priority", "match_length"], ascending=[False, False])
            .drop(columns="_priority")
            .head(_MAX_CONSOLE_ROWS)
        )
    else:
        display_df = report_df

    _print_header()
    for i, row in enumerate(display_df.itertuples(index=False)):
        if i > 0 and i % 30 == 0:
            print()
            _print_header()

        span = _find_match_span(row.sequence, row.epitope_sequence, int(row.match_length))
        chunks = _wrap_sequence(row.sequence, _SEQ_WRAP)
        rest_line = "".join(c._cell(c.render(row)) for c in rest_columns)

        offset, chunk = chunks[0]
        first_cell = _highlight_chunk(seq_col._cell(chunk), offset, len(chunk), span)
        print(f"{first_cell}{rest_line}")
        for offset, chunk in chunks[1:]:
            cell = _highlight_chunk(seq_col._cell(chunk), offset, len(chunk), span)
            print(f"{cell}{blank_rest}")

    if n_total > _MAX_CONSOLE_ROWS:
        remaining = n_total - _MAX_CONSOLE_ROWS
        where = f" -- see '{csv_path}' for the full detail" if csv_path is not None else ""
        print(f"\n[+{remaining} more match(es), not shown in the console{where}]")

    n_candidates = report_df["sequence"].nunique()
    n_neutralizing = report_df[report_df["neutralizing"] == "yes"]["sequence"].nunique()
    print(f"\nPhase 6 summary: {n_candidates} peptide(s) match >=1 known bnAb epitope "
          f"({n_neutralizing} of them with >=1 confirmed neutralizing antibody).")
