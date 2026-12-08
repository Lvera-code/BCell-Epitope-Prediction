"""Shared helper for the fixed-width tables that the pipeline's various engines print
to the console (``blast_engine.print_blast_report``, ``consensus.print_union_table``,
``netmhciipan_engine.print_th_report``).

Before this module, each of those 3 places reimplemented the same pattern manually:
computing a column width, building the header with aligned f-strings, printing a
line of dashes of the same length as a separator, and applying the same widths again in
a row loop. This helper extracts that repeated mechanics without imposing a fixed column
format: each caller still decides which columns to show, their widths, alignment and
how each value is formatted (including special cases such as NaN), via a list of
``Column``.

It changes no visual result: the migration of the 3 existing uses was verified with
an exact diff against the output prior to the refactor.
"""

from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional

_Align = str  # "<" o ">"


@dataclass
class Column:
    """The specification of one column for ``print_fixed_width_table``.

    Attributes:
        header: Header text of this column.
        render: A function that receives a row (the namedtuple of
            ``df.itertuples()``) and returns the value ALREADY FORMATTED as a
            string (without padding), e.g. ``lambda r: f"{r.min_rank_el:.3f}"``.
            It may ignore the row and return a constant value (useful for
            literal columns, such as a "/" separator).
        width: Minimum width of the column. ``0`` disables padding (the column
            is printed at its natural length, useful for a final column
            without a limit).
        align: ``"<"`` (left) or ``">"`` (right), with the same meaning as
            Python's format specifier.
        prefix: Literal text printed immediately before this column (a
            double-space separator between groups of columns, for instance).
    """

    header: str
    render: Callable[[Any], str]
    width: int
    align: _Align = "<"
    prefix: str = ""

    def _cell(self, text: str) -> str:
        return f"{self.prefix}{text:{self.align}{self.width}}"


def print_fixed_width_table(
    rows: Iterable[Any],
    columns: List[Column],
    line_formatter: Optional[Callable[[str, Any], str]] = None,
    group_by: Optional[Callable[[Any], Any]] = None,
    repeat_header_every: Optional[int] = None,
) -> None:
    """Print ``rows`` as a fixed-width table: header, separator and rows.

    It handles neither the empty-table case nor the closing summary: each caller
    keeps its own "no results" message and its own summary line, since that text
    is specific to each phase.

    Args:
        rows: An iterable of rows (typically ``df.itertuples(index=False)``), passed
            verbatim to each ``Column.render``.
        columns: The column specification, in the order they are printed.
        line_formatter: Optional. When passed, it is applied to each row's
            ALREADY formatted line (with all padding applied) before printing
            it -- intended for injecting ANSI highlighting without breaking the
            alignment (ANSI codes take up no visible space in a terminal but DO
            count towards ``len()``, so inserting them BEFORE the padding
            throws the column out of alignment; see
            ``netmhciipan_engine.print_traceback_table`` for the case where
            this was confirmed empirically). It receives ``(line, row)`` and
            returns the final line to print; if the row applies no
            highlighting, it must return ``line`` unchanged.
        group_by: Optional. When passed, it is called with each row to obtain a
            grouping key (typically ``lambda r: r.accession``) -- each time the
            key changes with respect to the previous row, a separator line is
            printed BEFORE that row (never before the first). Intended for
            multi-record FASTA: so that each protein reads as a block of its
            own rather than one continuous list (the same pattern
            ``netmhciipan_engine.print_traceback_table`` already applied by
            hand before this parameter existed). Without this argument (the
            default), the behaviour is unchanged.
        repeat_header_every: Optional. When passed, the header and separator
            are reprinted every N data rows in addition to the initial one --
            intended for tables that can grow to hundreds of rows (Phase 6
            crossing hundreds of candidates against hundreds of reference
            epitopes, say, see
            ``lanl_catnap_engine.print_bnab_crossref_report``), where with the
            header outside the terminal's scrollback there is no longer any way
            to tell what each column represents. Without this argument (the
            default), the behaviour is unchanged.
    """
    header_line = "".join(col._cell(col.header) for col in columns)
    separator = "-" * len(header_line)

    def _print_header() -> None:
        print(header_line)
        print(separator)

    _print_header()
    prev_key = None
    is_first = True
    n_printed = 0
    for row in rows:
        if group_by is not None:
            key = group_by(row)
            if not is_first and key != prev_key:
                print(separator)
            prev_key = key
        if repeat_header_every and n_printed > 0 and n_printed % repeat_header_every == 0:
            print()
            _print_header()
        is_first = False
        line = "".join(col._cell(col.render(row)) for col in columns)
        print(line_formatter(line, row) if line_formatter else line)
        n_printed += 1
