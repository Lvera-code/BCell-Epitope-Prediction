"""Phase 1: raw FASTA sanitation.

Its exclusive responsibility: to read a FASTA exactly as it arrives from the user, split it
into records (header, sequence) and produce a sanitized version (upper case,
without internal line breaks) that is safe to send to BepiPred (Phase 2),
to BLASTp (Phase 4) and to the immunogenicity engines (Phase 5). Discarding
a genuinely empty individual record is recoverable (see
``InvalidSequenceError``); a FASTA without any '>', a record with non-canonical
residues, or two records with the same accession are fatal errors (see
``FastaFormatError``).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from src.utils.exceptions import FastaFormatError, InvalidSequenceError
from src.utils.logger_config import setup_logger

logger = setup_logger(__name__)

# Canonical alphabet of the 20 standard amino acids. Any other character
# (IUPAC ambiguities such as X/B/Z/J/U/O, gaps '-', stops '*', digits and so
# on) is rejected during sanitization rather than removed or substituted (see
# `sanitize_sequence`).
CANONICAL_AMINOACIDS = set("ACDEFGHIKLMNPQRSTVWY")


@dataclass
class FastaRecord:
    """A FASTA record already sanitized, ready for the following phases."""

    header: str
    accession: str
    sequence: str


def parse_fasta(path: Path) -> List[Tuple[str, str]]:
    """Split a raw FASTA file into ``(header, raw_sequence)`` pairs.

    Args:
        path: Path to the input FASTA file.

    Returns:
        A list of ``(header_without_'>', sequence_without_line_breaks)``
        tuples, in the same order they appear in the file.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        FastaFormatError: If the file holds no valid record (it does not start
            with '>' or it is empty). This is a fatal error.
    """
    if not path.is_file():
        raise FileNotFoundError(f"The input FASTA file was not found: {path}")

    raw_text = path.read_text(encoding="utf-8", errors="replace")
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    if not lines or not lines[0].startswith(">"):
        raise FastaFormatError(
            f"'{path.name}' does not meet the minimum FASTA syntax (it must start with '>')."
        )

    records: List[Tuple[str, str]] = []
    header: str = ""
    seq_chunks: List[str] = []

    for line in lines:
        if line.startswith(">"):
            if header:
                records.append((header, "".join(seq_chunks)))
            header = line[1:].strip()
            seq_chunks = []
        else:
            seq_chunks.append(line)

    if header:
        records.append((header, "".join(seq_chunks)))

    if not records:
        raise FastaFormatError(f"'{path.name}' holds no valid FASTA record.")

    return records


def sanitize_sequence(raw_sequence: str) -> Tuple[str, List[str]]:
    """Normalize to uppercase and detect (without correcting) non-canonical residues.

    It deliberately does NOT remove or substitute non-canonical characters
    (IUPAC ambiguities such as X/B/Z/J, selenocysteine U, pyrrolysine O, gaps
    '-', stops '*', digits and so on): deleting them shifts the position
    numbering and fuses residues that are not neighbours in the real protein,
    which can fabricate a chimeric "epitope" at the seam (a real case:
    GPX1_HUMAN, a selenoprotein with 'U' in its canonical UniProt sequence --
    removing the 'U' fuses the two neighbouring fragments, and that fabricated
    seam can be flagged as an epitope). Substituting them with a marker is not
    viable either: BepiPred-3.0 rejects outright (exit code 1) any character
    outside the 20 standard amino acids, 'X' included. The only robust option
    is to reject the record entirely (see :func:`load_and_sanitize`) and let
    the researcher decide how to resolve that residue before running the
    pipeline.

    Args:
        raw_sequence: The unprocessed amino acid sequence.

    Returns:
        The tuple ``(uppercase_sequence, non_canonical_characters_found)``,
        with the list of invalid characters in order of appearance (empty if
        the sequence is 100% canonical).
    """
    upper = raw_sequence.upper()
    invalid_chars = [c for c in upper if c not in CANONICAL_AMINOACIDS]
    return upper, invalid_chars


def is_bepipred_compatible(sequence: str) -> Tuple[bool, List[str]]:
    """Report whether ``sequence`` can be sent to BepiPred-3.0/EpiDope without being rejected.

    It reuses the same canonical alphabet as ``load_and_sanitize`` (never
    relaxed: BepiPred-3.0 rejects outright, exit code 1, any character outside
    the 20 standard amino acids, 'X' included). Intended for Route 3 (PDB ->
    derived FASTA, see ``src.utils.structure_parser``): unlike a FASTA
    uploaded by the user (Route 1, where a non-canonical residue remains fatal
    through ``load_and_sanitize``), a residue that cannot be mapped in a
    structure's ATMSEQ extraction ('X') must not abort the whole pipeline -- it
    should only exclude that accession from BepiPred/EpiDope, while the
    structural engines (DiscoTope-3.0/ScanNet) still run over the original
    PDB.

    Returns:
        The tuple ``(compatible, sorted_unique_non_canonical_characters)``.
    """
    _, invalid_chars = sanitize_sequence(sequence)
    return not invalid_chars, sorted(set(invalid_chars))


def load_and_sanitize(path: Path) -> List[FastaRecord]:
    """Read and sanitize a whole FASTA, discarding empty records and rejecting non-canonical residues.

    Args:
        path: Path to the input FASTA file (inside ``inputs/``).

    Returns:
        A list of sanitized :class:`FastaRecord`.

    Raises:
        FastaFormatError: If the file is not valid FASTA syntax (fatal); if
            some record holds non-canonical residues (fatal: see
            :func:`sanitize_sequence` for why they are not removed or
            substituted automatically); or if two or more records share the
            same accession (the header's first token). That last case is fatal
            by design: Phases 3 and 4 group everything by accession
            (``groupby``) on the assumption that it identifies a single
            physical sequence; if two different proteins share an accession,
            that grouping fuses them into one chain and an epitope window can
            fall exactly on the seam between them, fabricating a chimeric
            peptide that exists in neither of the two real proteins. It is
            detected and stopped here, before the rest of the pipeline runs.
        InvalidSequenceError: If NO record has a sequence (fatal at the file
            level). Discarding individual, genuinely empty records is only
            logged as a warning and does not stop the rest of the batch.
    """
    raw_records = parse_fasta(path)
    sane_records: List[FastaRecord] = []

    for header, raw_seq in raw_records:
        if not raw_seq:
            logger.warning("Record '%s' discarded: it has no sequence attached.", header)
            continue

        upper_seq, invalid_chars = sanitize_sequence(raw_seq)
        if invalid_chars:
            raise FastaFormatError(
                f"Record '{header}' in '{path.name}' holds {len(invalid_chars)} non-canonical "
                f"residue(s) ({sorted(set(invalid_chars))}): BepiPred-3.0 rejects outright any "
                "character outside the 20 standard amino acids (IUPAC ambiguities X/B/Z/J, "
                "selenocysteine U, pyrrolysine O, gaps '-', stops '*', digits, etc. are not "
                "supported). Replace that residue by hand with its closest canonical equivalent "
                "(or drop the record) in the input FASTA and try again."
            )

        accession = header.split()[0] if header else "UNKNOWN"
        if "/" in accession or "\\" in accession:
            sane_accession = accession.replace("/", "_").replace("\\", "_")
            logger.warning(
                "Accession '%s' in '%s' holds a path separator ('/' or '\\'): "
                "renamed to '%s'. Reason: BepiPred-3.0 builds the path of its "
                "ESM-2 encodings by joining the raw accession with pathlib's '/' "
                "operator (bepipred3.py::get_esm2_represention_on_accs_seqs), so "
                "any '/' in the accession creates an unexpected subdirectory that "
                "is never created with mkdir and makes the subprocess fail with "
                "'Parent directory ... does not exist'.",
                accession, path.name, sane_accession,
            )
            accession = sane_accession
        sane_records.append(FastaRecord(header=header, accession=accession, sequence=upper_seq))

    if not sane_records:
        raise InvalidSequenceError(f"'{path.name}' holds no record with a sequence.")

    accession_counts: dict = {}
    for record in sane_records:
        accession_counts[record.accession] = accession_counts.get(record.accession, 0) + 1
    duplicates = sorted(acc for acc, count in accession_counts.items() if count > 1)
    if duplicates:
        raise FastaFormatError(
            f"'{path.name}' holds records with a duplicated accession: {duplicates}. "
            "Each accession must identify one single physical sequence (Phases 3/4 group "
            "by accession); rename the duplicated headers in the input FASTA and try "
            "again."
        )

    return sane_records


def write_fasta(records: List[FastaRecord], out_path: Path, line_width: int = 60) -> None:
    """Write a list of sanitized :class:`FastaRecord` as valid FASTA.

    It writes ``record.accession`` alone (the original header's first token,
    without spaces) as the header, DISCARDING the rest of the free-text
    description. The reason (see also ``src.engines.consensus``):
    BepiPred-3.0 writes the RAW, unescaped header into its own comma-separated
    ``raw_output.csv`` -- a description containing commas (``'Tetanus toxin,
    fragment C (Hc domain, residues 865-1315)'``, say) silently corrupts the
    parsing of that column (pandas absorbs the extra fragments as an implicit
    MultiIndex, leaving an accession that is unrecognizable yet the same for
    every row: the per-residue scores are NOT corrupted, only the accession
    label). EpiDope, for its part, keeps only the first space-separated token
    as the gene ID (``--idpos 0 --delim ' '``). Writing the first token alone
    avoids both problems at the root and guarantees that BepiPred and EpiDope
    report the SAME accession for the same sequence, a requirement for the
    consensus cross-reference in Phase 3.

    Args:
        records: The records to write, in order.
        out_path: Output path (overwritten if it already exists).
        line_width: Line width for wrapping the sequence.
    """
    with out_path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(f">{record.accession}\n")
            seq = record.sequence
            for i in range(0, len(seq), line_width):
                fh.write(seq[i : i + line_width] + "\n")
