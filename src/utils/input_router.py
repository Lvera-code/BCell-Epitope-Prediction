"""Input router: it classifies each input file as FASTA or structure.

It runs BEFORE Phase 1. It decides whether a file of the batch feeds the existing
sequence flow (Phase 1: ``src.utils.fasta_parser``, unchanged) or the
new structure flow (Phase 1.5: ``src.utils.structure_parser``).

A two-layer detection strategy, never trusting the extension
blindly:

1. A primary heuristic by extension (``.fasta``/``.fa``/``.faa`` -> FASTA;
   ``.pdb``/``.ent`` -> PDB; ``.cif``/``.mmcif`` -> mmCIF).
2. Validation by content as a backup/confirmation: the first non-empty
   line starts with ``'>'`` -> FASTA; the first lines contain records
   of type ``ATOM``/``HEADER``/``CRYST1`` (legacy PDB) or a ``data_`` block
   (mmCIF) -> structure.

If neither of the two layers allows the type to be determined with confidence,
``InputRoutingError`` is raised instead of guessing silently and routing incorrectly (a
FASTA routed as a structure, or vice versa, would fail later with an opaque
error that is hard to diagnose).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

from src.utils.exceptions import InputRoutingError
from src.utils.logger_config import setup_logger

logger = setup_logger(__name__)

FASTA_EXTENSIONS = {".fasta", ".fa", ".faa"}
PDB_EXTENSIONS = {".pdb", ".ent"}
MMCIF_EXTENSIONS = {".cif", ".mmcif"}
STRUCTURE_EXTENSIONS = PDB_EXTENSIONS | MMCIF_EXTENSIONS

# Legacy PDB records that confirm structure content as plain text (see section
# 6 of the PDB format: https://www.wwpdb.org/documentation/file-format).
_PDB_CONTENT_MARKERS = ("ATOM", "HEADER", "CRYST1", "HETATM", "MODEL")
_N_LINES_TO_SNIFF = 20


@dataclass(frozen=True)
class RoutedInput:
    """An input file already classified, ready for Phase 1 or Phase 1.5."""

    path: Path
    input_type: str  # "fasta" | "structure"


def _sniff_content_type(path: Path) -> str:
    """Inspect the file's first non-empty lines to infer its type.

    Returns:
        ``"fasta"``, ``"structure"`` or ``"unknown"``.
    """
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            lines = []
            for line in fh:
                stripped = line.strip()
                if stripped:
                    lines.append(stripped)
                if len(lines) >= _N_LINES_TO_SNIFF:
                    break
    except OSError:
        return "unknown"

    if not lines:
        return "unknown"

    if lines[0].startswith(">"):
        return "fasta"

    if lines[0].startswith("data_"):
        return "structure"

    for line in lines:
        if line.split(maxsplit=1)[0] in _PDB_CONTENT_MARKERS:
            return "structure"

    return "unknown"


def _extension_type(path: Path) -> str:
    """Classification by extension. Returns ``"fasta"``, ``"structure"`` or ``"unknown"``."""
    suffix = path.suffix.lower()
    if suffix in FASTA_EXTENSIONS:
        return "fasta"
    if suffix in STRUCTURE_EXTENSIONS:
        return "structure"
    return "unknown"


def route_input(path: Path) -> RoutedInput:
    """Classify a single input file as ``"fasta"`` or ``"structure"``.

    Both the extension and the content are always consulted: when they agree,
    that type is used directly. If the extension is unrecognizable but the
    content is not, the content's type is used (the fallback documented in the
    brief: "wrong extension but recognizable content"). If the extension IS
    recognizable but the recognizable content does NOT match it, the content
    takes priority (being more reliable than the file name) and the
    discrepancy is recorded in the log.

    Args:
        path: Path to the input file.

    Returns:
        A :class:`RoutedInput` with the resolved type.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        InputRoutingError: If neither the extension nor the content allows the
            type to be determined with confidence.
    """
    if not path.is_file():
        raise FileNotFoundError(f"The input file was not found: {path}")

    ext_type = _extension_type(path)
    content_type = _sniff_content_type(path)

    if content_type != "unknown":
        if ext_type != "unknown" and ext_type != content_type:
            logger.warning(
                "'%s': the extension suggests '%s' but the content is '%s'. "
                "The content takes priority (more reliable than the extension).",
                path.name, ext_type, content_type,
            )
        elif ext_type == "unknown":
            logger.info(
                "'%s': extension '%s' not recognized, but the content was identified as '%s'.",
                path.name, path.suffix, content_type,
            )
        return RoutedInput(path=path, input_type=content_type)

    if ext_type != "unknown":
        logger.warning(
            "'%s': the content could not be confirmed by sniffing, the extension "
            "('%s') is used as a last resort.",
            path.name, ext_type,
        )
        return RoutedInput(path=path, input_type=ext_type)

    raise InputRoutingError(
        f"The type of '{path.name}' could not be determined (FASTA vs structure): neither the "
        f"extension ('{path.suffix}') nor the content of the first {_N_LINES_TO_SNIFF} non-empty "
        "lines is recognizable. Expected extensions: FASTA "
        f"({sorted(FASTA_EXTENSIONS)}), structure ({sorted(STRUCTURE_EXTENSIONS)}); or content "
        "starting with '>' (FASTA), 'data_' (mmCIF), or holding ATOM/HEADER/CRYST1 records "
        "(legacy PDB). Check the file or rename it with a recognized extension."
    )


def route_inputs(paths: Sequence[Path]) -> List[RoutedInput]:
    """Classify a batch of input files, in the same order as ``paths``."""
    return [route_input(path) for path in paths]
