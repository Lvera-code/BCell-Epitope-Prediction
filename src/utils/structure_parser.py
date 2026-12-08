"""Phase 1.5: sequence extraction (ATMSEQ) and position mapping from a structure.

It is invoked ONLY for files that ``src.utils.input_router`` classified
as ``"structure"`` (PDB or mmCIF). It happens whenever the input is a
structure, regardless of ``Settings.PDB_PROCESSING_MODE``: what varies between
the 'structure_only' and 'structure_and_sequence' paths is whether the FASTA
derived here is passed to Phase 2 for BepiPred/EpiDope (see
``pipeline.py``/``src/engines/engine_registry.py``), not whether this phase runs.

Its exclusive responsibility: to parse the structure with ``gemmi`` (100% local,
without network calls), choose ONE reference chain, extract its sequence
as actually resolved in the ATOM/HETATM records (ATMSEQ, NOT SEQRES: it is the
sequence that the structural engines will genuinely score and the one that must
match what is shown in the final output) and build the table of
PDB <-> derived FASTA position mapping.

In addition to the sequence and the mapping, a single-chain PDB is written (only
the chosen chain), which is what the structural engines receive in Phase 2 (see
``StructureRecord.chain_pdb_path``): DiscoTope-3.0 emits one output CSV PER
CHAIN when the input PDB has several, so passing it the original
(potentially multi-chain) PDB directly would force guessing which of those
CSVs corresponds to the chain chosen here. Isolating it beforehand removes
that ambiguity at the root.

Residue resolution via the CCD (``gemmi.find_tabulated_residue``): this
automatically resolves modified residues (MSE->M, SEP->S, TPO->T,
PTR->Y, CSO->C, etc.; ``one_letter_code`` comes in LOWER CASE for
non-standard residues with a canonical parent, hence the ``.upper()``). A residue without
a resolvable single-letter code uses 'X'.

``ResidueSpan.make_one_letter_sequence()`` is deliberately NOT used: when faced with
a residue name not recognized by the CCD, that function can insert
extra characters (for example a '-' filler)
that misalign the character count with respect to the real number of residues
of the polymer, which makes it unusable for building a 1:1 position mapping. Instead
``Chain.get_polymer()`` is iterated residue by residue, resolving each
one individually and guaranteeing exactly 1 character per residue.

``label_seq_id`` (the ``label_seq_id`` column of ``position_mapping``): the canonical
mmCIF index (``gemmi.Residue.label_seq``, via ``Structure.assign_label_seq_id()``),
NOT equal to ``fasta_position`` in general. ``fasta_position`` is sequential
over ATMSEQ (only residues with coordinates); ``label_seq_id`` is sequential
over the complete entity declared in SEQRES/``entity_poly_seq`` (including
gaps of unresolved density), verified with real structures of the validation
panel that have gaps (for example 7OH1: fasta_position jumps 440->441
while auth_seqid/label_seq_id jump 440->466 together). If the input
file does not carry SEQRES/``entity_poly_seq`` (for example a predicted model without
a header), ``assign_label_seq_id()`` has nothing from which to derive the
numbering and leaves ``label_seq`` as ``None`` for every residue; to
avoid that, ``Entity.full_sequence`` is filled with the residues actually
observed (a safe fallback: it declares the complete entity as "exactly
what is seen", without gaps) before assigning. This is necessary for Project 3
(BoltzGen): its design specification (``binding_types``) indexes
residues by mmCIF ``label_asym_id``/``label_seq_id``, not by
``auth_asym_id``/``auth_seq_id``.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import gemmi
import pandas as pd

from src.config.settings import Settings
from src.utils.exceptions import StructureParsingError
from src.utils.logger_config import setup_logger

logger = setup_logger(__name__)

POSITION_MAPPING_COLUMNS = [
    "accession", "chain_id", "pdb_seqid", "insertion_code", "fasta_position", "residue_letter",
    "label_seq_id",
]


@dataclass(frozen=True)
class StructureRecord:
    """The result of Phase 1.5 for one input structure file.

    Attributes:
        accession: Identifier derived from the file name (``path.stem``), with
            the same role as a FASTA record's accession in the rest of the
            pipeline.
        pdb_path: Path to the original, unmodified structure (which may have
            several chains).
        chain_pdb_path: Path to a derived PDB holding ONLY the chain chosen as
            the reference. This is what is passed to the structural engines
            (DiscoTope-3.0/ScanNet, Phase 2): it avoids any ambiguity over
            "which chain does this output CSV correspond to" when the original
            PDB has more than one chain (DiscoTope-3.0, for instance, emits a
            different CSV PER CHAIN).
        fasta_path: Path to the derived canonical FASTA (the chosen chain's
            ATMSEQ), already written to disk.
        chain_id: Name of the chain chosen as the reference.
        sequence: That chain's ATMSEQ sequence (one character per residue, in
            the same order as ``position_mapping``).
        position_mapping: A DataFrame with the columns
            ``POSITION_MAPPING_COLUMNS`` (one row per residue).
    """

    accession: str
    pdb_path: Path
    chain_pdb_path: Path
    fasta_path: Path
    chain_id: str
    sequence: str
    position_mapping: pd.DataFrame


def _resolve_residue_letter(resname: str) -> str:
    """Resolve a residue name (a three-letter CCD code) to its canonical letter.

    It uses ``gemmi.find_tabulated_residue`` (never ``None``: it always
    returns a ``ResidueInfo``, with a blank ``one_letter_code`` when the name
    is not recognized). The code comes uppercase for standard residues and
    lowercase for modified residues with a known canonical parent (MSE -> 'm',
    for instance); it is normalized to uppercase. Any result that is not a
    single alphabetic letter falls back to 'X'.
    """
    info = gemmi.find_tabulated_residue(resname)
    code = info.one_letter_code.strip().upper() if info is not None else ""
    return code if len(code) == 1 and code.isalpha() else "X"


def _select_chain(model: "gemmi.Model", strategy: str, explicit_chain_id: str) -> "gemmi.Chain":
    """Choose the reference chain according to ``strategy``, always logging the reason.

    Only chains with at least one residue in their polymer are considered
    (through ``Chain.get_polymer()``, which uses the entity and connectivity
    gemmi resolved to tell a polypeptide from waters, ligands and ions): a
    chain of waters alone or heteroatoms alone is not a valid candidate.

    Raises:
        StructureParsingError: If no chain has a non-empty polymer, or if
            ``strategy == 'explicit'`` and ``explicit_chain_id`` is empty, does
            not exist, or is not a valid polymer chain.
    """
    candidates = [(chain, chain.get_polymer()) for chain in model]
    candidates = [(chain, poly) for chain, poly in candidates if poly.length() > 0]

    if not candidates:
        raise StructureParsingError(
            f"Model 1 of the structure has no chain with at least one valid amino acid "
            f"residue in its polymer (chains found: {[c.name for c in model]}, all empty or "
            "made only of waters/heteroatoms). No reference chain is possible: check that "
            "the file holds a real protein chain."
        )

    if strategy == "explicit":
        if not explicit_chain_id:
            raise StructureParsingError(
                "PDB_CHAIN_SELECTION_STRATEGY='explicit' requiere PDB_EXPLICIT_CHAIN_ID "
                "configured (it cannot be empty)."
            )
        for chain, poly in candidates:
            if chain.name == explicit_chain_id:
                logger.info(
                    "Chain '%s' chosen by the 'explicit' strategy (PDB_EXPLICIT_CHAIN_ID=%s), "
                    "%d residue(s) in the polymer.",
                    chain.name, explicit_chain_id, poly.length(),
                )
                return chain
        raise StructureParsingError(
            f"PDB_EXPLICIT_CHAIN_ID='{explicit_chain_id}' does not match any valid polymer "
            f"chain (candidates: {[c.name for c, _ in candidates]})."
        )

    if strategy != "longest":
        raise StructureParsingError(
            f"PDB_CHAIN_SELECTION_STRATEGY='{strategy}' is not recognized (valid values: "
            "'longest', 'explicit')."
        )

    chosen_chain, chosen_poly = max(candidates, key=lambda item: item[1].length())
    others = ", ".join(f"{c.name}={p.length()}aa" for c, p in candidates if c.name != chosen_chain.name)
    logger.info(
        "Chain '%s' chosen by the 'longest' strategy (%d residue(s) in the polymer)%s.",
        chosen_chain.name, chosen_poly.length(),
        f"; other candidates: {others}" if others else " (the only candidate chain)",
    )
    return chosen_chain


def _assign_label_seq_id(structure: "gemmi.Structure", chain: "gemmi.Chain") -> None:
    """Ensure the residues of ``chain`` have ``label_seq`` (the canonical mmCIF index) assigned.

    ``Structure.assign_label_seq_id()`` derives ``label_seq`` from
    ``Entity.full_sequence`` (populated by ``setup_entities()`` from
    SEQRES/``entity_poly_seq`` when the input file carries them). If the file
    does not carry that header, ``full_sequence`` stays empty and
    ``label_seq`` stays ``None`` for every residue -- this real failure was
    verified with a PDB without SEQRES. The fallback fills ``full_sequence``
    with the residues actually observed (in the same order as
    ``chain.get_polymer()``) before assigning, which declares the entity as
    "exactly what is seen" and makes ``label_seq`` end up matching the
    sequential position 1..N (as ``fasta_position`` does) in that case -- the
    correct behaviour when there are no gaps to declare.
    """
    poly = chain.get_polymer()
    if len(poly) == 0:
        return
    subchain = poly[0].subchain
    entity = next((e for e in structure.entities if subchain in e.subchains), None)
    if entity is not None and not entity.full_sequence:
        entity.full_sequence = [residue.name for residue in poly]
    structure.assign_label_seq_id()


def parse_structure(
    path: Path,
    output_dir: Path,
    chain_selection_strategy: str = Settings.PDB_CHAIN_SELECTION_STRATEGY,
    explicit_chain_id: str = Settings.PDB_EXPLICIT_CHAIN_ID,
) -> StructureRecord:
    """Phase 1.5: parse a structure, extract one chain's ATMSEQ and persist the artefacts.

    Args:
        path: Path to the input PDB or mmCIF file (already classified as
            ``"structure"`` by ``src.utils.input_router``).
        output_dir: Directory in which the derived FASTA and the position
            mapping table are written (the same ``output_dir`` the other
            phases use, ``outputs/`` for instance).
        chain_selection_strategy: ``'longest'`` (the default) or
            ``'explicit'``.
        explicit_chain_id: The chain ID to use if the strategy is
            ``'explicit'``.

    Returns:
        A :class:`StructureRecord` with the chosen chain, its ATMSEQ sequence
        and the position mapping, with the artefacts already written in
        ``output_dir``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        StructureParsingError: If the file cannot be parsed, or if there is no
            chain with a valid amino acid polymer (see :func:`_select_chain`).
    """
    if not path.is_file():
        raise FileNotFoundError(f"The input structure file was not found: {path}")

    accession = path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        structure = gemmi.read_structure(str(path))
        structure.setup_entities()
    except (RuntimeError, ValueError) as exc:
        raise StructureParsingError(
            f"'{path.name}' could not be parsed as PDB/mmCIF: {exc}. Check that the file "
            "has valid syntax (ATOM/HEADER records for legacy PDB, or a 'data_' block "
            "for mmCIF)."
        ) from exc

    if len(structure) == 0:
        raise StructureParsingError(f"'{path.name}' holds no parsable model (MODEL).")

    model = structure[0]
    if len(structure) > 1:
        logger.info(
            "'%s' holds %d models (probably an NMR structure/ensemble): only model 1 "
            "is used.",
            path.name, len(structure),
        )

    chain = _select_chain(model, chain_selection_strategy, explicit_chain_id)
    _assign_label_seq_id(structure, chain)

    residues = list(chain.get_polymer())
    letters: List[str] = []
    mapping_rows: List[dict] = []
    for fasta_position, residue in enumerate(residues, start=1):
        letter = _resolve_residue_letter(residue.name)
        letters.append(letter)
        mapping_rows.append(
            {
                "accession": accession,
                "chain_id": chain.name,
                "pdb_seqid": residue.seqid.num,
                "insertion_code": residue.seqid.icode.strip() if residue.seqid.icode else "",
                "fasta_position": fasta_position,
                "residue_letter": letter,
                "label_seq_id": residue.label_seq,
            }
        )

    sequence = "".join(letters)
    n_unmapped = sum(1 for letter in letters if letter == "X")
    if n_unmapped:
        logger.warning(
            "'%s' (chain '%s'): %d/%d residue(s) could not be resolved to a canonical letter "
            "through the CCD, they are reported as 'X'.",
            path.name, chain.name, n_unmapped, len(letters),
        )

    fasta_path = output_dir / f"{accession}_derived.fasta"
    with fasta_path.open("w", encoding="utf-8") as fh:
        fh.write(f">{accession}\n")
        for i in range(0, len(sequence), 60):
            fh.write(sequence[i : i + 60] + "\n")

    position_mapping = pd.DataFrame.from_records(mapping_rows, columns=POSITION_MAPPING_COLUMNS)
    mapping_path = output_dir / f"{accession}_position_mapping.csv"
    position_mapping.to_csv(mapping_path, index=False)

    chain_pdb_path = output_dir / f"{accession}_chain_{chain.name}.pdb"
    single_chain_structure = structure.clone()
    single_chain_model = single_chain_structure[0]
    for other_name in [c.name for c in single_chain_model if c.name != chain.name]:
        single_chain_model.remove_chain(other_name)
    single_chain_structure.write_pdb(str(chain_pdb_path))

    logger.info(
        "Phase 1.5 complete for '%s': accession='%s', chain='%s', %d residue(s) -> '%s' / '%s' / '%s'.",
        path.name, accession, chain.name, len(sequence), fasta_path, mapping_path, chain_pdb_path,
    )

    return StructureRecord(
        accession=accession,
        pdb_path=path,
        chain_pdb_path=chain_pdb_path,
        fasta_path=fasta_path,
        chain_id=chain.name,
        sequence=sequence,
        position_mapping=position_mapping,
    )
