"""Transmembrane/signal-peptide annotation via LOCAL TMbed (dedicated venv, pure subprocess).

A 100% local wrapper over the ``tmbed`` CLI (Bernhofer & Rost, 2022,
Apache-2.0), with the same subprocess pattern as the other engines. It reuses the
same venv/weights already installed for the Scipion plugin ``scipion-chem-tmbed``
(sibling repo, ``TMBED_PYTHON_BIN``/``TMBED_MODEL_DIR``), but WITHOUT importing
any module of that plugin (it depends on ``pwchem``, which is not installed in this
pipeline's main venv). The parsing of TMbed's output format
(``extract_masking_regions``/``parse_predictions`` of
``scipion-chem-tmbed/tmbed/utils/tmbed.py``) is reimplemented here in pure
pandas/stdlib form, with the same logic verified by that plugin's tests.

Purpose in Phase 3b (see ``pipeline.py``): to run on the COMPLETE sequence of
each accession (not per candidate peptide, unlike
Phases 4b/4c) and to ANNOTATE on the Phase 3 result which regions fall
inside a transmembrane helix/strand, the N-terminal signal peptide or
an intracellular (cytoplasmic) stretch, that is, residues that would in
principle not be accessible to antibodies in the mature, membrane-anchored
protein. TMbed with ``--out-format 1`` already reports complete per-residue
topology, not only the 3 classes historically masked: alongside
'B'/'H'/'S' it returns 'i'/'o' to distinguish the cytoplasmic side
(inside) from the extracellular side (outside) of each non-membrane residue,
which is sufficient to infer complete topology (including an entirely
cytoplasmic protein, with neither TM nor signal peptide, such as PSMD7) without
adding any separate subcellular localization tool.

This phase moved from EXCLUDING candidates to only
ANNOTATING them (the same logic as Phases 4c/6/6c). The reason: the publication
validation over 17 real PDB structures found that TMbed, running
on isolated fragments/domains (without the complete protein or real membrane
context), errs with real and verifiable frequency in
both directions. For example it marks as "intracellular" genuinely
extracellular domains (tetanus toxin Fragment C, the gp41 MPER, the CSP
junctional region), completely emptying candidates whose epitopes are already
independently corroborated in the literature. Excluding automatically
on the basis of that verdict discarded real signal. The decision to
exclude a candidate for its topology is now left to an informed
review (or to a later stage), not automatic, the same principle already
applied to glycosylation in Phase 4c.
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.config.settings import Settings
from src.utils.exceptions import EngineExecutionError
from src.utils.logger_config import setup_logger
from src.utils.resource_limits import memory_limit_preexec_fn
from src.utils.table_format import Column, print_fixed_width_table

logger = setup_logger(__name__)

_REGIONS_COLUMNS = ["accession", "start", "end", "type"]

# Class letters of 'tmbed predict --out-format 1' that are flagged as a
# topological risk region. 'i' (a non-membrane residue on the cytoplasmic
# side) is flagged like TM and signal residues -- in principle it is not
# accessible to antibodies. Only 'o' (non-membrane, extracellular side) is
# left unflagged: it is the only class presumed accessible to the solvent in
# the mature protein. These flags NO LONGER exclude candidates (see the module
# docstring) -- an accession without TM or signal peptide whose sequence is
# 100% 'i' (PSMD7, say) ends up annotated as 'intracellular' end to end, yet
# its candidates still reach Phase 4 onwards.
_MASKED_CLASS_TYPES = {
    "B": "TM_beta_strand",
    "H": "TM_alpha_helix",
    "S": "signal_peptide",
    "i": "intracellular",
}


def _resolve_binary() -> Path:
    """Check that TMbed's interpreter, binary and weights all exist."""
    python_bin = Path(Settings.TMBED_PYTHON_BIN)
    if not python_bin.is_file():
        raise EngineExecutionError(
            f"The Python interpreter of the TMbed venv was not found at '{python_bin}'. "
            "See scipion-chem-tmbed/README.rst or point TMBED_PYTHON_BIN at the right location."
        )
    binary = python_bin.parent / Settings.TMBED_BINARY_NAME
    if not binary.is_file():
        raise EngineExecutionError(
            f"The '{binary}' executable was not found. See scipion-chem-tmbed/README.rst or "
            "reinstall TMbed in the TMBED_PYTHON_BIN venv ('pip install tmbed')."
        )
    model_dir = Path(Settings.TMBED_MODEL_DIR)
    if not (model_dir / "config.json").is_file():
        raise EngineExecutionError(
            f"'config.json' was not found inside '{model_dir}'. The ProtT5-XL-U50 weights "
            "(~2.4 GB) are not downloaded at run time (this project's local-only policy): "
            "download them by hand and point TMBED_MODEL_DIR at the folder that holds "
            "them. See scipion-chem-tmbed/README.rst."
        )
    return binary


def _parse_predictions(pred_path: Path) -> Dict[str, str]:
    """Parse the three-lines-per-protein format of 'tmbed predict --out-format 1'.

    Each protein occupies three non-empty lines: the FASTA header, the
    sequence, and a string of the same length with one class letter per
    residue. The same contract verified empirically by the tests of
    ``scipion-chem-tmbed/tmbed/utils/tmbed.py::parse_predictions``.
    """
    lines = [line.rstrip("\n") for line in pred_path.read_text().splitlines() if line.strip()]

    if not lines or len(lines) % 3 != 0:
        raise EngineExecutionError(
            f"The TMbed output at '{pred_path}' does not have the expected format of 3 lines per "
            f"protein (header/sequence/prediction): {len(lines)} non-empty line(s) were found."
        )

    classes_by_header: Dict[str, str] = {}
    for i in range(0, len(lines), 3):
        header, sequence, classes = lines[i], lines[i + 1], lines[i + 2]
        if not header.startswith(">"):
            raise EngineExecutionError(
                f"A FASTA header was expected on line {i + 1} of '{pred_path}', got: '{header}'."
            )
        if len(sequence) != len(classes):
            raise EngineExecutionError(
                f"Sequence/prediction mismatch for '{header}' at '{pred_path}': "
                f"{len(sequence)} residue(s) vs {len(classes)} class letter(s)."
            )
        classes_by_header[header[1:].strip()] = classes

    return classes_by_header


def _extract_regions(classes: str, min_length: int) -> List[Tuple[int, int, str]]:
    """Collapse a per-residue class string into contiguous masking regions (1-indexed, inclusive)."""
    regions: List[Tuple[int, int, str]] = []
    cur_type = None
    start = None
    n = len(classes)
    for i in range(n):
        roi_type = _MASKED_CLASS_TYPES.get(classes[i])
        pos = i + 1
        if roi_type != cur_type:
            if cur_type is not None and (pos - start) >= min_length:
                regions.append((start, pos - 1, cur_type))
            cur_type = roi_type
            start = pos if roi_type is not None else None
    if cur_type is not None and (n + 1 - start) >= min_length:
        regions.append((start, n, cur_type))
    return regions


def predict_tm_signal_regions(
    sequence_by_accession: Dict[str, str], output_dir: Path, filename_prefix: str = ""
) -> pd.DataFrame:
    """Assess transmembrane and signal-peptide regions with local TMbed over each accession's COMPLETE sequence.

    Args:
        sequence_by_accession: ``accession -> full sequence``. Empty -> empty DataFrame.
        output_dir: Directory in which to persist TMbed's raw output, for traceability.
        filename_prefix: Prefix (typically ``f"{input_stem}_"``) for the raw file.

    Returns:
        A DataFrame with the columns ``accession``, ``start``, ``end``
        (1-indexed, inclusive) and ``type`` (``'TM_beta_strand'``,
        ``'TM_alpha_helix'``, ``'signal_peptide'`` or ``'intracellular'``) --
        one row per contiguous region detected. Empty if TMbed detected no
        region in any accession (a 100% extracellular sequence, class 'o').

    Raises:
        EngineExecutionError: If the venv or the weights are not installed,
            the subprocess fails or exceeds the timeout, or the output is not
            in the expected format.
    """
    if not sequence_by_accession:
        return pd.DataFrame(columns=_REGIONS_COLUMNS)

    binary = _resolve_binary()
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="tmbed_") as tmp:
        tmp_dir = Path(tmp)
        fasta_path = tmp_dir / "input.fasta"
        with fasta_path.open("w", encoding="utf-8") as fh:
            for accession, sequence in sequence_by_accession.items():
                fh.write(f">{accession}\n{sequence}\n")

        pred_path = tmp_dir / "predictions.pred"
        cmd = [
            str(binary), "predict",
            "--fasta", str(fasta_path), "--predictions", str(pred_path),
            "--out-format", Settings.TMBED_OUT_FORMAT,
            "--model-dir", Settings.TMBED_MODEL_DIR,
            "--threads", str(Settings.TMBED_THREADS),
            "--use-gpu" if Settings.TMBED_USE_GPU else "--no-use-gpu",
        ]
        logger.info("Running TMbed locally: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True,
                            timeout=Settings.TMBED_TIMEOUT_SECONDS,
                            preexec_fn=memory_limit_preexec_fn(Settings.TMBED_MAX_MEMORY_MB))
        except subprocess.CalledProcessError as exc:
            raise EngineExecutionError(
                f"TMbed finished with exit code {exc.returncode}: {(exc.stderr or '<no stderr>')[:2000]}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise EngineExecutionError(f"TMbed exceeded the time limit of {Settings.TMBED_TIMEOUT_SECONDS}s.") from exc

        if not pred_path.is_file():
            raise EngineExecutionError(f"TMbed finished without error but did not write '{pred_path}'.")

        classes_by_header = _parse_predictions(pred_path)

        raw_copy_path = output_dir / f"{filename_prefix}tmbed_raw.pred"
        raw_copy_path.write_bytes(pred_path.read_bytes())

    rows = [
        {"accession": accession, "start": start, "end": end, "type": region_type}
        for accession, classes in classes_by_header.items()
        for start, end, region_type in _extract_regions(classes, Settings.TMBED_MIN_REGION_LENGTH)
    ]
    return pd.DataFrame(rows, columns=_REGIONS_COLUMNS)


def annotate_overlapping_regions(union_df: pd.DataFrame, regions_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Annotate in ``union_df`` the rows whose ``[start, end]`` range overlaps a TMbed region of the same accession.

    This function used to be called ``filter_overlapping_regions`` and
    DISCARDED those rows. No longer: it returns the whole of ``union_df`` (the
    same number of rows, in the same order), with two new columns so that
    exclusion, if wanted, becomes an informed later decision rather than an
    automatic one -- the same principle as Phases 4c/6/6c.

    Args:
        union_df: Phase 3's annotated union (the columns
            ``accession``/``start``/``end``, 1-indexed inclusive).
        regions_df: Output of :func:`predict_tm_signal_regions` (the same
            coordinate scheme).

    Returns:
        The tuple ``(annotated_df, overlap_df)``. ``annotated_df`` keeps ALL
        the original rows and columns of ``union_df``, plus ``tmbed_masked``
        (``bool``, ``True`` if it overlaps some TMbed region) and
        ``tmbed_mask_type`` (the ``type`` of the first region it overlaps, or
        ``pd.NA`` if none). ``overlap_df`` has the columns
        ``accession``/``start``/``end``/``type`` -- one row for each TMbed
        region each flagged row overlapped (one row may overlap more than one
        TMbed region, a peptide covering both the end of the signal_peptide
        and the start of the next TM_alpha_helix, say, and then appears once
        for each) -- it is kept for the console report alone, not to exclude
        anything.
    """
    if union_df.empty or regions_df.empty:
        annotated = union_df.copy()
        annotated["tmbed_masked"] = False
        annotated["tmbed_mask_type"] = pd.NA
        return annotated, pd.DataFrame(columns=["accession", "start", "end", "type"])

    def _overlapping_regions(row) -> pd.DataFrame:
        acc_regions = regions_df[regions_df["accession"] == row["accession"]]
        return acc_regions[(acc_regions["start"] <= row["end"]) & (acc_regions["end"] >= row["start"])]

    overlap_frames = []
    masked_flags = []
    mask_types = []
    for _, row in union_df.iterrows():
        overlaps = _overlapping_regions(row)
        masked_flags.append(not overlaps.empty)
        mask_types.append(overlaps["type"].iloc[0] if not overlaps.empty else pd.NA)
        if not overlaps.empty:
            overlap_frames.append(pd.DataFrame({
                "accession": row["accession"], "start": row["start"], "end": row["end"],
                "type": overlaps["type"].tolist(),
            }))

    annotated = union_df.copy()
    annotated["tmbed_masked"] = masked_flags
    annotated["tmbed_mask_type"] = mask_types
    overlap_df = (
        pd.concat(overlap_frames, ignore_index=True) if overlap_frames
        else pd.DataFrame(columns=["accession", "start", "end", "type"])
    )
    return annotated, overlap_df


def print_tmbed_regions_report(regions_df: pd.DataFrame) -> None:
    """Print the transmembrane and signal-peptide regions TMbed detected."""
    if regions_df.empty:
        print("TMbed detected no transmembrane/signal peptide region.")
        return

    columns = [
        Column("accession", lambda r: r.accession, 28, "<"),
        Column("start", lambda r: str(r.start), 7, ">"),
        Column("end", lambda r: str(r.end), 7, ">"),
        # prefix="  ": "end" is right-aligned (">"), and without this explicit
        # separator it sits flush against "type" (the same case as signalp_engine.py).
        Column("type", lambda r: r.type, 18, "<", prefix="  "),
    ]
    display_df = regions_df.sort_values(["accession", "start"]).reset_index(drop=True)
    print_fixed_width_table(display_df.itertuples(index=False), columns, group_by=lambda r: r.accession)
    print(f"\nTotal: {len(regions_df)} transmembrane/signal peptide region(s) in {regions_df['accession'].nunique()} accession(s).")


def print_masked_regions_report(overlap_df: pd.DataFrame) -> None:
    """Print the annotated union's regions flagged in Phase 3b for overlapping a TM or signal region.

    ``overlap_df`` is the output of :func:`annotate_overlapping_regions`: one
    row for each (flagged region, TMbed region it overlapped) pair --
    ``type`` explains the particular reason for the flag. These regions are NO
    LONGER excluded (see the module docstring) -- this report is purely
    informative.
    """
    if overlap_df.empty:
        return

    columns = [
        Column("accession", lambda r: r.accession, 28, "<"),
        Column("start", lambda r: str(r.start), 7, ">"),
        Column("end", lambda r: str(r.end), 7, ">"),
        Column("type", lambda r: r.type, 18, "<", prefix="  "),
    ]
    display_df = overlap_df.sort_values(["accession", "start"]).reset_index(drop=True)
    print_fixed_width_table(display_df.itertuples(index=False), columns, group_by=lambda r: r.accession)
