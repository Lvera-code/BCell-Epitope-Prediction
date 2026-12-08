"""MHC-I cleavage prediction (LOCAL NetCleave, dedicated venv, pure subprocess).

A 100% local wrapper over ``NetCleave.py`` (Amengual-Rigo & Guallar, MIT),
the same pattern as ``bepipred_engine.py``. It uses the locally pre-trained
model already included in the repo (``data/models/I_mass-spectrometry_HLA/``,
trained on IEDB/UniProt/UniParc data downloaded once only, see
``scipion-chem-netcleave/netcleave_src/data/databases/``): it is NEVER
retrained at pipeline runtime, only ``--score_fasta`` is used against the
model already present on disk.

A non-obvious detail verified empirically: ``NetCleave.py`` resolves the path
of the model to load as ``data/models/{mhc_class}_{technique}_{mhc_family}``,
RELATIVE to the process working directory (not to ``package_dir``), so
the subprocess is always invoked with ``cwd=<folder of NetCleave.py>``. The
locally bundled model was trained with ``--mhc_family HLA`` (generic,
not the ``HLA-A*02:01`` that is the script's default), so
``--mhc_family HLA`` has to be passed explicitly or the resolved path does not find the
bundled model.
"""

import subprocess
import tempfile
from pathlib import Path
from typing import List

import pandas as pd

from src.config.settings import Settings
from src.utils.exceptions import EngineExecutionError
from src.utils.logger_config import setup_logger

logger = setup_logger(__name__)

_OUTPUT_COLUMNS = [
    "sequence_window", "cleavage_position", "cleavage_residue", "cleavage_score", "source_sequence",
]

# A pretrained model already present locally in the repo (mass spectrometry,
# MHC-I, generic HLA family). It must match EXACTLY the directory name under
# 'data/models/' or NetCleave does not find it (see the module docstring).
_MHC_CLASS = "I"
_TECHNIQUE = "mass_spectrometry"
_MHC_FAMILY = "HLA"


def _resolve_binary() -> None:
    """Check that NetCleave's interpreter and script exist."""
    python_bin = Path(Settings.NETCLEAVE_PYTHON_BIN)
    script = Path(Settings.NETCLEAVE_SCRIPT_PATH)
    if not python_bin.is_file():
        raise EngineExecutionError(
            f"The Python interpreter of the NetCleave venv was not found at '{python_bin}'. "
            "See README (Installation section) or point NETCLEAVE_PYTHON_BIN at the right location."
        )
    if not script.is_file():
        raise EngineExecutionError(
            f"The 'NetCleave.py' script was not found at '{script}'. "
            "See README (Installation section) or point NETCLEAVE_SCRIPT_PATH at the right location."
        )
    model_dir = script.parent / "data" / "models" / f"{_MHC_CLASS}_{_TECHNIQUE.replace('_', '-')}_{_MHC_FAMILY}"
    if not model_dir.is_dir():
        raise EngineExecutionError(
            f"The local pre-trained NetCleave model was not found at '{model_dir}'. "
            "This model ships bundled with the repo (no retraining needed); if it is missing, "
            "check that 'scipion-chem-netcleave/netcleave_src/data/models/' is complete."
        )


def predict_cleavage(sequences: List[str], output_dir: Path, filename_prefix: str = "") -> pd.DataFrame:
    """Predict MHC-I (C-terminal) cleavage sites with local NetCleave.

    Args:
        sequences: Sequences or fragments to evaluate (ideally at least 7 aa:
            NetCleave needs a window of 4+3 residues around each candidate
            cut, and shorter fragments produce no row at all). Empty -> empty
            DataFrame.
        output_dir: Directory in which to persist the raw .xlsx NetCleave returns.
        filename_prefix: Prefix (typically ``f"{input_stem}_"``) for the raw .xlsx.

    Returns:
        A DataFrame with the columns ``sequence_window`` (the window of seven
        residues around the cut, in the form ``XXXX|XXX``),
        ``cleavage_position`` (1-indexed, the residue IMMEDIATELY AFTER the
        cut), ``cleavage_residue`` and ``cleavage_score`` (0-1, NetCleave's
        raw score; higher means a more likely cut).

    Raises:
        EngineExecutionError: If the venv, the script or the model is not
            installed, the subprocess fails or exceeds the timeout, or the
            output is not in the expected format.
    """
    if not sequences:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    _resolve_binary()
    script_path = Path(Settings.NETCLEAVE_SCRIPT_PATH)
    output_dir.mkdir(parents=True, exist_ok=True)

    result_frames = []
    with tempfile.TemporaryDirectory(prefix="netcleave_") as tmp:
        tmp_dir = Path(tmp)
        for i, seq in enumerate(sequences):
            fasta_path = tmp_dir / f"seq_{i}.fasta"
            fasta_path.write_text(f">candidate_{i}\n{seq}\n", encoding="utf-8")

            cmd = [
                Settings.NETCLEAVE_PYTHON_BIN, str(script_path),
                "--mhc_class", _MHC_CLASS, "--technique", _TECHNIQUE, "--mhc_family", _MHC_FAMILY,
                "--score_fasta", str(fasta_path),
            ]
            logger.info("Running local NetCleave (candidate %d/%d): %s", i + 1, len(sequences), " ".join(cmd))
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True,
                                timeout=Settings.NETCLEAVE_TIMEOUT_SECONDS, cwd=script_path.parent)
            except subprocess.CalledProcessError as exc:
                raise EngineExecutionError(
                    f"NetCleave finished with exit code {exc.returncode} on candidate {i}: "
                    f"{(exc.stderr or '<no stderr>')[:2000]}"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise EngineExecutionError(
                    f"NetCleave exceeded the {Settings.NETCLEAVE_TIMEOUT_SECONDS}s time limit on candidate {i}."
                ) from exc

            # NetCleave names the output .xlsx
            # '<fasta_stem>_<first_token_of_the_fasta_header>_NetCleave.xlsx'
            # (see predict_csv_or_fasta.score_set: it uses the FASTA record's
            # name, not merely the file's stem) -- verified by reading the
            # source code, and not documented in --help. It is searched for by
            # glob rather than by rebuilding the exact name, so as not to
            # depend on that internal detail should it change between versions.
            xlsx_matches = list(tmp_dir.glob(f"seq_{i}_*_NetCleave.xlsx"))
            if not xlsx_matches:
                raise EngineExecutionError(
                    f"NetCleave finished without error but did not write any expected .xlsx "
                    f"('seq_{i}_*_NetCleave.xlsx') at '{tmp_dir}' (candidate {i})."
                )
            xlsx_path = xlsx_matches[0]
            raw = pd.read_excel(xlsx_path)
            expected_cols = {"Cleavage site", "Cleavage site after position", "Cleavage site after residue",
                              "Cleavage site prediction score"}
            if not expected_cols.issubset(raw.columns):
                raise EngineExecutionError(
                    f"The NetCleave .xlsx format does not match what was expected (candidate {i}). "
                    f"Columns found: {list(raw.columns)}."
                )
            frame = pd.DataFrame(
                {
                    "sequence_window": raw["Cleavage site"],
                    "cleavage_position": raw["Cleavage site after position"],
                    "cleavage_residue": raw["Cleavage site after residue"],
                    "cleavage_score": raw["Cleavage site prediction score"],
                    "source_sequence": seq,
                }
            )
            result_frames.append(frame)

        if result_frames:
            combined = pd.concat(result_frames, ignore_index=True)
            combined.to_csv(output_dir / f"{filename_prefix}netcleave_raw.csv", index=False)
            return combined[_OUTPUT_COLUMNS]

    return pd.DataFrame(columns=_OUTPUT_COLUMNS)


def annotate_cterm_cleavage(traceback_df: pd.DataFrame, cleavage_df: pd.DataFrame) -> pd.DataFrame:
    """Annotate a Phase 5/5b traceback with evidence of proteasomal cleavage at the candidate's C-terminus.

    A complementary signal rather than a filter: a peptide may bind MHC-I/II
    strongly yet never be generated through real antigen processing if the
    proteasome does not cut exactly where the binding core ends. It requires
    ``cleavage_df`` (the output of ``predict_cleavage``) to have been run over
    the ORIGINAL peptide(s) of ``safe_df`` (not merely the accepted core), so
    that the flanking context NetCleave needs around each candidate cut is
    preserved.

    The match required (not merely "there is some cut in the region"): given a
    candidate whose evaluated sequence (``traceback_df['sequence_f5']``) is a
    substring of some ``cleavage_df['source_sequence']``, a row of
    ``cleavage_df`` is sought whose ``cleavage_position`` falls EXACTLY one
    residue after the candidate's last residue inside that source sequence
    (``cleavage_position`` is 1-indexed and already represents the residue
    immediately after the cut, see the docstring of ``predict_cleavage``).

    Args:
        traceback_df: Output of ``build_traceback_report``
            (netmhciipan_engine or netmhcpan_engine), with a ``sequence_f5``
            column.
        cleavage_df: Output of ``predict_cleavage`` run over the same 'Seguros'
            peptides of Phase 4, with a ``source_sequence`` column.

    Returns:
        A copy of ``traceback_df`` with two new columns:
        ``netcleave_c_term_match`` (bool) and ``netcleave_c_term_score`` (the
        cut's raw score, NA if there was no match).
    """
    result = traceback_df.copy()
    result["netcleave_c_term_match"] = False
    result["netcleave_c_term_score"] = pd.NA

    if traceback_df.empty or cleavage_df.empty:
        return result

    for idx, row in traceback_df.iterrows():
        candidates = cleavage_df[cleavage_df["source_sequence"].str.contains(row["sequence_f5"], regex=False, na=False)]
        if candidates.empty:
            continue

        best_score = None
        for cleavage_row in candidates.itertuples(index=False):
            offset = cleavage_row.source_sequence.find(row["sequence_f5"])
            c_term_position = offset + len(row["sequence_f5"]) + 1
            if cleavage_row.cleavage_position == c_term_position:
                if best_score is None or cleavage_row.cleavage_score > best_score:
                    best_score = cleavage_row.cleavage_score

        if best_score is not None:
            result.at[idx, "netcleave_c_term_match"] = True
            result.at[idx, "netcleave_c_term_score"] = best_score

    return result
