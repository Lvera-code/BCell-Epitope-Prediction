#!/usr/bin/env python3
"""CLI orchestrator of the vaccine epitope discovery pipeline.

Three input paths, selected automatically according to the file type
(``src.utils.input_router``) and, for structure input, according to
``Settings.PDB_PROCESSING_MODE``/``--pdb-mode`` (see
``src.engines.engine_registry.active_engines_for``):

    Path 1 (FASTA input):
        Phase 1 (sanitation) -> Phase 2 with BepiPred-3.0 + EpiDope.
    Path 2 (PDB/mmCIF input, PDB_PROCESSING_MODE='structure_only'):
        Phase 1.5 (structure extraction) -> Phase 2 with DiscoTope-3.0 +
        ScanNet ONLY. BepiPred-3.0/EpiDope are never invoked.
    Path 3 (PDB/mmCIF input, PDB_PROCESSING_MODE='structure_and_sequence'):
        Phase 1.5 -> Phase 2 with all 4 engines. The canonical FASTA (ATMSEQ)
        derived in Phase 1.5 is also passed to BepiPred-3.0/EpiDope, EXCEPT
        when it contains non-canonical residues (see ``is_bepipred_compatible``):
        in that case only those two engines are skipped for this run (with a
        clear warning), without stopping the structural engines or the rest of the
        pipeline (BepiPred-3.0 rejects wholesale, exit code 1, any
        character outside the 20 standard amino acids, see
        ``src.utils.fasta_parser``).

From Phase 2 onwards, the rest of the flow is identical for all 3 paths:

    2. Per-residue antigenicity prediction via the engines active for
       this path, EXECUTED LOCALLY (subprocess). Each engine has its own
       auto-cache in ``outputs/``.

    Checkpointing (Phases 3b/4/4b/4c/5/5b/6/6b/6c/7/8): like the Phase 2
    auto-cache, each of these phases saves an ``.inputhash`` sidecar next to its
    final CSV. If a run is interrupted (for example an OOM in Phase 4c) and is
    relaunched with the SAME input and the same parameters, each already
    completed phase is detected by hash and skipped directly to the one that
    failed, instead of recomputing everything from the beginning (see
    ``_load_phase_checkpoint``/``_write_phase_checkpoint``). The process's peak
    resident memory is logged after the heaviest phases (see
    ``_log_peak_memory``), to diagnose in which one an OOM occurred without
    depending on external tools.
    3. Continuous fusion of the per-residue scores of the active engines
       (``src.engines.score_fusion``): the scores are normalized min-max per
       engine (``FUSION_BOUNDS``, clipped to [0,1]) and summed WITHOUT
       weighting, and the regions are extracted from that fused signal using a
       threshold calibrated INDEPENDENTLY for each supported engine
       combination (``FUSION_THRESHOLDS``). Positive residues are grouped by
       pure adjacency and any region shorter than
       ``MIN_FINAL_PEPTIDE_LENGTH`` (9 aa) is discarded. Fusing BEFORE
       thresholding is what lets disagreement between engines count, which the
       previous mechanism (independent per-engine thresholds and a subsequent
       annotated logical union, ``src.engines.consensus``, no longer invoked)
       could not do. The per-engine thresholds are kept as INFORMATIONAL
       arguments only: each engine still reports what it would have called in
       isolation, without that building the fused result. When an antigen does
       not reach ``TARGET_CANDIDATES`` regions above threshold, the result is
       topped up with the best non-overlapping ``FALLBACK_WINDOW`` windows plus
       a reserve of ``RESERVE_EXTRA`` more (column ``candidate_source``), so
       that a candidate later discarded by Phase 4 does not leave the antigen
       without a B-cell block.
    3b. Transmembrane/signal-peptide/intracellular annotation (LOCAL TMbed,
       ``src.engines.tmbed_engine``): it runs on the COMPLETE sequence of
       each accession (not per candidate peptide) and ANNOTATES on the Phase 3
       result (columns ``tmbed_masked``/``tmbed_mask_type``)
       which regions fall inside a transmembrane helix/strand, the
       N-terminal signal peptide or a cytoplasmic stretch, which are in
       principle not accessible to antibodies in the mature, membrane-anchored
       protein. Complete per-residue topology ('i'/'o', inside/outside)
       comes directly from TMbed (``--out-format 1``), without a separate
       subcellular localization tool. This phase NO longer
       excludes candidates (it used to discard end to end any
       accession that is 100% cytoplasmic, such as PSMD7): the publication
       validation over 17 real PDB structures found that TMbed, without
       full-protein/real-membrane context, errs with verifiable frequency on
       isolated fragments (it marks as "intracellular" genuinely
       extracellular domains whose epitope is already corroborated in the
       literature). It reuses the venv/weights already installed for the
       Scipion plugin ``scipion-chem-tmbed`` (sibling repo), without importing
       code from that plugin.
    4. Immunological tolerance filter: local BLASTp against the human
       proteome, discarding high-identity homologues (``src.engines.blast_engine``).
       The resulting 'Safe' peptides feed, in parallel and without
       depending on each other, ALL the following phases (4b, 4c, 5, 5b, 6).
    4b. Allergenicity (LOCAL AlgPred 2.0, ``src.engines.algpred_engine``):
       a safety signal of the sequence itself. It NO longer
       filters the final construct (it used to exclude from the Phase 7 B-cell block
       any sequence marked 'Allergen'): it is now purely
       informative, like 4c/6/6c, annotated in the ``allergen`` column.
    4c. N-glycosylation (LOCAL StackGlyEmbed, ``src.engines.stackglyembed_engine``):
       it scans its own N-X-[S/T] sequons (X != Proline) and evaluates each one
       with an already trained ProteinBERT+ESM-2+ProtT5 stack; informative,
       like 4b.
    5. T-helper (MHC-II) presentation prediction via LOCAL NetMHCIIpan-4.3
       against a panel of 27 reference HLA-DR/DQ/DP alleles
       (IEDB_REFERENCE_PANEL); it reports as a final candidate only the
       "promiscuous" peptides (SB/WB in >= 3 panel alleles IN NORMAL BINDING
       ORIENTATION; alleles that bind only via an inverted register, of lower
       confidence, do not count towards the verdict and are reported
       separately, which is intended to minimize false positives reaching
       synthesis/experimental validation), enriched with their 9 aa binding
       core and their coordinate/origin traceback to the Phase 3 region they
       come from (``src.engines.netmhciipan_engine``).
    5b. Cytotoxic T-cell promiscuity (MHC-I, LOCAL NetMHCpan-4.2,
       ``src.engines.netmhcpan_engine``), parallel to and independent of
       Phase 5 (MHC-II), additionally annotated with C-terminal proteasomal
       cleavage evidence (LOCAL NetCleave, ``src.engines.netcleave_engine``).
    6. Cross-reference with known bnAbs (LOCAL LANL Immunology DB + CATNAP,
       ``src.engines.lanl_catnap_engine``): purely informative, it only
       produces real matches for inputs from the HIV Env family.
    6b. Conservation breadth against a local reference panel (OPTIONAL,
       ``src.engines.conservation_engine``): it only runs when
       ``--conservation-panel`` is passed, and measures how many DISTINCT
       sequences of the panel match each candidate. Purely informative.
    6c. Regions with documented protection/neutralization (LOCAL IEDB,
       ``src.engines.iedb_engine``): a generalization of Phase 6 to
       ANY studied pathogen (561 organisms in the local subset), with the
       same substring overlap mechanism and no filter by
       organism. Purely informative, it always runs. It only applies to
       B-cell candidates (not HTL/CTL, a different recognition mechanism).
    7. Automatic assembly of the multi-epitope construct
       (``src.engines.construct_assembly``): it selects the best
       ``Settings.CONSTRUCT_TOP_N_PER_CLASS`` B-cell/HTL/CTL candidates
       (Phases 4/4b/4c, 5, 5b) and concatenates them with the standard linkers
       of the field (AAY intra-CTL, GPGPG intra-HTL/inter-block, KK intra-B-cell)
       into a single FASTA, with 100% traceable metadata of which peptide/linker
       went to each position.
    8. Check of the assembled construct (allergenicity, AlgPred2, reusing
       Phase 4b; toxicity, LOCAL ToxinPred2; intrinsic antigenicity,
       LOCAL IApred, which replaces VaxiJen, discarded for not being
       local/open source; signal peptide, LOCAL SignalP-6.0): unlike Phases
       4b/4c (per individual peptide), these 4 run on the COMPLETE
       sequence of the Phase 7 construct.

All intermediate artifacts and the final report are saved in
``outputs/``. Depending on the engines each path activates, it requires:
a local installation of BepiPred-3.0 in ``bepipred-3.0b.src/`` and of EpiDope in
``.conda-epidope/``, DiscoTope-3.0 in ``DiscoTope-3.0/`` (environment
``.venv-discotope``) and ScanNet (``.venv-scannet`` or Docker), NCBI BLAST+ with
the human proteome indexed in ``reference_db/``, and NetMHCIIpan-4.3 installed
locally in ``netMHCIIpan-4.3/`` (manual download under a DTU Health Tech
academic licence). See README.md, the Installation section.

Example:
    python pipeline.py --input inputs/sequence.fasta
    python pipeline.py --input inputs/structure.pdb --pdb-mode structure_only
"""

import argparse
import hashlib
import resource
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.config.settings import Settings
from src.engines.bepipred_engine import BepiPredEngine
from src.engines.bepipred_engine import extract_epitopes as extract_bepipred_epitopes
from src.engines.bepipred_engine import ACCESSION_COLUMN as BEPIPRED_ACCESSION_COLUMN
from src.engines.bepipred_engine import RESIDUE_COLUMN_CANDIDATES as BEPIPRED_RESIDUE_CANDIDATES
from src.engines.blast_engine import filter_self_tolerant, print_blast_report, run_blastp_filter
from src.engines.algpred_engine import predict_allergenicity, print_allergenicity_report
from src.engines.score_fusion import fuse_and_extract_regions, print_fusion_table
from src.engines.conservation_engine import print_conservation_report, run_conservation_filter
from src.engines.construct_assembly import (
    assemble_construct,
    print_construct_breakdown,
    print_construct_colored,
    print_multi_accession_warning,
)
from src.engines.iapred_engine import predict_intrinsic_antigenicity, print_iapred_report
from src.engines.discotope_engine import DiscoTopeEngine
from src.engines.discotope_engine import extract_epitopes as extract_discotope_epitopes
from src.engines.discotope_engine import print_epitope_table as print_discotope_epitope_table
from src.engines.engine_registry import ENGINE_REGISTRY, active_engines_for
from src.engines.epidope_engine import EpidopeEngine
from src.engines.epidope_engine import extract_epitopes as extract_epidope_epitopes
from src.engines.epidope_engine import ACCESSION_COLUMN as EPIDOPE_ACCESSION_COLUMN
from src.engines.epidope_engine import RESIDUE_COLUMN as EPIDOPE_RESIDUE_COLUMN
from src.engines.epitope_mapping import build_sequence_lookup, print_epitope_table
from src.engines.iedb_engine import query_iedb_crossref, print_iedb_crossref_report
from src.engines.lanl_catnap_engine import query_bnab_crossref, print_bnab_crossref_report
from src.engines.netcleave_engine import annotate_cterm_cleavage, predict_cleavage
from src.engines.netmhciipan_engine import (
    IEDB_REFERENCE_PANEL,
    build_traceback_report,
    predict_netmhciipan,
    print_th_report,
    print_traceback_table,
    validate_allele_extra,
)
from src.engines.netmhcpan_engine import (
    NETMHCPAN_REFERENCE_PANEL,
    build_traceback_report as build_traceback_report_mhci,
    predict_netmhcpan,
    print_tc_report,
)
from src.engines.population_coverage import annotate_population_coverage
from src.engines.scannet_engine import ScanNetEngine
from src.engines.scannet_engine import extract_epitopes as extract_scannet_epitopes
from src.engines.scannet_engine import print_epitope_table as print_scannet_epitope_table
from src.engines.signalp_engine import predict_signal_peptide, print_signalp_report
from src.engines.stackglyembed_engine import predict_nglycosylation, print_glycosylation_report
from src.engines.tmbed_engine import (
    annotate_overlapping_regions, predict_tm_signal_regions,
    print_masked_regions_report, print_tmbed_regions_report,
)
from src.engines.toxinpred_engine import predict_toxicity, print_toxicity_report
from src.utils.exceptions import PipelineError
from src.utils.fasta_parser import FastaRecord, is_bepipred_compatible, load_and_sanitize, write_fasta
from src.utils.input_router import route_input
from src.utils.logger_config import setup_logger
from src.utils.structure_parser import StructureRecord, parse_structure

logger = setup_logger(__name__)

_SEPARATOR = "=" * 70


def _extra_allele_type(value: str) -> str:
    """Wrapper around ``validate_allele_extra`` for use as an argparse ``type=``.

    EARLY validation: it runs while the arguments are being parsed, before any
    pipeline phase has started. A misspelled allele in ``--extra-allele`` is
    therefore rejected at once with an actionable message, instead of failing
    only at the end of Phase 5 (after BepiPred/EpiDope/BLASTp have run for
    nothing) with a generic ``.xls`` format error. ``argparse`` discards the
    message of a plain ``ValueError`` and replaces it with a generic one
    ("invalid _extra_allele_type value: ..."), so it is translated here into an
    ``ArgumentTypeError``, which does preserve the detailed message from
    ``validate_allele_extra``.
    """
    try:
        return validate_allele_extra(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Define and parse the pipeline's command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="pipeline.py",
        description="Vaccine epitope discovery pipeline "
        "(BepiPred-3.0 + EpiDope + DiscoTope-3.0 + ScanNet + BLASTp + MHC).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to the input file (inside inputs/): either a FASTA or a PDB/mmCIF "
        "structure. The type is detected automatically (see src.utils.input_router).",
    )
    parser.add_argument(
        "--pdb-mode", default=None, choices=["structure_only", "structure_and_sequence"],
        help="One-off override of Settings.PDB_PROCESSING_MODE for this run. Applies only "
        "if --input is a structure (PDB/mmCIF); ignored for FASTA input. If it is not "
        "given, Settings.PDB_PROCESSING_MODE is used.",
    )
    parser.add_argument(
        "--extra-allele", default=None, type=_extra_allele_type,
        help="Extra HLA-DR/DQ/DP allele(s) to append to the default Phase 5 panel "
        "(IEDB_REFERENCE_PANEL, 27 alleles). NetMHCIIpan format, comma separated "
        "without spaces (e.g. 'DRB1_1602' or 'HLA-DQA10501-DQB10201'). Leaving this "
        "flag out requires no other action: the default panel is always evaluated. "
        "The format is validated while this flag is parsed, before any phase runs.",
    )
    parser.add_argument(
        "--output-dir", default=str(Settings.FASTA_OUTPUT_DIR),
        help="Directory where every pipeline result is written.",
    )
    parser.add_argument(
        "--bepipred-threshold", type=float, default=Settings.BEPIPRED_THRESHOLD,
        help="Antigenicity score threshold (BepiPred-3.0) for the sliding epitope window (Phase 3).",
    )
    parser.add_argument(
        "--bepipred-min-length", type=int, default=Settings.BEPIPRED_MIN_EPITOPE_LENGTH,
        help="Minimum length (aa) for a BepiPred-3.0 epitope region not to be discarded (Phase 3).",
    )
    parser.add_argument(
        "--epidope-threshold", type=float, default=Settings.EPIDOPE_THRESHOLD,
        help="Antigenicity score threshold (EpiDope) for the sliding epitope window (Phase 3). "
        "Not comparable in scale to the BepiPred threshold: each engine keeps its own.",
    )
    parser.add_argument(
        "--epidope-min-length", type=int, default=Settings.EPIDOPE_MIN_EPITOPE_LENGTH,
        help="Minimum length (aa) for an EpiDope epitope region not to be discarded (Phase 3).",
    )
    parser.add_argument(
        "--discotope-threshold", type=float, default=Settings.DISCOTOPE_THRESHOLD,
        help="'calibrated_score' threshold (DiscoTope-3.0) for the sliding epitope window "
        "(Phase 3). The default (0.90, 'moderate') is the official level published by the authors; "
        "other documented levels: 0.40 ('low', ~70%% recall) and 1.51 ('higher', more precision).",
    )
    parser.add_argument(
        "--discotope-min-length", type=int, default=Settings.DISCOTOPE_MIN_EPITOPE_LENGTH,
        help="Minimum length (aa) for a DiscoTope-3.0 epitope region not to be discarded (Phase 3).",
    )
    parser.add_argument(
        "--scannet-threshold", type=float, default=None,
        help="Fixed ABSOLUTE 'Binding site probability' threshold (ScanNet) for the sliding "
        "epitope window (Phase 3). ScanNet publishes no official threshold (unlike "
        "DiscoTope-3.0): if this flag is not given (the default), an ADAPTIVE threshold is "
        "used, computed per accession as percentile Settings.SCANNET_THRESHOLD_PERCENTILE (90 by "
        "default) of that specific chain's scores, instead of one universal fixed number.",
    )
    parser.add_argument(
        "--scannet-min-length", type=int, default=Settings.SCANNET_MIN_EPITOPE_LENGTH,
        help="Minimum length (aa) for a ScanNet epitope region not to be discarded (Phase 3).",
    )
    parser.add_argument(
        "--blast-db", default=Settings.BLAST_HUMAN_DB,
        help="Prefix of the local human proteome BLAST database (Phase 4). "
        "Also configurable through the BLAST_HUMAN_DB environment variable.",
    )
    parser.add_argument(
        "--identity-threshold", type=float, default=Settings.BLAST_IDENTITY_THRESHOLD,
        help="Identity percentage (exclusive) above which a peptide is discarded (Phase 4).",
    )
    parser.add_argument(
        "--conservation-panel", default=None,
        help="Path to an UNINDEXED multi-FASTA of reference sequences (other strains/"
        "clades/variants) of the pathogen under analysis, used to annotate conservation "
        "breadth per candidate (Phase 6b, OPTIONAL -- see src.engines.conservation_engine). "
        "It is indexed once with 'makeblastdb' and cached locally by content hash. "
        "If this flag is not given, Phase 6b is skipped entirely (blastp/makeblastdb are "
        "never invoked): no penalty and no new column in the final construct.",
    )
    return parser.parse_args(argv)


def phase_1_sanitization(input_path: Path, output_dir: Path) -> Tuple[List[FastaRecord], Path]:
    """Phase 1 (Route 1, FASTA input): read, validate and sanitize the input FASTA; write a clean copy."""
    print(f"\n{_SEPARATOR}\nPHASE 1 | Sanitization of the input FASTA\n{_SEPARATOR}")

    records = load_and_sanitize(input_path)
    for record in records:
        print(
            f"File: {input_path.name} | Record: {record.accession} | "
            f"Validation: OK | Length: {len(record.sequence)} aa"
        )

    clean_path = output_dir / f"{input_path.stem}_clean.fasta"
    write_fasta(records, clean_path)
    print(f"-> Sanitized FASTA written to: {clean_path}")
    return records, clean_path


def phase_1_5_structure(input_path: Path, output_dir: Path) -> StructureRecord:
    """Phase 1.5 (Routes 2/3, structure input): extract ATMSEQ and the position mapping from the PDB/mmCIF.

    It runs whenever the input is a structure, regardless of
    ``PDB_PROCESSING_MODE`` (see the module docstring): what differs between
    Route 2 and Route 3 is whether the FASTA derived here is passed on to
    Phase 2 for BepiPred-3.0/EpiDope, which ``main()`` decides.
    """
    print(f"\n{_SEPARATOR}\nPHASE 1.5 | Structure extraction (PDB/mmCIF)\n{_SEPARATOR}")

    record = parse_structure(input_path, output_dir)
    print(
        f"File: {input_path.name} | Accession: {record.accession} | "
        f"Chosen chain: {record.chain_id} | ATMSEQ length: {len(record.sequence)} aa"
    )
    print(f"-> Derived FASTA (ATMSEQ) written to: {record.fasta_path}")
    print(f"-> Single-chain PDB written to: {record.chain_pdb_path}")
    print(f"-> Position mapping (PDB <-> derived FASTA) written next to the derived FASTA.")
    return record


def phase_2_antigenicity(
    active_engines: List[str],
    input_stem: str,
    clean_fasta: Optional[Path],
    structure_record: Optional[StructureRecord],
    output_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Phase 2: obtain raw antigenicity scores from each active engine, auto-cached as CSV.

    Args:
        active_engines: Keys of ``ENGINE_REGISTRY`` to run (see
            ``active_engines_for``), in the same order in which ``origin`` is
            later labelled in Phase 3.
        clean_fasta: Sanitized FASTA (Route 1) or FASTA derived from Phase 1.5
            (Route 3). Required if any active engine consumes ``'fasta'``.
        structure_record: Result of Phase 1.5. Required if any active engine
            consumes ``'pdb'``.

    Returns:
        A dictionary ``engine_name -> DataFrame of raw scores``, holding only
        the keys of ``active_engines`` that actually ran.
    """
    print(
        f"\n{_SEPARATOR}\nPHASE 2 | Antigenicity prediction "
        f"({' + '.join(active_engines)}, local execution)\n{_SEPARATOR}"
    )

    raw_dfs: Dict[str, pd.DataFrame] = {}

    if "bepipred" in active_engines:
        raw_dfs["bepipred"] = _cached_raw_scores(
            engine_name="BepiPred-3.0",
            cache_path=output_dir / f"{input_stem}_bepipred_raw.csv",
            raw_artifacts_dir=output_dir / "_bepipred_raw",
            clean_fasta=clean_fasta,
            engine=BepiPredEngine(),
        )
    if "epidope" in active_engines:
        raw_dfs["epidope"] = _cached_raw_scores(
            engine_name="EpiDope",
            cache_path=output_dir / f"{input_stem}_epidope_raw.csv",
            raw_artifacts_dir=output_dir / "_epidope_raw",
            clean_fasta=clean_fasta,
            engine=EpidopeEngine(),
        )
    if "discotope" in active_engines:
        raw_dfs["discotope"] = _cached_structural_raw_scores(
            engine_name="DiscoTope-3.0",
            cache_path=output_dir / f"{input_stem}_discotope_raw.csv",
            raw_artifacts_dir=output_dir / "_discotope_raw",
            structure_record=structure_record,
            engine=DiscoTopeEngine(),
        )
    if "scannet" in active_engines:
        raw_dfs["scannet"] = _cached_structural_raw_scores(
            engine_name="ScanNet",
            cache_path=output_dir / f"{input_stem}_scannet_raw.csv",
            raw_artifacts_dir=output_dir / "_scannet_raw",
            structure_record=structure_record,
            engine=ScanNetEngine(),
        )
    return raw_dfs


def _content_hash(path: Path) -> str:
    """Short (16 hex) hash of the contents of ``path``, used to invalidate stale caches."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _hash_sidecar_path(cache_path: Path) -> Path:
    return cache_path.with_name(cache_path.name + ".inputhash")


def _phase_input_hash(*parts) -> str:
    """Short (16 hex) hash of any combination of DataFrames/values that determine a phase's result.

    This generalizes the auto-cache mechanism of ``_cached_raw_scores``
    (Phase 2, keyed on FILE contents) to the later phases (4/4b/4c/5/5b/6),
    which receive in-memory DataFrames rather than a path: a ``pd.DataFrame``
    is serialized through ``to_csv`` before hashing, and any other type
    (str/float/None) through ``str()``. The order of ``parts`` matters (two
    phases holding the same values in a different order produce different
    hashes), so each caller must be consistent between writing and reading
    its checkpoint.
    """
    pieces = [part.to_csv(index=False) if isinstance(part, pd.DataFrame) else str(part) for part in parts]
    payload = "\x00".join(pieces).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _load_phase_checkpoint(engine_name: str, cache_path: Path, input_hash: str) -> Optional[pd.DataFrame]:
    """Load ``cache_path`` if its hash sidecar matches ``input_hash`` (cache hit); ``None`` otherwise.

    Without this, a crash midway through a long run (an OOM during
    Phase 5b/NetMHCpan, say, after BLAST/AlgPred2/StackGlyEmbed/NetMHCIIpan
    have already run) would force EVERYTHING to be repeated from scratch.
    With this per-phase checkpoint, restarting the same run (same input, same
    parameters) jumps straight to the phase that failed.
    """
    hash_path = _hash_sidecar_path(cache_path)
    if cache_path.is_file() and hash_path.is_file() and hash_path.read_text().strip() == input_hash:
        print(f"[{engine_name}] Checkpoint found at '{cache_path}' (same input as the previous run). The re-run is skipped.")
        return pd.read_csv(cache_path)
    if cache_path.is_file():
        logger.info(
            "[%s] Checkpoint at '%s' is stale (this phase's input changed since it was written): re-running.",
            engine_name, cache_path,
        )
    return None


def _write_phase_checkpoint(cache_path: Path, input_hash: str) -> None:
    _hash_sidecar_path(cache_path).write_text(input_hash)


def _log_peak_memory(phase_name: str) -> None:
    """Log the process's peak RSS (resident memory) up to this point.

    ``resource.getrusage(RUSAGE_SELF).ru_maxrss`` is MONOTONICALLY INCREASING
    (the historical peak of the whole process, not an instantaneous snapshot):
    comparing the value after each phase gives a lower bound on how much
    memory that particular phase consumed (the difference from the previous
    value), which is useful for diagnosing which phase an OOM occurs in
    without needing 'psutil' (not a dependency of this project) or external
    profiling tools. The ``resource`` module is POSIX-only (it does not exist
    on Windows), consistent with the rest of the pipeline, which already
    assumes Linux/WSL2 (venvs with POSIX paths, subprocesses to ELF binaries
    and so on) even though the README does not state so explicitly. On Linux
    ``ru_maxrss`` is reported in KB.
    """
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    logger.info("[RAM] Peak resident memory after %s: %.1f MB", phase_name, peak_kb / 1024)


def _cached_raw_scores(
    engine_name: str, cache_path: Path, raw_artifacts_dir: Path, clean_fasta: Path, engine
) -> pd.DataFrame:
    """Run ``engine`` (a sequence engine) over ``clean_fasta``, auto-cached in ``cache_path`` (CSV).

    The cache is invalidated by CONTENT, not merely by file name:
    ``cache_path`` is accompanied by a ``{cache_path}.inputhash`` sidecar
    holding the hash of the ``clean_fasta`` that produced it. Without this,
    two runs of the SAME input_stem with a different ``clean_fasta``/chain
    (a multi-chain PDB run once with ``PDB_CHAIN_SELECTION_STRATEGY=longest``
    and again with ``explicit``/another chain, for instance) would silently
    reuse the raw CSV of the earlier run, mixing data from one chain with
    data from another without any warning. If the hash does not match (the
    input changed) or the sidecar is missing (a cache from an earlier version
    without this mechanism), it is treated as a cache miss and the engine runs
    again.
    """
    current_hash = _content_hash(clean_fasta)
    hash_path = _hash_sidecar_path(cache_path)

    if cache_path.is_file() and hash_path.is_file() and hash_path.read_text().strip() == current_hash:
        df = pd.read_csv(cache_path)
        print(f"[{engine_name}] Local cache found at '{cache_path}'. The re-run is skipped.")
        print(f"[{engine_name}] Data origin: LOCAL CACHE | Matrix shape: {df.shape}")
        return df

    if cache_path.is_file():
        logger.info(
            "[%s] Cache at '%s' is stale (the input changed in content since it was written, "
            "e.g. a different chain or selection strategy): re-running.",
            engine_name, cache_path,
        )

    df = engine.run([str(clean_fasta)], output_dir=raw_artifacts_dir)[0]

    df.to_csv(cache_path, index=False)
    hash_path.write_text(current_hash)
    print(f"[{engine_name}] Data origin: LOCAL INFERENCE (subprocess) | Matrix shape: {df.shape}")
    print(f"[{engine_name}] -> Raw result cached at: {cache_path} (so later runs are instant)")
    return df


def _cached_structural_raw_scores(
    engine_name: str, cache_path: Path, raw_artifacts_dir: Path, structure_record: StructureRecord, engine
) -> pd.DataFrame:
    """Run ``engine`` (a structural engine) over ``structure_record.chain_pdb_path``, auto-cached.

    Unlike ``_cached_raw_scores`` (sequence engines), this reconciles the
    accession the engine reports (derived from the name of the single-chain
    PDB, ``'{accession}_chain_A'`` for instance) with the real accession
    (``structure_record.accession``) BEFORE caching -- see the ADR in
    ``discotope_engine.py``/``scannet_engine.py``: both engines report
    ``Path(pdb_path).stem`` verbatim, with no business adjustment of their
    own.

    It also checks that the engine returned one row per residue of
    ``structure_record.sequence`` (ATMSEQ): unlike our own
    ``structure_parser``, which keeps EVERY residue of the polymer and uses
    'X' when it cannot resolve a letter, DiscoTope-3.0 silently drops the
    residues its own parser does not recognize (a residue that cannot be
    mapped to the CCD, for instance, yields fewer output rows than input
    residues). The bounds check in ``consensus._warn_if_out_of_bounds`` does
    NOT catch this on its own: it only compares the coordinates of regions
    ALREADY extracted, and if the sequence is short or the score never
    reaches the threshold anywhere, nothing is ever compared. This check is
    earlier and stronger: it fires as soon as the raw scores come back,
    whether or not a region is detected afterwards.
    See also ``_cached_raw_scores``: the cache is likewise invalidated by the
    CONTENT of ``structure_record.chain_pdb_path`` (the
    ``{cache_path}.inputhash`` sidecar), not merely by file name -- the same
    real bug, confirmed with ``chain_pdb_path`` (a run with a different
    ``PDB_CHAIN_SELECTION_STRATEGY`` produces a single-chain PDB with
    different content under the same ``input_stem``).
    """
    current_hash = _content_hash(structure_record.chain_pdb_path)
    hash_path = _hash_sidecar_path(cache_path)

    if cache_path.is_file() and hash_path.is_file() and hash_path.read_text().strip() == current_hash:
        df = pd.read_csv(cache_path)
        print(f"[{engine_name}] Local cache found at '{cache_path}'. The re-run is skipped.")
        print(f"[{engine_name}] Data origin: LOCAL CACHE | Matrix shape: {df.shape}")
        _warn_if_residue_count_mismatch(engine_name, df, structure_record)
        return df

    if cache_path.is_file():
        logger.info(
            "[%s] Cache at '%s' is stale (the single-chain PDB changed in content since it was "
            "written, e.g. a different chain or selection strategy): re-running.",
            engine_name, cache_path,
        )

    df = engine.run([str(structure_record.chain_pdb_path)], output_dir=raw_artifacts_dir)[0]
    df["Accession"] = structure_record.accession
    _warn_if_residue_count_mismatch(engine_name, df, structure_record)

    df.to_csv(cache_path, index=False)
    hash_path.write_text(current_hash)
    print(f"[{engine_name}] Data origin: LOCAL INFERENCE (subprocess) | Matrix shape: {df.shape}")
    print(f"[{engine_name}] -> Raw result cached at: {cache_path} (so later runs are instant)")
    return df


def _warn_if_residue_count_mismatch(engine_name: str, raw_df: pd.DataFrame, structure_record: StructureRecord) -> None:
    """Compare the number of raw rows from a structural engine against len(ATMSEQ).

    See the docstring of ``_cached_structural_raw_scores``. This only logs; it
    does not stop the pipeline. A mismatch means that engine's coordinates may
    not align 1:1 with ``sequence_lookup``/``position_mapping`` for this
    accession, which is useful for diagnosing suspicious results, but there is
    no safe, general way to realign automatically without further information
    (see the ADR in ``consensus.py``).
    """
    expected = len(structure_record.sequence)
    actual = len(raw_df)
    if actual != expected:
        logger.warning(
            "Accession '%s': %s returned %d raw score row(s), but the derived ATMSEQ sequence "
            "has %d residue(s). The engine most likely dropped or added some residue that "
            "its own parser reads differently from structure_parser (unmappable residues, "
            "incomplete backbone, etc.): this engine's coordinates for this accession may "
            "not map 1:1 to the real position in the sequence -- "
            "check it by hand before trusting the regions it reports.",
            structure_record.accession, engine_name, actual, expected,
        )
        print(
            f"[WARNING] {engine_name} returned {actual} row(s) while the ATMSEQ sequence "
            f"has {expected} residue(s) (accession '{structure_record.accession}'): possible "
            "coordinate misalignment, check it by hand."
        )


def _build_full_sequence_lookup(
    raw_dfs: Dict[str, pd.DataFrame], structure_record: Optional[StructureRecord]
) -> Dict[str, str]:
    """Rebuild ``accession -> full sequence`` from the structure or from raw sequence engines.

    For structure input the source is ``StructureRecord.sequence`` (ATMSEQ)
    directly; for sequence engines it is rebuilt from their own raw Phase 2
    scores. Used by Phase 3 (union of merged regions), Phase 3b (TMbed needs
    each accession's full sequence) and Phases 5/5b (T-helper/cytotoxic
    T-cell evaluated over the whole protein, not over the trimmed B-cell
    candidate).
    """
    sequence_lookup: Dict[str, str] = {}
    if structure_record is not None:
        sequence_lookup[structure_record.accession] = structure_record.sequence
    if "epidope" in raw_dfs:
        sequence_lookup.update(
            build_sequence_lookup(raw_dfs["epidope"], accession_col=EPIDOPE_ACCESSION_COLUMN, residue_col_candidates=(EPIDOPE_RESIDUE_COLUMN,))
        )
    if "bepipred" in raw_dfs:
        sequence_lookup.update(
            build_sequence_lookup(raw_dfs["bepipred"], accession_col=BEPIPRED_ACCESSION_COLUMN, residue_col_candidates=BEPIPRED_RESIDUE_CANDIDATES)
        )
    return sequence_lookup


def _full_sequence_parent_df(sequence_lookup: Dict[str, str]) -> pd.DataFrame:
    """Parent table for the Phase 5/5b traceback: one row per accession, full sequence.

    This replaces ``safe_df`` as the parent table of
    ``build_traceback_report``/``build_traceback_report_mhci`` (see the
    docstrings of ``phase_5_th_promiscuity``/``phase_5b_tc_promiscuity``):
    when T-cell epitopes are evaluated over the whole protein there is no
    Phase 3 region from which to inherit ``'{engine}_score'`` columns, so
    ``origin`` is annotated as ``'full_protein'`` to tell it apart from
    the B-cell engine combinations (``'Bp+Ed+Dt+Sn'`` and so on) in the
    traceability tables.
    """
    return pd.DataFrame(
        {
            "accession": list(sequence_lookup.keys()),
            "start": [1] * len(sequence_lookup),
            "sequence": list(sequence_lookup.values()),
            "origin": ["full_protein"] * len(sequence_lookup),
        }
    )


def phase_3_mapping_and_union(
    raw_dfs: Dict[str, pd.DataFrame],
    structure_record: Optional[StructureRecord],
    bepipred_threshold: float,
    bepipred_min_length: int,
    epidope_threshold: float,
    epidope_min_length: int,
    output_dir: Path,
    input_stem: str,
    discotope_threshold: float = Settings.DISCOTOPE_THRESHOLD,
    discotope_min_length: int = Settings.DISCOTOPE_MIN_EPITOPE_LENGTH,
    scannet_threshold: Optional[float] = None,
    scannet_min_length: int = Settings.SCANNET_MIN_EPITOPE_LENGTH,
) -> pd.DataFrame:
    """Phase 3: fuse the continuous scores of the active engines and extract candidate regions.

    This replaces the annotated logical union (engines thresholded
    independently, then joined by overlap -- see ``src.engines.consensus``)
    with a fusion of scores performed BEFORE thresholding
    (``src.engines.score_fusion.fuse_and_extract_regions``): it cuts the
    volume of false positives by about 89% relative to the earlier mechanism
    over the validation panel (see the full ADR in ``score_fusion.py`` and
    the Supplementary Material, Phases 2/3).

    The per-engine thresholds and minimum lengths (``bepipred_threshold``,
    ``epidope_threshold`` and so on) NO LONGER determine which regions
    survive this phase; that decision now rests on the threshold of the fused
    signal, calibrated per engine combination in
    ``score_fusion.FUSION_THRESHOLDS``. They are kept as purely informative
    arguments: for transparency, each engine still reports which regions it
    would have called on its own at its own production threshold (printed to
    the console, not used to build the union).
    ``discotope_threshold``/``scannet_threshold`` follow the same pattern as
    ``bepipred_threshold``/``epidope_threshold``, for that sole informative
    purpose.
    """
    print(
        f"\n{_SEPARATOR}\nPHASE 3 | Score fusion and extraction of candidate regions "
        f"({' + '.join(raw_dfs.keys())})\n{_SEPARATOR}"
    )

    if "bepipred" in raw_dfs:
        print(f"-- BepiPred-3.0, informative only (isolated threshold={bepipred_threshold}, min_len={bepipred_min_length}) --")
        df = extract_bepipred_epitopes(raw_dfs["bepipred"], threshold=bepipred_threshold, min_length=bepipred_min_length)
        print_epitope_table(
            df, empty_message=f"No regions >= {bepipred_min_length} aa with mean score >= {bepipred_threshold} were found."
        )
        df.to_csv(output_dir / f"{input_stem}_bepipred_epitopes.csv", index=False)

    if "epidope" in raw_dfs:
        print(f"\n-- EpiDope, informative only (isolated threshold={epidope_threshold}, min_len={epidope_min_length}) --")
        df = extract_epidope_epitopes(raw_dfs["epidope"], threshold=epidope_threshold, min_length=epidope_min_length)
        print_epitope_table(
            df, empty_message=f"No regions >= {epidope_min_length} aa with mean score >= {epidope_threshold} were found."
        )
        df.to_csv(output_dir / f"{input_stem}_epidope_epitopes.csv", index=False)

    if "discotope" in raw_dfs:
        print(f"\n-- DiscoTope-3.0, informative only (isolated threshold={discotope_threshold} 'calibrated_score', min_len={discotope_min_length}) --")
        df = extract_discotope_epitopes(raw_dfs["discotope"], threshold=discotope_threshold, min_length=discotope_min_length)
        print_discotope_epitope_table(df)
        df.to_csv(output_dir / f"{input_stem}_discotope_epitopes.csv", index=False)

    if "scannet" in raw_dfs:
        scannet_mode_desc = f"fixed threshold={scannet_threshold}" if scannet_threshold is not None else (
            f"adaptive threshold, percentile {Settings.SCANNET_THRESHOLD_PERCENTILE} per accession"
        )
        print(f"\n-- ScanNet, informative only ({scannet_mode_desc}, min_len={scannet_min_length}) --")
        df = extract_scannet_epitopes(raw_dfs["scannet"], threshold=scannet_threshold, min_length=scannet_min_length)
        print_scannet_epitope_table(df)
        df.to_csv(output_dir / f"{input_stem}_scannet_epitopes.csv", index=False)

    print("\n-- Score fusion (threshold calibrated per combination of active engines) --")
    # Full-sequence lookup by accession: a region may exceed the span of any
    # single engine, so the final subsequence is rebuilt from here. Reused
    # verbatim by Phase 3b (TMbed needs the same full sequence).
    sequence_lookup = _build_full_sequence_lookup(raw_dfs, structure_record)

    union_df = fuse_and_extract_regions(raw_dfs, sequence_lookup)
    print_fusion_table(union_df)

    out_path = output_dir / f"{input_stem}_union_epitopes.csv"
    union_df.to_csv(out_path, index=False)
    print(f"-> Merged regions table saved to: {out_path}")
    return union_df


def phase_3b_tm_signal_masking(
    raw_dfs: Dict[str, pd.DataFrame],
    structure_record: Optional[StructureRecord],
    union_df: pd.DataFrame,
    output_dir: Path,
    input_stem: str,
) -> pd.DataFrame:
    """Phase 3b: annotate, in the annotated union, which regions fall inside a TM helix/strand, a signal peptide or an intracellular stretch (TMbed, local).

    Unlike Phases 4b/4c, which evaluate each already-trimmed candidate
    peptide, TMbed runs over the FULL sequence of each accession (see
    ``_build_full_sequence_lookup``): it needs the protein's whole context to
    predict membrane topology correctly, not just the 9+ aa fragment that
    survived Phase 3. The expensive step (ProtT5 inference plus prediction)
    is cached on the CONTENT of the full sequences (``sequence_lookup``) and
    not on ``union_df``: two runs of the same input with different Phase 3
    thresholds (which change which regions appear in ``union_df`` but not the
    full sequences themselves) reuse the same cache of TMbed regions.

    This phase NO LONGER excludes candidates (see the docstring of
    ``src.engines.tmbed_engine``): it annotates
    ``tmbed_masked``/``tmbed_mask_type`` per row and returns the COMPLETE
    union, losing no region. Exclusion is left to informed review rather than
    being automatic.

    Args:
        raw_dfs: Raw Phase 2 scores (the same dict Phase 3 receives), used by
            ``_build_full_sequence_lookup``.
        structure_record: Result of Phase 1.5, or ``None`` for plain FASTA input.
        union_df: Annotated union from Phase 3.
        output_dir: Directory in which to persist the TMbed regions and the
            annotated union.
        input_stem: Name of the input file without its extension.

    Returns:
        The complete ``union_df`` (same number of rows, same order), with the
        new ``tmbed_masked``/``tmbed_mask_type`` columns. If no full sequence
        is available or ``union_df`` is empty, ``union_df`` is returned
        annotated with ``tmbed_masked=False`` on every row (nothing to mark).
    """
    print(f"\n{_SEPARATOR}\nPHASE 3b | Transmembrane/signal peptide/intracellular annotation (local TMbed)\n{_SEPARATOR}")

    sequence_lookup = _build_full_sequence_lookup(raw_dfs, structure_record)
    regions_path = output_dir / f"{input_stem}_tmbed_regions.csv"
    masked_path = output_dir / f"{input_stem}_union_epitopes_masked.csv"

    if not sequence_lookup or union_df.empty:
        print("No full sequence available or the annotated union is empty: Phase 3b is skipped.")
        annotated_df = union_df.copy()
        annotated_df["tmbed_masked"] = False
        annotated_df["tmbed_mask_type"] = pd.NA
        annotated_df.to_csv(masked_path, index=False)
        return annotated_df

    input_hash = _phase_input_hash(
        *(f"{accession}:{sequence}" for accession, sequence in sorted(sequence_lookup.items())),
        Settings.TMBED_MIN_REGION_LENGTH,
    )
    cached_regions = _load_phase_checkpoint("Phase 3b", regions_path, input_hash)
    if cached_regions is not None:
        regions_df = cached_regions
    else:
        regions_df = predict_tm_signal_regions(sequence_lookup, output_dir, filename_prefix=f"{input_stem}_")
        regions_df.to_csv(regions_path, index=False)
        _write_phase_checkpoint(regions_path, input_hash)

    print_tmbed_regions_report(regions_df)

    annotated_df, overlap_df = annotate_overlapping_regions(union_df, regions_df)
    n_masked = len(overlap_df.drop_duplicates(["accession", "start", "end"]))
    if n_masked:
        print(
            f"[WARNING] {n_masked} region(s) of the annotated union flagged for overlapping a "
            "transmembrane helix/strand, a signal peptide or an intracellular stretch (in principle not "
            "accessible to antibodies in the mature/membrane-anchored protein) -- they are NOT excluded, "
            "they go on to Phase 4 annotated for informed review."
        )
        print_masked_regions_report(overlap_df)
    else:
        print("No region of the annotated union overlaps a detected TM/signal peptide region.")

    annotated_df.to_csv(masked_path, index=False)
    print(f"-> Annotated union (with TM/signal flags) saved to: {masked_path}")
    return annotated_df


def phase_4_tolerance(
    union_df: pd.DataFrame,
    blast_db: str,
    identity_threshold: float,
    output_dir: Path,
    input_stem: str,
) -> pd.DataFrame:
    """Phase 4: use local BLASTp to discard peptides of the annotated union with high homology to the human proteome."""
    print(f"\n{_SEPARATOR}\nPHASE 4 | Immune tolerance filter (local BLASTp, threshold={identity_threshold}%)\n{_SEPARATOR}")

    out_path = output_dir / f"{input_stem}_blast_report.csv"

    if union_df.empty:
        print("There are no peptides from the Phase 3 annotated union to analyse.")
        blast_df = union_df.assign(
            blast_task=pd.Series(dtype=str),
            blast_evalue=pd.Series(dtype=float),
            max_pident=pd.Series(dtype=float),
            status=pd.Series(dtype=str),
        )
        blast_df.to_csv(out_path, index=False)
        return blast_df

    input_hash = _phase_input_hash(union_df, blast_db, identity_threshold)
    cached = _load_phase_checkpoint("Phase 4", out_path, input_hash)
    if cached is not None:
        return cached

    blast_df = run_blastp_filter(union_df, db_path=blast_db, identity_threshold=identity_threshold)
    print_blast_report(blast_df)

    blast_df.to_csv(out_path, index=False)
    _write_phase_checkpoint(out_path, input_hash)
    print(f"-> Tolerance report saved to: {out_path}")
    return blast_df


def phase_4b_allergenicity(safe_df: pd.DataFrame, output_dir: Path, input_stem: str) -> pd.DataFrame:
    """Phase 4b: evaluate allergenicity (AlgPred 2.0, local) of the 'Safe' peptides from Phase 4.

    An independent step running in parallel with
    ``phase_5_th_promiscuity``/``phase_5b_tc_promiscuity`` and NOT merged
    with either: allergenicity is a safety property of the sequence itself
    (its potential for IgE-mediated type I reactions), not of any particular
    antigen-presentation route, so it is reported as an independent signal
    with its own output file (``<input_stem>_allergenicity_report.csv``).

    Args:
        safe_df: The same 'Safe' peptides from Phase 4 used by Phases 5/5b.
        output_dir: Directory in which to persist the final report and
            AlgPred2's raw CSV.
        input_stem: Name of the input file without its extension (same purpose
            as in Phases 5/5b: it keeps successive runs from overwriting one
            another).
    """
    print(f"\n{_SEPARATOR}\nPHASE 4b | Allergenicity filter (local AlgPred 2.0)\n{_SEPARATOR}")

    final_path = output_dir / f"{input_stem}_allergenicity_report.csv"

    if safe_df.empty:
        print("There are no 'Safe' peptides coming from Phase 4 to evaluate.")
        empty_df = pd.DataFrame(columns=[
            "sequence", "algpred_score", "algpred_verdict",
            "algpred_ml_score", "algpred_merci_score", "algpred_blast_score",
        ])
        empty_df.to_csv(final_path, index=False)
        return empty_df

    input_hash = _phase_input_hash(safe_df, Settings.ALGPRED_THRESHOLD, Settings.ALGPRED_MODEL)
    cached = _load_phase_checkpoint("Phase 4b", final_path, input_hash)
    if cached is not None:
        return cached

    peptides = safe_df["sequence"].tolist()
    print(f"Peptides to evaluate: {len(peptides)}")

    report = predict_allergenicity(peptides, output_dir, filename_prefix=f"{input_stem}_")
    print_allergenicity_report(report)

    report.to_csv(final_path, index=False)
    _write_phase_checkpoint(final_path, input_hash)
    print(f"-> Allergenicity report saved to: {final_path}")
    return report


def phase_4c_glycosylation(safe_df: pd.DataFrame, output_dir: Path, input_stem: str) -> pd.DataFrame:
    """Phase 4c: evaluate N-glycosylation (StackGlyEmbed, local) of the 'Safe' peptides from Phase 4.

    The same kind of step as Phase 4b: independent, in parallel with Phases
    5/5b, NOT merged with either -- N-glycosylation is a property of the
    sequence itself (a real N-X-[S/T] sequon can alter the folding and
    immunogenicity of the synthesized peptide, whatever the
    antigen-presentation route), with its own output file
    (``<input_stem>_glycosylation_report.csv``).

    Unlike Phase 4b, which evaluates ALL 'Safe' peptides,
    ``predict_nglycosylation`` already skips internally any peptide without a
    single N-X-[S/T] sequon (they produce no rows): the final report may hold
    fewer rows than ``len(safe_df)``, or several rows for one peptide if it
    has more than one candidate sequon.

    Args:
        safe_df: The same 'Safe' peptides from Phase 4 used by Phases 4b/5/5b.
        output_dir: Directory in which to persist the final report and
            StackGlyEmbed's raw CSVs.
        input_stem: Name of the input file without its extension (same purpose
            as in Phase 4b: it keeps successive runs from overwriting one
            another).
    """
    print(f"\n{_SEPARATOR}\nPHASE 4c | N-glycosylation (local StackGlyEmbed)\n{_SEPARATOR}")

    final_path = output_dir / f"{input_stem}_glycosylation_report.csv"

    if safe_df.empty:
        print("There are no 'Safe' peptides coming from Phase 4 to evaluate.")
        empty_df = pd.DataFrame(columns=["sequence", "sequon_position", "stackglyembed_verdict", "stackglyembed_score"])
        empty_df.to_csv(final_path, index=False)
        return empty_df

    input_hash = _phase_input_hash(safe_df)
    cached = _load_phase_checkpoint("Phase 4c", final_path, input_hash)
    if cached is not None:
        return cached

    peptides = safe_df["sequence"].tolist()
    print(f"Peptides to evaluate: {len(peptides)}")

    report = predict_nglycosylation(peptides, output_dir, filename_prefix=f"{input_stem}_")

    if not report.empty:
        print(f"Sequons evaluated: {len(report)} (out of {report['sequence'].nunique()} peptide(s) with >=1 sequon).")
    print_glycosylation_report(report)

    report.to_csv(final_path, index=False)
    _write_phase_checkpoint(final_path, input_hash)
    print(f"-> N-glycosylation report saved to: {final_path}")
    return report


def phase_5_th_promiscuity(
    sequence_lookup: Dict[str, str], output_dir: Path, input_stem: str, allele_extra: str = None,
    blast_db: str = Settings.BLAST_HUMAN_DB, identity_threshold: float = Settings.BLAST_IDENTITY_THRESHOLD,
) -> pd.DataFrame:
    """Phase 5: evaluate T-helper (MHC-II) promiscuity over the FULL sequence of each accession.

    As in Phase 3b/TMbed (see ``_build_full_sequence_lookup``), this runs over
    the whole protein rather than the trimmed B-cell candidates of Phases
    3/4: T-cell epitopes need not lie near a B-cell epitope (the recognition
    mechanisms differ -- MHC presentation versus surface accessibility to
    antibodies), so anchoring the T-cell search to the neighbourhood of a
    B-cell candidate artificially limits where a real binding core may be
    found. Checked against documented T-cell literature (CD8 epitopes with a
    real functional assay): searching the whole protein never loses an epitope
    that was already recovered by evaluating only the B-cell candidate, and it
    widens the search space to the rest of the protein under the same regime
    of evidence (prediction without corroboration, save for the later
    cross-reference in Phases 6/6c).

    The final report (console and ``<input_stem>_final_candidates.csv``) is
    not NetMHCIIpan's raw output: the 'Valid Candidate' rows are enriched
    with their traceback to the accession of origin (through
    ``build_traceback_report`` in ``netmhciipan_engine.py``, needed because in
    protein mode NetMHCIIpan returns cores shorter than the full sequence
    evaluated) and with their 9 aa binding core. Since this does not depend on
    a Phase 3 region, there are no antigenicity ``'{engine}_score'`` columns to
    trace, and ``origin`` is annotated as ``'full_protein'``.

    Args:
        sequence_lookup: ``accession -> full sequence`` (the same table Phase
            3b uses, see ``_build_full_sequence_lookup``).
        output_dir: Directory in which to persist the final report and the raw .xls.
        input_stem: Name of the input file without its extension, used as the
            prefix of ``final_candidates.csv`` and of NetMHCIIpan's raw
            .xls files -- without this prefix, successive runs with different
            inputs would overwrite the same file.
        allele_extra: Additional HLA-DR/DQ/DP allele(s) (NetMHCIIpan format,
            comma-separated without spaces) to append to
            ``IEDB_REFERENCE_PANEL``. They are accepted without breaking the
            default panel.
        blast_db/identity_threshold: The same parameters as Phase 4
            (``--blast-db``/``--identity-threshold``), reused here for the
            self-tolerance recheck over ``sequence_f5`` (see
            ``blast_engine.filter_self_tolerant``): a short dangerous motif
            buried inside the full protein can pass Phase 4's coverage filter
            undetected at that scale.
    """
    allele_panel = f"{IEDB_REFERENCE_PANEL},{allele_extra}" if allele_extra else IEDB_REFERENCE_PANEL
    n_alleles = len(allele_panel.split(","))
    print(f"\n{_SEPARATOR}\nPHASE 5 | T-helper promiscuity (MHC-II, local NetMHCIIpan-4.3, {n_alleles} HLA-DR/DQ/DP allele(s))\n{_SEPARATOR}")

    final_path = output_dir / f"{input_stem}_final_candidates.csv"
    parent_df = _full_sequence_parent_df(sequence_lookup)

    if not sequence_lookup:
        print("No full sequence available to evaluate.")
        traceback_df = build_traceback_report(pd.DataFrame(), parent_df)
        traceback_df.to_csv(final_path, index=False)
        return traceback_df

    input_hash = _phase_input_hash(
        *(f"{accession}:{sequence}" for accession, sequence in sorted(sequence_lookup.items())),
        allele_panel, blast_db, identity_threshold,
    )
    cached = _load_phase_checkpoint("Phase 5", final_path, input_hash)
    if cached is not None:
        return cached

    peptides = list(sequence_lookup.values())
    print(f"Panel HLA-DR: {allele_panel} | Accession(s) to evaluate (full protein): {len(peptides)}")

    report = predict_netmhciipan(peptides, output_dir, allele_panel=allele_panel, filename_prefix=f"{input_stem}_")

    if report.empty:
        print("NetMHCIIpan returned no evaluable results (check the minimum lengths: 9 aa).")
    else:
        print_th_report(report, allele_panel=allele_panel)

    traceback_df = build_traceback_report(report, parent_df)
    traceback_df = filter_self_tolerant(traceback_df, "sequence_f5", db_path=blast_db, identity_threshold=identity_threshold)
    traceback_df = annotate_population_coverage(traceback_df)
    print_traceback_table(traceback_df)

    traceback_df.to_csv(final_path, index=False)
    _write_phase_checkpoint(final_path, input_hash)
    print(f"-> Final report saved to: {final_path}")
    return traceback_df


def phase_5b_tc_promiscuity(
    sequence_lookup: Dict[str, str], output_dir: Path, input_stem: str,
    blast_db: str = Settings.BLAST_HUMAN_DB, identity_threshold: float = Settings.BLAST_IDENTITY_THRESHOLD,
) -> pd.DataFrame:
    """Phase 5b: evaluate cytotoxic T-cell (MHC-I) promiscuity over the FULL sequence of each accession.

    The same criterion of independence from Phases 3/4 as
    ``phase_5_th_promiscuity`` (see its docstring for the full ADR); an
    independent step in parallel with that phase and NOT merged with it:
    these are different antigen-presentation routes (see the ADR in
    ``src/engines/netmhciipan_engine.py`` and the full docstring of
    ``src/engines/netmhcpan_engine.py``). It has its own output file
    (``<input_stem>_final_candidates_mhc1.csv``) so the two tables are not
    mixed.

    It also annotates each candidate with evidence of C-terminal proteasomal
    cleavage (NetCleave, local, see
    ``src.engines.netcleave_engine.annotate_cterm_cleavage``): a peptide may
    bind MHC-I strongly and still never be produced by real antigen
    processing if the proteasome does not cut exactly where its binding core
    ends. This is an extra column of the same report, not a filter --
    NetMHCpan's promiscuity verdict remains the only criterion for
    'Valid Candidate'.

    Args:
        sequence_lookup: ``accession -> full sequence`` (the same table Phase
            5/Phase 3b uses, see ``_build_full_sequence_lookup``).
        output_dir: Directory in which to persist the final report and the raw .xls.
        input_stem: Name of the input file without its extension (same purpose
            as in Phase 5: it keeps successive runs from overwriting one
            another).
        blast_db/identity_threshold: See the docstring of
            ``phase_5_th_promiscuity`` -- the same self-tolerance recheck,
            here over the MHC-I ``sequence_f5``
            (``blast_engine.filter_self_tolerant``).
    """
    n_alleles = len(NETMHCPAN_REFERENCE_PANEL.split(","))
    print(
        f"\n{_SEPARATOR}\nPHASE 5b | Cytotoxic-T promiscuity (MHC-I, local NetMHCpan-4.2, "
        f"{n_alleles} HLA-A/B/C allele(s))\n{_SEPARATOR}"
    )

    final_path = output_dir / f"{input_stem}_final_candidates_mhc1.csv"
    parent_df = _full_sequence_parent_df(sequence_lookup)

    if not sequence_lookup:
        print("No full sequence available to evaluate.")
        traceback_df = build_traceback_report_mhci(pd.DataFrame(), parent_df)
        traceback_df.to_csv(final_path, index=False)
        return traceback_df

    # Unlike Phase 5 (MHC-II, which DOES include 'allele_panel' in its hash),
    # this checkpoint must also include the allele panel: a change to
    # NETMHCPAN_REFERENCE_PANEL in the SOURCE CODE (leaving the input alone)
    # would not invalidate the cache if only ``sequence_lookup`` were hashed,
    # silently serving a report computed against an old panel.
    # NETMHCPAN_REFERENCE_PANEL is not configurable from the CLI (unlike the
    # MHC-II panel, which accepts '--extra-allele'), so including the
    # constant's current value is enough to detect any future change.
    input_hash = _phase_input_hash(
        *(f"{accession}:{sequence}" for accession, sequence in sorted(sequence_lookup.items())),
        NETMHCPAN_REFERENCE_PANEL, blast_db, identity_threshold,
    )
    cached = _load_phase_checkpoint("Phase 5b", final_path, input_hash)
    if cached is not None:
        return cached

    peptides = list(sequence_lookup.values())
    print(f"Panel HLA-A/B/C: {NETMHCPAN_REFERENCE_PANEL} | Accession(s) to evaluate (full protein): {len(peptides)}")

    report = predict_netmhcpan(peptides, output_dir, allele_panel=NETMHCPAN_REFERENCE_PANEL, filename_prefix=f"{input_stem}_")

    if report.empty:
        print("NetMHCpan returned no evaluable results (check the minimum lengths: 8 aa).")
    else:
        print_tc_report(report, allele_panel=NETMHCPAN_REFERENCE_PANEL)

    traceback_df = build_traceback_report_mhci(report, parent_df)
    traceback_df = filter_self_tolerant(traceback_df, "sequence_f5", db_path=blast_db, identity_threshold=identity_threshold)
    traceback_df = annotate_population_coverage(traceback_df)

    if not traceback_df.empty:
        # NetCleave needs the full sequence (not the trimmed 'sequence_f5'), not
        # just the accepted core -- that preserves the real C-terminal flanking
        # context that 'annotate_cterm_cleavage' uses to locate the cleavage site
        # (see its docstring).
        cleavage_df = predict_cleavage(peptides, output_dir, filename_prefix=f"{input_stem}_")
        traceback_df = annotate_cterm_cleavage(traceback_df, cleavage_df)
        n_cterm_match = int(traceback_df["netcleave_c_term_match"].sum())
        print(f"C-terminal cleavage evidence (NetCleave): {n_cterm_match}/{len(traceback_df)} candidate(s).")

    print_traceback_table(traceback_df, require_exact_core=True)

    traceback_df.to_csv(final_path, index=False)
    _write_phase_checkpoint(final_path, input_hash)
    print(f"-> Final MHC-I report saved to: {final_path}")
    return traceback_df


def phase_6_bnab_crossref(safe_df: pd.DataFrame, output_dir: Path, input_stem: str) -> pd.DataFrame:
    """Phase 6: cross-reference the 'Safe' peptides from Phase 4 against known bnAb epitopes (LANL + CATNAP).

    Purely informative: it filters nothing and constrains no earlier or later
    phase (unlike Phases 4/4b/5/5b, there is no 'verdict' here that
    discards candidates). It reports which peptides coincide, by substring
    overlap, with a linear epitope of an already characterized broadly
    neutralizing antibody (see ``src.engines.lanl_catnap_engine``). It only
    produces real matches for proteins of the HIV Env family -- for any other
    input protein an empty report is the EXPECTED result, not a failure.

    Args:
        safe_df: The same 'Safe' peptides from Phase 4 used by Phases 4b/4c/5/5b.
        output_dir: Directory in which to persist the final report.
        input_stem: Name of the input file without its extension (same purpose
            as in Phases 4b/4c: it keeps successive runs from overwriting one
            another).
    """
    print(f"\n{_SEPARATOR}\nPHASE 6 | Cross-reference against known bnAbs (LANL Immunology DB + CATNAP, local)\n{_SEPARATOR}")

    final_path = output_dir / f"{input_stem}_bnab_crossref.csv"

    if safe_df.empty:
        print("There are no 'Safe' peptides coming from Phase 4 to evaluate.")
        empty_df = pd.DataFrame(columns=[
            "sequence", "antibody_name", "epitope_sequence", "match_length", "epitope_name",
            "hxb2_location", "neutralizing", "antibody_type", "subtype", "binding_region",
            "catnap_mean_ic50", "catnap_n_viruses",
        ])
        empty_df.to_csv(final_path, index=False)
        return empty_df

    input_hash = _phase_input_hash(safe_df, Settings.LANL_CATNAP_MIN_OVERLAP)
    cached = _load_phase_checkpoint("Phase 6", final_path, input_hash)
    if cached is not None:
        return cached

    peptides = safe_df["sequence"].tolist()
    print(f"Peptides to evaluate: {len(peptides)}")

    report = query_bnab_crossref(
        peptides,
        Path(Settings.LANL_AB_ALL_PATH),
        catnap_abs_path=Path(Settings.CATNAP_ABS_PATH),
        min_overlap=Settings.LANL_CATNAP_MIN_OVERLAP,
    )

    print_bnab_crossref_report(report, csv_path=final_path)

    report.to_csv(final_path, index=False)
    _write_phase_checkpoint(final_path, input_hash)
    print(f"-> bnAb cross-reference report saved to: {final_path}")
    return report


def phase_6b_conservation(
    safe_df: pd.DataFrame,
    htl_df: pd.DataFrame,
    ctl_df: pd.DataFrame,
    panel_fasta_path: Optional[str],
    output_dir: Path,
    input_stem: str,
) -> Optional[pd.DataFrame]:
    """Phase 6b (OPTIONAL): breadth of conservation against a local reference panel of the pathogen.

    See the full docstring of ``src.engines.conservation_engine`` for the
    rationale and for the breadth metric (how many distinct panel sequences
    are matched, not merely the best hit).

    Unlike Phase 6 (bnAb, which always runs and may legitimately come back
    empty), this phase is SKIPPED ENTIRELY if ``panel_fasta_path`` is
    ``None``: there is no point invoking blastp/makeblastdb without knowing
    what to compare against, and the user does not always have a panel to
    hand.

    It runs over the three groups of SURVIVING candidates (B-cell from
    safe_df, HTL/CTL from Phases 5/5b) BEFORE Phase 7 selects the top N --
    the same moment as Phase 6, not only over the finalists -- so that Phase
    7 remains pure logic (no subprocesses): it receives ``conservation_df``
    already computed, just like ``algpred_df``/``stackgly_df``.

    Args:
        safe_df: 'Safe' B-cell peptides from Phase 4.
        htl_df: Valid MHC-II candidates from Phase 5 (``sequence_f5`` column).
        ctl_df: Valid MHC-I candidates from Phase 5b (``sequence_f5`` column).
        panel_fasta_path: Path to the panel FASTA
            (``args.conservation_panel``), or ``None`` if the user did not
            pass the flag.
        output_dir: Directory in which to persist the combined report.
        input_stem: Name of the input file without its extension.

    Returns:
        A combined DataFrame (``block``/``sequence``/``n_panel_matches``/
        ``n_panel_total``/``conservation_pct``, one row per UNIQUE candidate
        evaluated) to pass on to Phase 7, or ``None`` if the phase was skipped.
    """
    print(f"\n{_SEPARATOR}\nPHASE 6b | Conservation against a reference panel (OPTIONAL)\n{_SEPARATOR}")

    if not panel_fasta_path:
        print("No --conservation-panel: phase skipped (blastp/makeblastdb are not invoked).")
        return None

    final_path = output_dir / f"{input_stem}_conservation_report.csv"

    input_hash = _phase_input_hash(
        safe_df, htl_df, ctl_df, panel_fasta_path, Settings.CONSERVATION_IDENTITY_THRESHOLD
    )
    cached = _load_phase_checkpoint("Phase 6b", final_path, input_hash)
    if cached is not None:
        return cached

    frames = []
    if not safe_df.empty:
        bcell_in = safe_df[["sequence"]].drop_duplicates().reset_index(drop=True)
        # detect_terminal_trim=True ONLY here: only a B-cell candidate can come
        # from a crystallized construct with a non-native tail (see the ADR in
        # conservation_engine.py) -- HTL/CTL below leave it at False.
        bcell_out = run_conservation_filter(bcell_in, panel_fasta_path, detect_terminal_trim=True)
        bcell_out.insert(0, "block", "B-cell")
        frames.append(bcell_out)
    if not htl_df.empty:
        htl_in = htl_df[["sequence_f5"]].rename(columns={"sequence_f5": "sequence"}).drop_duplicates().reset_index(drop=True)
        htl_out = run_conservation_filter(htl_in, panel_fasta_path)
        htl_out.insert(0, "block", "HTL")
        frames.append(htl_out)
    if not ctl_df.empty:
        ctl_in = ctl_df[["sequence_f5"]].rename(columns={"sequence_f5": "sequence"}).drop_duplicates().reset_index(drop=True)
        ctl_out = run_conservation_filter(ctl_in, panel_fasta_path)
        ctl_out.insert(0, "block", "CTL")
        frames.append(ctl_out)

    if not frames:
        print("No B-cell/HTL/CTL candidate available to evaluate conservation.")
        report = pd.DataFrame(columns=["block", "sequence", "n_panel_matches", "n_panel_total", "conservation_pct"])
        report.to_csv(final_path, index=False)
        return report

    report = pd.concat(frames, ignore_index=True)
    print_conservation_report(report)

    report.to_csv(final_path, index=False)
    _write_phase_checkpoint(final_path, input_hash)
    print(f"-> Conservation report saved to: {final_path}")
    return report


def phase_6c_iedb_regions(safe_df: pd.DataFrame, output_dir: Path, input_stem: str) -> pd.DataFrame:
    """Phase 6c: cross-reference the 'Safe' peptides from Phase 4 against IEDB regions with documented protection/neutralization.

    A generalization of Phase 6 (LANL/CATNAP, specific to HIV Env) to ANY
    pathogen under study: the same mechanism (substring overlap, with no
    filter by organism -- the match already acts as an implicit filter), but
    against the local subset of IEDB (561 distinct organisms). See the full
    docstring of ``src.engines.iedb_engine`` for that source's filtering
    criterion.

    Purely informative: it discards no candidate and constrains no other
    phase. It ALWAYS runs (unlike Phase 6b/conservation, which requires a
    panel supplied by the user) -- an empty report is a valid result, not a
    failure, for any pathogen without documented overlapping epitopes.

    Args:
        safe_df: The same 'Safe' peptides from Phase 4 used by Phases 4b/4c/5/5b/6.
        output_dir: Directory in which to persist the final report.
        input_stem: Name of the input file without its extension.
    """
    print(f"\n{_SEPARATOR}\nPHASE 6c | Regions with documented protection/neutralization (IEDB, local)\n{_SEPARATOR}")

    final_path = output_dir / f"{input_stem}_iedb_crossref.csv"

    if safe_df.empty:
        print("There are no 'Safe' peptides coming from Phase 4 to evaluate.")
        empty_df = pd.DataFrame(columns=[
            "sequence", "epitope_sequence", "match_length", "source_organism",
            "response_measured", "qualitative_measure", "method", "host", "pmid",
        ])
        empty_df.to_csv(final_path, index=False)
        return empty_df

    input_hash = _phase_input_hash(safe_df, Settings.IEDB_MIN_OVERLAP)
    cached = _load_phase_checkpoint("Phase 6c", final_path, input_hash)
    if cached is not None:
        return cached

    peptides = safe_df["sequence"].tolist()
    print(f"Peptides to evaluate: {len(peptides)}")

    report = query_iedb_crossref(
        peptides, Path(Settings.IEDB_BCELL_REFERENCE_PATH), min_overlap=Settings.IEDB_MIN_OVERLAP,
    )

    print_iedb_crossref_report(report, csv_path=final_path)

    report.to_csv(final_path, index=False)
    _write_phase_checkpoint(final_path, input_hash)
    print(f"-> Documented regions report (IEDB) saved to: {final_path}")
    return report


def phase_7_construct_assembly(
    safe_df: pd.DataFrame,
    algpred_df: pd.DataFrame,
    stackgly_df: pd.DataFrame,
    htl_df: pd.DataFrame,
    ctl_df: pd.DataFrame,
    output_dir: Path,
    input_stem: str,
    conservation_df: Optional[pd.DataFrame] = None,
    iedb_df: Optional[pd.DataFrame] = None,
    blast_db: str = Settings.BLAST_HUMAN_DB,
    identity_threshold: float = Settings.BLAST_IDENTITY_THRESHOLD,
) -> Tuple[str, pd.DataFrame]:
    """Phase 7: automatically assemble the multi-epitope construct from the final candidates.

    See the full docstring of ``src.engines.construct_assembly`` for the
    top-N selection rules and the linkers used. ALMOST internal (see the
    module docstring): it selects, concatenates and persists the construct's
    FASTA plus its traceability metadata, which Phase 8 consumes.

    Args:
        safe_df: 'Safe' B-cell peptides from Phase 4.
        algpred_df: Per-peptide allergenicity report from Phase 4b.
        stackgly_df: Per-sequon N-glycosylation report from Phase 4c.
        htl_df: Valid MHC-II candidates from Phase 5 (with traceback).
        ctl_df: Valid MHC-I candidates from Phase 5b (with traceback and the
            NetCleave annotation).
        output_dir: Directory in which to persist the construct's FASTA and
            its metadata.
        input_stem: Name of the input file without its extension.
        conservation_df: OPTIONAL report from Phase 6b (``None`` if the user
            did not pass ``--conservation-panel``) -- it only annotates
            ``conservation_pct`` in the metadata and does not change the
            selection.
        iedb_df: Report from Phase 6c (``src.engines.iedb_engine``, always
            runs) -- it only annotates ``documented_region`` on B-cell
            candidates and does not change the selection. See Phase 6c for
            why it does not apply to HTL/CTL.
        blast_db/identity_threshold: The same parameters as Phases 4/5/5b, for
            the self-tolerance recheck over the B-cell candidate ALREADY
            trimmed/extended (see ``blast_engine.filter_self_tolerant`` and
            ``construct_assembly._select_bcell_candidates``).

    Returns:
        The tuple ``(construct_sequence, metadata_df)``.
        ``construct_sequence == ""`` if no class contributed any candidate
        (nothing to assemble).
    """
    print(f"\n{_SEPARATOR}\nPHASE 7 | Automatic assembly of the multi-epitope construct\n{_SEPARATOR}")

    fasta_path = output_dir / f"{input_stem}_construct.fasta"
    metadata_path = output_dir / f"{input_stem}_construct_metadata.csv"

    input_hash = _phase_input_hash(
        safe_df, algpred_df, stackgly_df, htl_df, ctl_df,
        Settings.CONSTRUCT_TOP_N_PER_CLASS, Settings.CONSTRUCT_BCELL_MAX_LENGTH,
        Settings.CONSTRUCT_BCELL_FLANK_THRESHOLD, Settings.CONSTRUCT_BCELL_FLANK_PADDING,
        blast_db, identity_threshold,
        conservation_df if conservation_df is not None else "no-conservation-panel",
        iedb_df,
    )
    cached_metadata = _load_phase_checkpoint("Phase 7", metadata_path, input_hash)
    if cached_metadata is not None:
        cached_sequence = "".join(cached_metadata["sequence"]) if not cached_metadata.empty else ""
        if cached_sequence:
            print(f"Construct assembled: {len(cached_sequence)} aa.")
            print()
            print_construct_breakdown(cached_metadata)
            print()
            print(f">{input_stem}_construct")
            print_construct_colored(cached_metadata)
            print_multi_accession_warning(cached_metadata)
        return cached_sequence, cached_metadata

    construct_sequence, metadata_df = assemble_construct(
        safe_df, algpred_df, stackgly_df, htl_df, ctl_df, output_dir=output_dir, input_stem=input_stem,
        conservation_df=conservation_df, iedb_df=iedb_df,
        blast_db=blast_db, identity_threshold=identity_threshold,
    )

    if not construct_sequence:
        print("No B-cell/HTL/CTL candidate available: there is nothing to assemble.")
        metadata_df.to_csv(metadata_path, index=False)
        fasta_path.write_text("")
        return construct_sequence, metadata_df

    n_bcell = int((metadata_df["block"] == "B-cell").sum())
    n_htl = int((metadata_df["block"] == "HTL").sum())
    n_ctl = int((metadata_df["block"] == "CTL").sum())
    print(f"Construct assembled: {len(construct_sequence)} aa ({n_bcell} B-cell + {n_htl} HTL + {n_ctl} CTL, "
          f"top-{Settings.CONSTRUCT_TOP_N_PER_CLASS} per class).")
    print()
    print_construct_breakdown(metadata_df)
    print()
    print(f">{input_stem}_construct")
    print_construct_colored(metadata_df)
    print_multi_accession_warning(metadata_df)

    fasta_path.write_text(f">{input_stem}_construct\n{construct_sequence}\n")
    metadata_df.to_csv(metadata_path, index=False)
    _write_phase_checkpoint(metadata_path, input_hash)
    print(f"-> Construct saved to: {fasta_path}")
    print(f"-> Traceability metadata saved to: {metadata_path}")
    return construct_sequence, metadata_df


def phase_8_construct_check(construct_sequence: str, output_dir: Path, input_stem: str) -> pd.DataFrame:
    """Phase 8: allergenicity/toxicity/antigenicity/signal-peptide check of the ASSEMBLED construct.

    Unlike Phases 4b/4c (per individual peptide, before it is even known
    which ones end up in the construct), this phase runs over the FULL
    sequence of the Phase 7 construct -- it covers the evaluation at the
    level of the assembled construct that Phase 4b, being per-peptide, cannot
    cover on its own.

    Four independent engines, each informative (none filters or aborts the
    pipeline; the user decides what to do with the result): AlgPred2
    (allergenicity, REUSING the Phase 4b engine, with no new installation),
    ToxinPred2 (toxicity, recommended by the Raghava group themselves for
    full-length proteins, unlike ToxinPred3.0, which is intended for short
    peptides), IApred (intrinsic antigenicity of the full sequence, a
    replacement for VaxiJen, which was ruled out as not open source and
    without a local standalone/API) and SignalP-6.0 (N-terminal signal
    peptide: a standard fusion construct for recombinant expression should
    not have one predicted).

    Args:
        construct_sequence: Sequence of the construct assembled in Phase 7.
            Empty -> empty DataFrame.
        output_dir: Directory in which to persist the final report and each
            engine's raw CSV/TXT.
        input_stem: Name of the input file without its extension.

    Returns:
        A single-row DataFrame (the construct) with the columns of the four
        engines combined, or empty if ``construct_sequence`` is empty.
    """
    print(f"\n{_SEPARATOR}\nPHASE 8 | Check of the assembled construct (allergenicity/toxicity/antigenicity/signal peptide)\n{_SEPARATOR}")

    final_path = output_dir / f"{input_stem}_construct_check.csv"

    if not construct_sequence:
        print("There is no assembled construct (Phase 7) to evaluate.")
        # The three toxicity evidence columns exist only in hybrid mode (see
        # toxinpred_engine.py), so the empty DataFrame has to honour the same
        # contract as the populated one, or the CSV schema would depend on
        # whether there was a construct at all.
        toxinpred_columns = ["toxinpred_score", "toxinpred_verdict"]
        if Settings.TOXINPRED2_MODEL == 2:
            toxinpred_columns += ["toxinpred_ml_score", "toxinpred_merci_score", "toxinpred_blast_score"]
        empty_df = pd.DataFrame(columns=[
            "sequence", "algpred_score", "algpred_verdict",
            "algpred_ml_score", "algpred_merci_score", "algpred_blast_score",
            *toxinpred_columns,
            "iapred_score", "iapred_category",
            "signalp_prediction", "signalp_prob_other", "signalp_prob_sp", "signalp_cs_position",
        ])
        empty_df.to_csv(final_path, index=False)
        return empty_df

    input_hash = _phase_input_hash(
        construct_sequence, Settings.ALGPRED_THRESHOLD, Settings.ALGPRED_MODEL,
        Settings.TOXINPRED2_THRESHOLD, Settings.TOXINPRED2_MODEL,
    )
    cached = _load_phase_checkpoint("Phase 8", final_path, input_hash)
    if cached is not None:
        return cached

    print(f"Construct to evaluate: {len(construct_sequence)} aa")
    sequences = [construct_sequence]

    print("\n-- Allergenicity (AlgPred2) --")
    algpred_df = predict_allergenicity(sequences, output_dir, filename_prefix=f"{input_stem}_construct_")
    print_allergenicity_report(algpred_df, show_sequence=False)

    print("\n-- Toxicity (ToxinPred2) --")
    toxinpred_df = predict_toxicity(sequences, output_dir, filename_prefix=f"{input_stem}_construct_")
    print_toxicity_report(toxinpred_df)

    print("\n-- Antigenicity (IApred) --")
    iapred_df = predict_intrinsic_antigenicity(sequences, output_dir, filename_prefix=f"{input_stem}_construct_")
    print_iapred_report(iapred_df)

    print("\n-- Signal peptide (SignalP-6.0) --")
    signalp_df = predict_signal_peptide(sequences, output_dir, filename_prefix=f"{input_stem}_construct_")
    print_signalp_report(signalp_df)

    combined = algpred_df.merge(toxinpred_df, on="sequence").merge(iapred_df, on="sequence").merge(signalp_df, on="sequence")

    combined.to_csv(final_path, index=False)
    _write_phase_checkpoint(final_path, input_hash)
    print(f"\n-> Construct check report saved to: {final_path}")
    return combined


def _resolve_active_engines_and_inputs(
    input_path: Path, output_dir: Path, pdb_mode_override: Optional[str]
) -> Tuple[List[str], Optional[Path], Optional[StructureRecord]]:
    """Route ``input_path``, run Phase 1 or Phase 1.5 as appropriate, and resolve the active engines.

    This encapsulates the route-selection logic (1/2/3) described in the
    module docstring, including Route 3's non-fatal gate (non-canonical
    residues in the derived FASTA -> BepiPred-3.0/EpiDope are excluded for
    this run only, without stopping the rest of the pipeline).

    Returns:
        The tuple ``(active_engines, clean_fasta, structure_record)``. Exactly
        one of ``clean_fasta``/``structure_record`` is non-``None`` according
        to the type of input detected (``structure_record`` on Routes 2 and 3,
        ``clean_fasta`` whenever any sequence engine is active).
    """
    routed = route_input(input_path)

    if routed.input_type == "fasta":
        _, clean_fasta = phase_1_sanitization(input_path, output_dir)
        return active_engines_for("fasta", None), clean_fasta, None

    structure_record = phase_1_5_structure(input_path, output_dir)
    pdb_mode = pdb_mode_override or Settings.PDB_PROCESSING_MODE
    active_engines = active_engines_for("structure", pdb_mode)

    clean_fasta: Optional[Path] = None
    if pdb_mode == "structure_and_sequence":
        compatible, invalid_chars = is_bepipred_compatible(structure_record.sequence)
        if compatible:
            clean_fasta = structure_record.fasta_path
        else:
            logger.warning(
                "Accession '%s': %d non-canonical residue(s) (%s) in the FASTA derived from the "
                "structure -- BepiPred-3.0/EpiDope are excluded from this run.",
                structure_record.accession, len(invalid_chars), invalid_chars,
            )
            print(
                f"[WARNING] The ATMSEQ sequence derived from '{input_path.name}' has "
                f"{len(invalid_chars)} non-canonical residue(s) ({invalid_chars}): BepiPred-3.0/EpiDope "
                "are skipped for this run (BepiPred-3.0 rejects them outright). "
                "DiscoTope-3.0/ScanNet run as usual, they work straight on the PDB."
            )
            active_engines = [
                key for key in active_engines if ENGINE_REGISTRY[key][1] != "fasta"
            ]

    return active_engines, clean_fasta, structure_record


def main(argv: List[str] = None) -> int:
    """Entry point: route the input, run the corresponding phases and translate errors."""
    args = parse_args(argv)
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        active_engines, clean_fasta, structure_record = _resolve_active_engines_and_inputs(
            input_path, output_dir, args.pdb_mode
        )

        raw_dfs = phase_2_antigenicity(active_engines, input_path.stem, clean_fasta, structure_record, output_dir)
        _log_peak_memory("Phase 2 (antigenicity)")

        union_df = phase_3_mapping_and_union(
            raw_dfs, structure_record,
            args.bepipred_threshold, args.bepipred_min_length,
            args.epidope_threshold, args.epidope_min_length,
            output_dir, input_path.stem,
            discotope_threshold=args.discotope_threshold, discotope_min_length=args.discotope_min_length,
            scannet_threshold=args.scannet_threshold, scannet_min_length=args.scannet_min_length,
        )
        masked_union_df = phase_3b_tm_signal_masking(
            raw_dfs, structure_record, union_df, output_dir, input_path.stem
        )
        blast_df = phase_4_tolerance(
            masked_union_df, args.blast_db, args.identity_threshold, output_dir, input_path.stem
        )
        safe_df = blast_df[blast_df["status"] == "Safe"] if not blast_df.empty else blast_df
        algpred_df = phase_4b_allergenicity(safe_df, output_dir, input_path.stem)
        _log_peak_memory("Phase 4b (allergenicity)")
        stackgly_df = phase_4c_glycosylation(safe_df, output_dir, input_path.stem)
        _log_peak_memory("Phase 4c (N-glycosylation, StackGlyEmbed -- 3 heavy models)")
        sequence_lookup = _build_full_sequence_lookup(raw_dfs, structure_record)
        htl_df = phase_5_th_promiscuity(
            sequence_lookup, output_dir, input_path.stem, allele_extra=args.extra_allele,
            blast_db=args.blast_db, identity_threshold=args.identity_threshold,
        )
        ctl_df = phase_5b_tc_promiscuity(
            sequence_lookup, output_dir, input_path.stem,
            blast_db=args.blast_db, identity_threshold=args.identity_threshold,
        )
        _log_peak_memory("Phase 5b (MHC-I + NetCleave)")
        phase_6_bnab_crossref(safe_df, output_dir, input_path.stem)
        conservation_df = phase_6b_conservation(
            safe_df, htl_df, ctl_df, args.conservation_panel, output_dir, input_path.stem
        )
        iedb_df = phase_6c_iedb_regions(safe_df, output_dir, input_path.stem)
        construct_sequence, _ = phase_7_construct_assembly(
            safe_df, algpred_df, stackgly_df, htl_df, ctl_df, output_dir, input_path.stem,
            conservation_df=conservation_df, iedb_df=iedb_df,
            blast_db=args.blast_db, identity_threshold=args.identity_threshold,
        )
        phase_8_construct_check(construct_sequence, output_dir, input_path.stem)
        _log_peak_memory("Phase 8 (construct check -- SignalP-6.0 is the heaviest)")
    except PipelineError as exc:
        logger.error("Pipeline stopped: %s", exc)
        print(f"\n[FATAL ERROR] {exc}")
        return 1
    except FileNotFoundError as exc:
        logger.error("File not found: %s", exc)
        print(f"\n[FATAL ERROR] {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - last barrier: never leave a raw traceback in front of the user
        logger.exception("Unexpected error while the pipeline was running.")
        print(f"\n[UNEXPECTED ERROR] {type(exc).__name__}: {exc}")
        return 1

    print(f"\n{_SEPARATOR}\nPIPELINE COMPLETE\n{_SEPARATOR}")
    print(f"All results were saved to: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
