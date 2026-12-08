"""Hierarchy of pipeline-specific exceptions for flow control.
"""


class PipelineError(Exception):
    """Base class for every controlled error of the pipeline."""


class InvalidSequenceError(PipelineError):
    """An individual FASTA sequence has invalid residues or insufficient length.

    This error is recoverable at record level: the sanitization module catches it
    internally and discards the affected sequence alone, without stopping the batch.
    """


class FastaFormatError(PipelineError):
    """The input FASTA file does not meet the minimum syntax (no '>' headers).

    This is a fatal error: it stops the pipeline before any phase begins.
    """


class ModelLoadError(PipelineError):
    """A fatal failure loading an inference engine's weights, tokenizer or architecture.

    It covers both loading ESM-2 from the HuggingFace Hub or the local cache and
    loading the trained weights of the antigenicity 1D-CNN. It stops the pipeline.
    """


class EngineExecutionError(PipelineError):
    """An error during a batch's inference computation (forward pass, subprocess).

    Recoverable at batch level: it is logged and propagated so the orchestrator can
    decide whether to continue with the remaining batches or abort.
    """


class CLIWrapperError(EngineExecutionError):
    """A failure specific to the decoupled subprocess execution (CLIWrapperEngine).

    It covers non-zero exit codes, timeouts and unparseable output from the external
    binary (``bepipred-cli``, for instance).
    """


class BepiPredExecutionError(EngineExecutionError):
    """A failure running BepiPred-3.0 locally (Phase 2, through a subprocess).

    It covers both a missing local installation (the source package under a
    DTU Health Tech academic licence not having been downloaded, see
    ``Settings.BEPIPRED_DOWNLOAD_URL``) and failures of the subprocess itself
    (a non-zero exit code, a timeout, an unexpected output format),
    translated into an actionable message rather than a ``FileNotFoundError``
    or a raw ``subprocess`` traceback.
    """


class EpidopeExecutionError(EngineExecutionError):
    """A failure running EpiDope locally (Phase 2, through subprocess/conda run).

    It covers both a missing dedicated conda environment (an open-source MIT
    package, see ``Settings.EPIDOPE_DOWNLOAD_URL``) and failures of the
    subprocess itself (a non-zero exit code, a timeout, an unexpected output
    format), translated into an actionable message rather than a
    ``FileNotFoundError`` or a raw ``subprocess`` traceback.
    """


class DatasetPrepError(PipelineError):
    """A failure during curation of the training dataset (IEDB/UniProt).

    It covers unrecoverable network errors after retries are exhausted, and API
    responses with too little data to curate a balanced dataset.
    """


class BlastExecutionError(EngineExecutionError):
    """A failure running the immunological tolerance filter (Phase 4, local BLASTp).

    It covers a 'blastp' binary missing from the PATH, a local database not found
    (a human proteome not indexed with makeblastdb) and failures of the process
    itself (a non-zero exit code, a timeout).
    """


class ImmunogenicityExecutionError(EngineExecutionError):
    """A failure running the T-helper MHC-II presentation prediction (Phase 5).

    It covers a missing local installation of NetMHCIIpan-4.3 (a package
    under a DTU Health Tech academic licence not having been
    downloaded/installed, see ``Settings.NETMHCIIPAN_DOWNLOAD_URL``),
    failures of the subprocess itself (a non-zero exit code, a timeout) and
    an unexpected .xls output format.
    """


class DiscoTopeExecutionError(EngineExecutionError):
    """A failure running DiscoTope-3.0 locally (Phase 2, structural engine).

    It covers a missing or incomplete ``.venv-discotope`` environment,
    ESM-IF1 weights not being cached (see
    ``Settings.DISCOTOPE_WEIGHTS_CACHE_DIR``) and failures of the subprocess
    itself (a non-zero exit code, a timeout, an unexpected output format),
    translated into an actionable message.
    """


class ScanNetExecutionError(EngineExecutionError):
    """A failure running ScanNet locally (Phase 2, structural engine).

    It covers both runtimes (``Settings.SCANNET_RUNTIME``): a missing
    ``.venv-scannet`` environment for the ``venv`` runtime, or a missing
    Docker daemon or image for the ``docker`` runtime. It also covers
    failures of the process itself (a non-zero exit code, a timeout, an
    unexpected output format).
    """


class StructureParsingError(PipelineError):
    """A failure parsing an input structure (PDB/mmCIF) in Phase 1.5.

    It covers corrupt files and files without valid syntax, the absence of any
    protein chain with at least one valid amino acid residue in the structure,
    and failures resolving the configured chain selection strategy
    (``Settings.PDB_CHAIN_SELECTION_STRATEGY``). It is fatal: there is no safe
    way to continue without a valid reference chain.
    """


class InputRoutingError(PipelineError):
    """A failure determining an input file's type, or an unsupported combination.

    It covers both a file whose type (FASTA versus structure) cannot be
    determined with confidence from its extension or its content, and an
    ``input_type``/``PDB_PROCESSING_MODE`` combination with no engines defined
    in ``ENGINE_REGISTRY`` (see
    ``src.engines.engine_registry.active_engines_for``). It is fatal: it stops
    the pipeline before any phase runs.
    """
