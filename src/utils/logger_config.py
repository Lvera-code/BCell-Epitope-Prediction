"""Centralized configuration of the pipeline's logging system.

It provides a formal logger (console + rotating file) for each module, avoiding
duplicated handlers on repeated executions within the same process.
"""

import logging
import logging.handlers
from pathlib import Path

LOG_DIR: Path = Path("logs")
LOG_FILE: Path = LOG_DIR / "hts_pipeline.log"
MAX_BYTES: int = 5 * 1024 * 1024
BACKUP_COUNT: int = 3


def setup_logger(name: str = "HTS_Pipeline") -> logging.Logger:
    """Create or retrieve a formal logger with dual output (console plus a rotating file).

    Args:
        name: The logger's hierarchical name. Using the calling module's
            ``__name__`` is recommended, so the log's module column is accurate.

    Returns:
        A ``logging.Logger`` instance configured idempotently.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)-28s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # Console: WARNING and above only. INFO messages (the subprocess
        # commands run, the detail of each phase) stay in the log file alone, so
        # as not to saturate the pipeline's normal output.
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.WARNING)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            file_handler = logging.handlers.RotatingFileHandler(
                LOG_FILE, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError:
            logger.warning(
                "The rotating log file at '%s' could not be initialized. "
                "Execution carries on with console output only.",
                LOG_FILE,
            )

        logger.propagate = False

    return logger
