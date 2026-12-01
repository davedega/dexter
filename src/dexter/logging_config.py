"""Application logging configuration."""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging() -> Path:
    """Write application logs to a bounded file under the working directory."""
    log_path = Path(os.getenv("DEXTER_LOG_FILE", "logs/dexter.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)

    log_format = "%(asctime)s %(levelname)s %(name)s %(message)s"
    formatter = logging.Formatter(log_format)
    logging.basicConfig(level=logging.INFO, format=log_format)
    logger = logging.getLogger("dexter")
    logger.setLevel(logging.INFO)
    if not any(getattr(handler, "_dexter_file_handler", False) for handler in logger.handlers):
        handler = RotatingFileHandler(
            log_path,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(formatter)
        handler._dexter_file_handler = True
        logger.addHandler(handler)

    return log_path
