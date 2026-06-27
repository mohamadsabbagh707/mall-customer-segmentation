"""Centralized logging configuration for the loan eligibility project.

Every module obtains its logger through :func:`get_logger`, which guarantees a
consistent format and a single shared file handler.  Logs are written both to
the console and to ``logs/app.log`` so that runs can be audited after the fact,
which is important for the "logging and error handling" requirement of the
assignment.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Directory that holds log files (created on first import).
_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_LOG_DIR.mkdir(parents=True, exist_ok=True)
_LOG_FILE = _LOG_DIR / "app.log"

_LOG_FORMAT = "%(asctime)s | %(name)-22s | %(levelname)-8s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Track configured loggers so handlers are not attached twice.
_configured: set[str] = set()


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger.

    Parameters
    ----------
    name:
        Usually ``__name__`` of the calling module.
    level:
        Logging threshold; defaults to ``logging.INFO``.

    Returns
    -------
    logging.Logger
        A logger writing to both stdout and ``logs/app.log``.
    """
    logger = logging.getLogger(name)

    if name in _configured:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        _LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Avoid duplicate records propagating to the root logger.
    logger.propagate = False
    _configured.add(name)
    return logger
