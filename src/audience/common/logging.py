"""One logging format for every job, locally and in CloudWatch."""

from __future__ import annotations

import logging


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes ``time level name: message`` lines to stderr."""
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers and not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
