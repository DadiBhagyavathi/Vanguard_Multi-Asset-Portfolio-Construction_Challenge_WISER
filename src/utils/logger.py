"""
Logger
======
Centralized logging configuration using loguru.
All modules should import `logger` from this module rather than
configuring their own loggers.

Usage:
    from src.utils.logger import logger
    logger.info("QAOA optimization started with p={}", p_layers)
"""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

# Remove default handler
logger.remove()

# Console handler — INFO and above
logger.add(
    sys.stdout,
    level="INFO",
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>",
    colorize=True,
)

# File handler — DEBUG and above, rotated daily
_log_dir = Path("logs")
_log_dir.mkdir(exist_ok=True)

logger.add(
    _log_dir / "quantum_portfolio_{time:YYYY-MM-DD}.log",
    level="DEBUG",
    rotation="1 day",
    retention="7 days",
    compression="zip",
)

__all__ = ["logger"]
