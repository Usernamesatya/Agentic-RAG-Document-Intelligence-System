"""
utils/logger.py
---------------
Structured JSON logging using structlog.
Production mein logs ko easily parse kiya ja sakta hai
(Azure Log Analytics, ELK, Datadog, etc.)
"""

import logging
import structlog
from src.utils.config import get_settings

settings = get_settings()


def setup_logging():
    """Logging pipeline configure karta hai."""
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),   # JSON format for prod
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
    )


def get_logger(name: str):
    """Named logger return karta hai."""
    setup_logging()
    return structlog.get_logger(name)
