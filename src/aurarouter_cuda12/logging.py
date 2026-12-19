"""Logging helper for the AuraRouter CUDA 12.4 backend."""

from __future__ import annotations

import logging

from aurarouter.backend_runtime import get_backend_logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger prefixed with the AuraRouter backend CUDA12 namespace."""
    suffix = f"CUDA12.{name}" if name else "CUDA12"
    return get_backend_logger(suffix)
