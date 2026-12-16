# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Lazy-imported foundation encoder hooks (e.g. ChemBERTa / ESM) for Track 5.

Heavy optional dependencies (``torch``, ``transformers``, ``rdkit``) must NEVER be
imported at module top level; they must be lazily imported inside constructors or
methods so clean-room CI (``pip install -e ".[dev]"``) stays dependency-free.
"""

from __future__ import annotations


class MissingOptionalDependencyError(ImportError):
    """Raised when an optional Track 5 backend dependency is not installed."""


__all__ = ["MissingOptionalDependencyError"]
