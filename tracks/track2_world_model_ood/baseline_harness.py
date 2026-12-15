# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Round-0 pure pass-through (Identity) harness baseline for Track 2."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def preprocess_batch(
    frames: np.ndarray,
    meta: Sequence[dict[str, Any]],
) -> np.ndarray:
    """Identity pass-through preprocessing."""
    del meta
    return frames


def postprocess_outputs(
    sem_logits: np.ndarray,
    dyn_pred: np.ndarray,
    meta: Sequence[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Identity pass-through postprocessing."""
    del meta
    return sem_logits, dyn_pred
