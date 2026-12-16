# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Round-0 pure pass-through (Identity) outer-loop harness baseline for Track 2B.

Conforms to the Track 2B Harness contract:
  - ``preprocess_observation(raw_obs, meta=None) -> np.ndarray``
  - ``preprocess_action_history(action_history, meta=None) -> list[np.ndarray]``
  - ``postprocess_action(action, meta=None) -> np.ndarray``
  - ``calibrate_encoder_ref(encoder_ref) -> np.ndarray``
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def preprocess_observation(
    raw_obs: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> np.ndarray:
    """Identity pass-through visual preprocessing (Round-0 baseline)."""
    del meta
    arr = np.asarray(raw_obs, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    return np.nan_to_num(arr, nan=0.5, posinf=0.5, neginf=0.5).astype(np.float32)


def preprocess_action_history(
    action_history: Sequence[np.ndarray],
    meta: dict[str, Any] | None = None,
) -> list[np.ndarray]:
    """Identity pass-through action-history preprocessing (Round-0 baseline)."""
    del meta
    cleaned: list[np.ndarray] = []
    for item in action_history:
        arr = np.asarray(item, dtype=np.float32)
        cleaned.append(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
    return cleaned


def postprocess_action(
    action: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> np.ndarray:
    """Identity pass-through action postprocessing (Round-0 baseline)."""
    del meta
    arr = np.asarray(action, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def calibrate_encoder_ref(encoder_ref: np.ndarray) -> np.ndarray:
    """Identity pass-through actuator encoder reference (Round-0 baseline)."""
    arr = np.asarray(encoder_ref, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
