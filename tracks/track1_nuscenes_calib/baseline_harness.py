# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Naive Round-0 baseline calibration harness for Track 1.

Deliberately performs only simple pass-through parsing without robust PnP/RANSAC
solving, unit conversion, quaternion order normalization, coordinate frame
alignment, or NaN/Inf sanitization so Round 0 exposes genuine physical failures.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def adapt_calibration(raw_task: dict[str, Any]) -> dict[str, Any]:
    """Return a naive unrefined calibration estimate from raw OEM task fields."""
    rot = np.asarray(raw_task.get("init_R", np.eye(3)), dtype=np.float64)
    trans = np.asarray(raw_task.get("init_t", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
    intrinsic = np.asarray(raw_task.get("K", np.eye(3)), dtype=np.float64).reshape(3, 3)
    timestamp_raw = float(raw_task.get("timestamp", 0.0))
    distortion = np.asarray(
        raw_task.get("distortion", [0.0, 0.0, 0.0, 0.0, 0.0]),
        dtype=np.float64,
    ).reshape(-1)

    return {
        "R": rot,
        "t": trans,
        "K": intrinsic,
        "timestamp_s": timestamp_raw,
        "distortion": distortion,
    }
