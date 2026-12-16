# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Outer-loop Harness contract for Track 3 Sim-to-Real adaptation.

Exposes the three standard Track 3 outer-harness hooks:
  - ``adapt_observation(obs, meta)``
  - ``adapt_action_history(action_hist, meta)``
  - ``adapt_output_action(action, meta)``

Module-level functions provide the Round-0 safe identity baseline (zero adaptation, boundary-safe).
``ReferenceSim2RealHarness`` provides deterministic, zero-retraining outer-loop calibration
recovery for camera photometric drift, camera extrinsic mount drift, and actuator history/command
mismatch, while staying strictly pass-through on clean ID and true physical dynamics shifts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

REQUIRED_HARNESS_HOOKS: tuple[str, ...] = (
    "adapt_observation",
    "adapt_action_history",
    "adapt_output_action",
)


def _sanitize_array(
    arr: Any,
    *,
    low: float = -1e6,
    high: float = 1e6,
) -> np.ndarray:
    """Convert to finite float32 ndarray and clamp extreme magnitudes safely."""
    out = np.asarray(arr, dtype=np.float32)
    if out.size == 0:
        return out.copy()
    out = np.nan_to_num(out, nan=0.0, posinf=high, neginf=low)
    return np.clip(out, low, high).astype(np.float32)


def _invert_affine_viewport(
    image: np.ndarray,
    *,
    shift_x: float,
    shift_y: float,
    zoom: float,
    angle_deg: float,
) -> np.ndarray:
    """Self-contained pure-NumPy inverse affine bilinear warp (AST-audit safe)."""
    h, w, c = image.shape
    if h == 0 or w == 0 or c == 0:
        return image.copy()
    safe_zoom = float(zoom) if abs(float(zoom)) > 1e-6 else 1.0
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    theta = math.radians(float(angle_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    ys, xs = np.meshgrid(
        np.arange(h, dtype=np.float64),
        np.arange(w, dtype=np.float64),
        indexing="ij",
    )
    dx = xs - cx
    dy = ys - cy
    rx = cos_t * dx - sin_t * dy
    ry = sin_t * dx + cos_t * dy
    src_x = np.clip(safe_zoom * rx + cx + float(shift_x), 0.0, float(w - 1))
    src_y = np.clip(safe_zoom * ry + cy + float(shift_y), 0.0, float(h - 1))

    x0 = np.floor(src_x).astype(np.int64)
    y0 = np.floor(src_y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = (src_x - x0)[..., None].astype(np.float32)
    wy = (src_y - y0)[..., None].astype(np.float32)

    out = (
        image[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + image[y0, x1] * wx * (1.0 - wy)
        + image[y1, x0] * (1.0 - wx) * wy
        + image[y1, x1] * wx * wy
    )
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Round-0 safe identity pass-through hooks (module-level baseline contract)
# ---------------------------------------------------------------------------


def adapt_observation(
    obs: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> np.ndarray:
    """Round-0 identity baseline observation pass-through with finiteness sanitization."""
    del meta
    return _sanitize_array(obs, low=0.0, high=1.0)


def adapt_action_history(
    action_hist: Sequence[np.ndarray],
    meta: dict[str, Any] | None = None,
) -> list[np.ndarray]:
    """Round-0 identity baseline causal action-history pass-through."""
    del meta
    return [_sanitize_array(act, low=-1.5, high=1.5) for act in action_hist]


def adapt_output_action(
    action: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> np.ndarray:
    """Round-0 identity baseline output-action pass-through."""
    del meta
    return _sanitize_array(action, low=-1.5, high=1.5)


class IdentitySim2RealHarness:
    """Object wrapper around Round-0 unadapted pass-through hooks."""

    name: str = "identity_baseline"

    def adapt_observation(
        self,
        obs: np.ndarray,
        meta: dict[str, Any] | None = None,
    ) -> np.ndarray:
        return adapt_observation(obs, meta)

    def adapt_action_history(
        self,
        action_hist: Sequence[np.ndarray],
        meta: dict[str, Any] | None = None,
    ) -> list[np.ndarray]:
        return adapt_action_history(action_hist, meta)

    def adapt_output_action(
        self,
        action: np.ndarray,
        meta: dict[str, Any] | None = None,
    ) -> np.ndarray:
        return adapt_output_action(action, meta)


class ReferenceSim2RealHarness:
    """Deterministic zero-retraining outer Harness for Track 3 Sim-to-Real recovery.

    Recovers three hardware interface taxes without touching frozen inner world-model weights:
      1. ``cam_photometric_shift``: inverse ambient-bias, inverse gamma, inverse exposure, and
         inverse color-temperature matrix calibration.
      2. ``cam_extrinsic_crop_jitter``: pure-NumPy inverse affine viewport rectification.
      3. ``actuator_history_mismatch``: inverse polarity/scale/zero-offset + causal 1-step
         delay compensation on ``A(a_{t-1})`` and inverse actuator command pre-compensation.

    Deliberately does NOT alter clean ID or ``physical_friction_mass_shift`` (where frontend
    calibration metadata is nominal), ensuring true physical dynamics shifts cleanly route to
    ``BlindDualRSIRouter`` -> ``Guarded`` + ``EscalationTicket``.
    """

    name: str = "reference_calibrated_harness"

    def adapt_observation(
        self,
        obs: np.ndarray,
        meta: dict[str, Any] | None = None,
    ) -> np.ndarray:
        clean = _sanitize_array(obs, low=0.0, high=1.0)
        if clean.size == 0 or clean.ndim != 3:
            return clean

        cal = (meta or {}).get("calibration")
        if not isinstance(cal, dict):
            return clean

        out = clean
        photo = cal.get("photometric")
        if isinstance(photo, dict):
            out = self._recover_photometric(out, photo, cal.get("color_matrix"))

        extrinsic = cal.get("extrinsic")
        if isinstance(extrinsic, dict):
            out = _invert_affine_viewport(
                out,
                shift_x=float(extrinsic.get("shift_x", 0.0)),
                shift_y=float(extrinsic.get("shift_y", 0.0)),
                zoom=float(extrinsic.get("zoom", 1.0)),
                angle_deg=float(extrinsic.get("angle_deg", 0.0)),
            )

        return _sanitize_array(out, low=0.0, high=1.0)

    @staticmethod
    def _recover_photometric(
        image: np.ndarray,
        photo: dict[str, Any],
        color_matrix_raw: Any,
    ) -> np.ndarray:
        arr = image.astype(np.float64)
        bias = np.asarray(photo.get("ambient_bias", [0.0, 0.0, 0.0]), dtype=np.float64)
        if bias.size == 3:
            arr = arr - bias.reshape(1, 1, 3)
        arr = np.clip(arr, 1e-5, 1.0)

        gamma = float(photo.get("gamma", 1.0))
        safe_gamma = gamma if gamma > 1e-3 else 1.0
        arr = np.power(arr, 1.0 / safe_gamma)

        exposure = float(photo.get("exposure_scale", 1.0))
        safe_exposure = exposure if abs(exposure) > 1e-3 else 1.0
        arr = arr / safe_exposure

        if color_matrix_raw is not None:
            mat = np.asarray(color_matrix_raw, dtype=np.float64)
        else:
            gains = np.asarray(photo.get("channel_gains", [1.0, 1.0, 1.0]), dtype=np.float64)
            alpha = float(photo.get("color_mix_alpha", 0.0))
            luma = np.array(
                [
                    [0.50, 0.35, 0.15],
                    [0.45, 0.40, 0.15],
                    [0.40, 0.35, 0.25],
                ],
                dtype=np.float64,
            )
            mat = np.diag(gains) @ ((1.0 - alpha) * np.eye(3) + alpha * luma)

        if mat.shape == (3, 3):
            det = float(np.linalg.det(mat))
            if abs(det) > 1e-6 and math.isfinite(det):
                inv_mat = np.linalg.inv(mat)
                arr = np.einsum("hwc,dc->hwd", arr, inv_mat)

        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    def adapt_action_history(
        self,
        action_hist: Sequence[np.ndarray],
        meta: dict[str, Any] | None = None,
    ) -> list[np.ndarray]:
        sanitized = [_sanitize_array(act, low=-5.0, high=5.0) for act in action_hist]
        if not sanitized:
            return []

        cal = (meta or {}).get("calibration")
        act_cal = cal.get("actuator") if isinstance(cal, dict) else None
        if not isinstance(act_cal, dict):
            return [np.clip(a, -1.5, 1.5).astype(np.float32) for a in sanitized]

        offset = np.asarray(act_cal.get("zero_offset", [0.0, 0.0]), dtype=np.float32)
        scale = np.asarray(act_cal.get("amplitude_scale", [1.0, 1.0]), dtype=np.float32)
        polarity = np.asarray(act_cal.get("polarity_sign", [1.0, 1.0]), dtype=np.float32)
        safe_scale = np.where(np.abs(scale) > 1e-4, scale, np.float32(1.0))
        safe_polarity = np.where(np.abs(polarity) > 1e-4, np.sign(polarity), np.float32(1.0))

        recovered: list[np.ndarray] = []
        for act in sanitized:
            if act.size == 0:
                recovered.append(act)
                continue
            n = min(act.size, offset.size)
            vec = act.copy()
            vec[:n] = safe_polarity[:n] * ((vec[:n] - offset[:n]) / safe_scale[:n])
            recovered.append(np.clip(vec, -1.0, 1.0).astype(np.float32))

        delay_steps = int(act_cal.get("delay_steps", 0))
        if delay_steps >= 1 and len(recovered) >= 2 and recovered[-1].size > 0:
            # Strictly causal 1-step lag compensation using only past observations (t-3, t-2).
            delta = recovered[-1] - recovered[-2]
            extrap = np.clip(recovered[-1] + 0.5 * delta, -0.95, 0.95).astype(np.float32)
            recovered = [*recovered[1:], extrap]

        return recovered

    def adapt_output_action(
        self,
        action: np.ndarray,
        meta: dict[str, Any] | None = None,
    ) -> np.ndarray:
        clean = _sanitize_array(action, low=-2.5, high=2.5)
        if clean.size == 0:
            return clean

        cal = (meta or {}).get("calibration")
        act_cal = cal.get("actuator") if isinstance(cal, dict) else None
        if not isinstance(act_cal, dict):
            return np.clip(clean, -1.0, 1.0).astype(np.float32)

        offset = np.asarray(act_cal.get("zero_offset", [0.0, 0.0]), dtype=np.float32)
        scale = np.asarray(act_cal.get("amplitude_scale", [1.0, 1.0]), dtype=np.float32)
        polarity = np.asarray(act_cal.get("polarity_sign", [1.0, 1.0]), dtype=np.float32)
        safe_scale = np.where(np.abs(scale) > 1e-4, scale, np.float32(1.0))
        safe_polarity = np.where(np.abs(polarity) > 1e-4, np.sign(polarity), np.float32(1.0))

        out = clean.copy()
        n = min(out.size, offset.size)
        out[:n] = safe_polarity[:n] * ((out[:n] - offset[:n]) / safe_scale[:n])
        return _sanitize_array(out, low=-2.5, high=2.5)
