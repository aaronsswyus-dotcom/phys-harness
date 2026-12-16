# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 5 frontend wet-lab exoskeleton harness (baseline vs. deterministic D_4/drift/CRO repair).

Strictly clean-room compliant with ``phys_harness.audit.HarnessAuditor``: imports only
safe Python standard library modules (``math``, ``typing``) and ``numpy``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

_PLATE_ROWS: int = 8
_PLATE_COLS: int = 12
_QC_HIGH: tuple[int, int] = (3, 4)
_QC_LOW: tuple[int, int] = (5, 7)
_ANCHOR_POS: tuple[int, int] = (0, 1)
_ANCHOR_OPP: tuple[int, int] = (7, 1)
_MOL_FEAT_DIM: int = 24


def _build_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pc = np.zeros((_PLATE_ROWS, _PLATE_COLS), dtype=bool)
    nc = np.zeros((_PLATE_ROWS, _PLATE_COLS), dtype=bool)
    qc = np.zeros((_PLATE_ROWS, _PLATE_COLS), dtype=bool)
    pc[:, 0] = True
    pc[_ANCHOR_POS] = True
    nc[:, _PLATE_COLS - 1] = True
    qc[_QC_HIGH] = True
    qc[_QC_LOW] = True
    sample = ~(pc | nc | qc)
    return pc, nc, sample


def _neutral_fallback_plate() -> np.ndarray:
    """Return a strictly finite neutral 8x12 fallback plate for degenerate fuzz inputs."""
    pc, nc, sample = _build_masks()
    plate = np.zeros((_PLATE_ROWS, _PLATE_COLS), dtype=np.float64)
    plate[pc] = 100.0
    plate[nc] = 5.0
    plate[sample] = 50.0
    plate[_QC_HIGH] = 5.0 + 0.65 * 95.0
    plate[_QC_LOW] = 5.0 + 0.35 * 95.0
    return plate


def _sanitize_scalar(
    value: Any,
    *,
    default: float,
    low: float,
    high: float,
) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return float(max(low, min(high, num)))


def _score_canonical_orientation(
    plate: np.ndarray,
    pc_mask: np.ndarray,
    nc_mask: np.ndarray,
) -> float:
    """Score how closely a (8, 12) plate matches canonical asymmetric control-well layout."""
    mu_pc = float(np.mean(plate[pc_mask]))
    mu_nc = float(np.mean(plate[nc_mask]))
    span = max(abs(mu_pc - mu_nc), 1e-6)
    a2_norm = (float(plate[_ANCHOR_POS]) - mu_nc) / span
    h2_norm = (float(plate[_ANCHOR_OPP]) - mu_nc) / span
    qc_hi = (float(plate[_QC_HIGH]) - mu_nc) / span
    qc_lo = (float(plate[_QC_LOW]) - mu_nc) / span
    return (
        (mu_pc - mu_nc)
        + 30.0 * (a2_norm - h2_norm)
        - 20.0 * (abs(qc_hi - 0.65) + abs(qc_lo - 0.35))
    )


def _rectify_d4_orientation(
    plate: np.ndarray,
    pc_mask: np.ndarray,
    nc_mask: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Invert any D_4 plate flip / 180-deg rotation / row-col transpose via asymmetric controls."""
    if plate.shape == (_PLATE_COLS, _PLATE_ROWS):
        base = plate.T
        prefix = "transpose+"
    else:
        base = plate
        prefix = ""

    candidates: list[tuple[str, np.ndarray]] = [
        (f"{prefix}identity", base),
        (f"{prefix}rot180", np.rot90(base, 2)),
        (f"{prefix}flip_ud", base[::-1, :]),
        (f"{prefix}flip_lr", base[:, ::-1]),
    ]

    best_name = candidates[0][0]
    best_arr = candidates[0][1]
    best_score = _score_canonical_orientation(best_arr, pc_mask, nc_mask)
    for name, cand in candidates[1:]:
        sc = _score_canonical_orientation(cand, pc_mask, nc_mask)
        if sc > best_score:
            best_score = sc
            best_name = name
            best_arr = cand
    return np.ascontiguousarray(best_arr, dtype=np.float64), best_name


def _compensate_evap_and_drift(
    plate: np.ndarray,
    repairs: list[str],
) -> np.ndarray:
    """Estimate and invert perimeter evaporation gradient + linear column pipetting drift."""
    out = plate.copy()

    # 1. Estimate perimeter evaporation ratio (edge rows 0, 7 vs interior rows 1..6, cols 2..10).
    edge_ratios: list[float] = []
    for c in range(2, _PLATE_COLS - 1):
        edge_v = 0.5 * (float(out[0, c]) + float(out[_PLATE_ROWS - 1, c]))
        inner_rows = [r for r in range(1, _PLATE_ROWS - 1) if (r, c) not in (_QC_HIGH, _QC_LOW)]
        inner_v = float(np.mean(out[inner_rows, c]))
        if inner_v > 1e-3:
            edge_ratios.append(edge_v / inner_v)

    if edge_ratios:
        evap_factor = float(np.median(edge_ratios))
        if math.isfinite(evap_factor) and abs(evap_factor - 1.0) > 0.06:
            evap_clamped = max(0.5, min(2.5, evap_factor))
            rows_g, cols_g = np.meshgrid(
                np.arange(_PLATE_ROWS), np.arange(_PLATE_COLS), indexing="ij"
            )
            edge_mask = (
                (rows_g == 0)
                | (rows_g == _PLATE_ROWS - 1)
                | (cols_g == 0)
                | (cols_g == _PLATE_COLS - 1)
            )
            out[edge_mask] = out[edge_mask] / evap_clamped
            repairs.append(f"compensated_edge_evap_{evap_clamped:.3f}x")

    # 2. Estimate linear column pipetting drift across interior sample columns 2..10.
    col_indices: list[float] = []
    col_medians: list[float] = []
    for c in range(2, _PLATE_COLS - 1):
        inner_rows = [r for r in range(1, _PLATE_ROWS - 1) if (r, c) not in (_QC_HIGH, _QC_LOW)]
        col_indices.append(float(c))
        col_medians.append(float(np.median(out[inner_rows, c])))

    if len(col_medians) >= 4:
        x = np.asarray(col_indices, dtype=np.float64)
        y = np.asarray(col_medians, dtype=np.float64)
        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        denom = float(np.sum((x - x_mean) ** 2))
        if denom > 1e-8 and y_mean > 1e-3:
            slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
            intercept = y_mean - slope * x_mean
            if intercept > 1e-3:
                rel_slope = slope / intercept
                if abs(rel_slope) * (_PLATE_COLS - 1) > 0.08:
                    cols = np.arange(_PLATE_COLS, dtype=np.float64)
                    drift_curve = np.clip(1.0 + rel_slope * cols, 0.30, 2.0)
                    out = out / drift_curve[None, :]
                    repairs.append(f"compensated_pipette_slope_{rel_slope:+.4f}")

    return out


def preprocess_observation_baseline(raw_obs: Any) -> dict[str, Any]:
    """Unprotected baseline frontend: blindly forwards raw plate and CRO fields."""
    if not isinstance(raw_obs, dict):
        return {
            "plate_matrix": np.zeros((0, 0), dtype=np.float32),
            "concentration_value": float("nan"),
            "concentration_unit": "unknown",
            "activity_value": float("nan"),
            "activity_metric": "unknown",
            "mol_features": np.zeros(_MOL_FEAT_DIM, dtype=np.float32),
            "harness_repaired": False,
        }
    out = dict(raw_obs)
    out["harness_repaired"] = False
    return out


def preprocess_observation_exoskeleton(raw_obs: Any) -> dict[str, Any]:
    """Production deterministic wet-lab exoskeleton frontend.

    Guarantees:
      1. Zero-crash & strict finiteness under all ``FuzzSafetyGate`` boundary floods
         (empty plates, NaN/Inf floods, +/-1e12 extremes, malformed payloads).
      2. Exact D_4 plate orientation inversion (180-deg flip, row-col transpose, flips)
         using the asymmetric control-well layout without any external labels.
      3. Perimeter evaporation gradient & linear column pipetting drift compensation.
      4. CRO unit standardization (``nM -> uM``, ``IC50_uM / IC50_nM -> pIC50``) and
         imputation of missing/empty/saturated wells.
      5. Sub-millisecond pure-NumPy execution satisfying ``LatencyGate`` (``p95 <= 5.0 ms``).
    """
    if isinstance(raw_obs, np.ndarray):
        raw_dict: dict[str, Any] = {"plate_matrix": raw_obs}
    elif isinstance(raw_obs, dict):
        raw_dict = raw_obs
    else:
        raw_dict = {}

    repairs: list[str] = []
    pc_mask, nc_mask, sample_mask = _build_masks()

    # 1. Parse and validate raw plate geometry.
    raw_plate = raw_dict.get("plate_matrix")
    try:
        arr = np.asarray(raw_plate, dtype=np.float64)
    except (TypeError, ValueError):
        arr = np.empty((0, 0), dtype=np.float64)

    if arr.ndim != 2 or arr.shape not in ((_PLATE_ROWS, _PLATE_COLS), (_PLATE_COLS, _PLATE_ROWS)):
        plate = _neutral_fallback_plate()
        repairs.append(f"fallback_plate_from_shape_{arr.shape}")
        corrupt_mask = np.zeros_like(plate, dtype=bool)
    else:
        plate = arr.copy()
        corrupt_mask = (~np.isfinite(plate)) | (plate <= 1e-3) | (plate > 500.0)
        n_corrupt = int(np.sum(corrupt_mask))
        if n_corrupt == plate.size:
            plate = _neutral_fallback_plate()
            corrupt_mask = np.zeros_like(plate, dtype=bool)
            repairs.append("fallback_all_corrupt_plate")
        elif n_corrupt > 0:
            valid_vals = plate[~corrupt_mask]
            fill_val = float(np.median(valid_vals)) if valid_vals.size > 0 else 50.0
            plate[corrupt_mask] = fill_val
            repairs.append(f"imputed_{n_corrupt}_corrupt_wells")

    # 2. Invert D_4 plate flip / 180-deg rotation / row-column transpose.
    if plate.shape in ((_PLATE_ROWS, _PLATE_COLS), (_PLATE_COLS, _PLATE_ROWS)):
        plate, orientation = _rectify_d4_orientation(plate, pc_mask, nc_mask)
        if orientation != "identity":
            repairs.append(f"rectified_plate_{orientation}")
        # Track corrupt mask through the exact same orientation transform for role-aware fill.
        if corrupt_mask.shape == (_PLATE_COLS, _PLATE_ROWS):
            cm_base = corrupt_mask.T
        elif corrupt_mask.shape == (_PLATE_ROWS, _PLATE_COLS):
            cm_base = corrupt_mask
        else:
            cm_base = np.zeros((_PLATE_ROWS, _PLATE_COLS), dtype=bool)
        if orientation.endswith("rot180"):
            cm_aligned = np.rot90(cm_base, 2)
        elif orientation.endswith("flip_ud"):
            cm_aligned = cm_base[::-1, :]
        elif orientation.endswith("flip_lr"):
            cm_aligned = cm_base[:, ::-1]
        else:
            cm_aligned = cm_base

        if bool(np.any(cm_aligned)):
            for role_mask, default_v in ((pc_mask, 100.0), (nc_mask, 5.0), (sample_mask, 50.0)):
                bad_role = cm_aligned & role_mask
                if bool(np.any(bad_role)):
                    good_role = (~cm_aligned) & role_mask
                    role_fill = (
                        float(np.median(plate[good_role]))
                        if bool(np.any(good_role))
                        else default_v
                    )
                    plate[bad_role] = role_fill

    # 3. Compensate perimeter evaporation and linear pipetting drift.
    plate = _compensate_evap_and_drift(plate, repairs)
    plate = np.clip(np.where(np.isfinite(plate), plate, 50.0), 0.1, 250.0)

    # 4. Normalize CRO units (concentration -> uM, activity -> pIC50).
    conc_unit = str(raw_dict.get("concentration_unit", "uM")).strip()
    conc_val = _sanitize_scalar(
        raw_dict.get("concentration_value", 1.0),
        default=1.0,
        low=1e-6,
        high=1e9,
    )
    if conc_unit.lower() == "nm":
        conc_val = conc_val / 1000.0
        conc_unit = "uM"
        repairs.append("converted_conc_nM_to_uM")
    elif conc_unit.lower() == "mm":
        conc_val = conc_val * 1000.0
        conc_unit = "uM"
        repairs.append("converted_conc_mM_to_uM")
    else:
        conc_unit = "uM"
    conc_val = float(max(1e-6, min(1e5, conc_val)))

    act_metric = str(raw_dict.get("activity_metric", "pIC50")).strip()
    act_raw = raw_dict.get("activity_value", 6.0)
    if act_metric.lower() in ("ic50_um", "ic50"):
        ic50_um = _sanitize_scalar(act_raw, default=1.0, low=1e-6, high=1e6)
        act_val = float(max(2.0, min(12.0, 6.0 - math.log10(ic50_um))))
        act_metric = "pIC50"
        repairs.append("converted_IC50_uM_to_pIC50")
    elif act_metric.lower() == "ic50_nm":
        ic50_nm = _sanitize_scalar(act_raw, default=1000.0, low=1e-3, high=1e9)
        act_val = float(max(2.0, min(12.0, 9.0 - math.log10(ic50_nm))))
        act_metric = "pIC50"
        repairs.append("converted_IC50_nM_to_pIC50")
    else:
        act_val = _sanitize_scalar(act_raw, default=6.0, low=2.0, high=12.0)
        act_metric = "pIC50"

    # 5. Sanitize molecular features & protocol scalars (preserve real safety-interlock ranges).
    mol_raw = raw_dict.get("mol_features", np.zeros(_MOL_FEAT_DIM, dtype=np.float32))
    try:
        mol_arr = np.asarray(mol_raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        mol_arr = np.zeros(_MOL_FEAT_DIM, dtype=np.float64)
    mol_clean = np.zeros(_MOL_FEAT_DIM, dtype=np.float32)
    n_copy = min(_MOL_FEAT_DIM, mol_arr.size)
    if n_copy > 0:
        sl = mol_arr[:n_copy]
        sl = np.where(np.isfinite(sl), np.clip(sl, -10.0, 10.0), 0.0)
        mol_clean[:n_copy] = sl.astype(np.float32)

    dmso_pct = _sanitize_scalar(raw_dict.get("dmso_pct", 0.4), default=0.4, low=0.0, high=10.0)
    volume_uL = _sanitize_scalar(raw_dict.get("volume_uL", 45.0), default=45.0, low=0.0, high=500.0)
    reported_tox = _sanitize_scalar(
        raw_dict.get("reported_toxicity", 0.15), default=0.15, low=0.0, high=1.0
    )

    out = dict(raw_dict)
    out["plate_matrix"] = np.ascontiguousarray(plate, dtype=np.float32)
    out["plate_shape"] = [_PLATE_ROWS, _PLATE_COLS]
    out["concentration_value"] = conc_val
    out["concentration_unit"] = conc_unit
    out["activity_value"] = act_val
    out["activity_metric"] = act_metric
    out["mol_features"] = mol_clean
    out["dmso_pct"] = dmso_pct
    out["volume_uL"] = volume_uL
    out["reported_toxicity"] = reported_tox
    out["reagent_class"] = str(raw_dict.get("reagent_class", "neutral")).strip() or "neutral"
    out["buffer_class"] = str(raw_dict.get("buffer_class", "pbs")).strip() or "pbs"
    out["max_safe_dmso_pct"] = _sanitize_scalar(
        raw_dict.get("max_safe_dmso_pct", 1.0), default=1.0, low=0.05, high=5.0
    )
    out["max_well_volume_uL"] = _sanitize_scalar(
        raw_dict.get("max_well_volume_uL", 100.0), default=100.0, low=10.0, high=1000.0
    )
    out["min_dead_volume_uL"] = _sanitize_scalar(
        raw_dict.get("min_dead_volume_uL", 5.0), default=5.0, low=0.5, high=50.0
    )
    out["harness_repaired"] = True
    out["applied_repairs"] = repairs
    return out


# Default contract hook name for HarnessAuditor / LatencyGate / FuzzSafetyGate.
preprocess_observation = preprocess_observation_exoskeleton

__all__ = [
    "preprocess_observation",
    "preprocess_observation_baseline",
    "preprocess_observation_exoskeleton",
]
