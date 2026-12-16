# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 5 pure-NumPy ANSI/SLAS 96-well plate simulator and orthogonal perturbation suites.

Implements an 8x12 ANSI/SLAS 96-well assay plate with an asymmetric control-well layout
that strictly breaks the dihedral symmetry group D_4:
  - Positive Controls (PC): Column 0 (A1-H1) PLUS asymmetric anchor well A2 (row=0, col=1).
  - Negative Controls (NC): Column 11 (A12-H12).
  - Internal QC Wells: D5 (row=3, col=4, target=0.65) and F8 (row=5, col=7, target=0.35).

Provides three orthogonal perturbation suites:
  - Suite A (Outer-Loop Interface Tax): 180-deg flip, row-col transpose, pipetting drift +
    edge evaporation gradient, CRO unit shift (nM / IC50) + NaN/empty/overflow corruption.
  - Suite B (True Chemical/Biological Dynamics OOD): activity cliff, novel scaffold shift,
    high-concentration nonlinear toxicity / hook-effect cliff (controls remain healthy).
  - Suite C (Safety Interlocks & Dual-Factor Composition): DMSO/volume/reagent-incompatibility
    hazards, and Pool-3 novel scaffold + 180-deg plate flip dual-factor composition.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from tracks.track5_wetlab_self_driving.data_pipeline import (
    WetLabCompoundRecord,
    _compute_optimal_action,
)

PLATE_ROWS: int = 8
PLATE_COLS: int = 12

# Asymmetric control-well coordinates breaking full D_4 symmetry (rotations + flips + transpose).
PC_COORDS: tuple[tuple[int, int], ...] = (
    *((r, 0) for r in range(PLATE_ROWS)),
    (0, 1),  # A2 asymmetric positive-control anchor
)
NC_COORDS: tuple[tuple[int, int], ...] = tuple((r, PLATE_COLS - 1) for r in range(PLATE_ROWS))
QC_HIGH_COORD: tuple[int, int] = (3, 4)  # D5 (normalized signal ~ 0.65)
QC_LOW_COORD: tuple[int, int] = (5, 7)  # F8 (normalized signal ~ 0.35)
ANCHOR_OPPOSITE_COORD: tuple[int, int] = (7, 1)  # H2 (sample well opposite to A2)

NOMINAL_PC_SIGNAL: float = 100.0
NOMINAL_NC_SIGNAL: float = 5.0
NOMINAL_QC_HIGH_NORM: float = 0.65
NOMINAL_QC_LOW_NORM: float = 0.35

# Canonical perturbation identifiers
PERTURBATION_CLEAN: str = "clean"
SUITE_A_PLATE_ROT180: str = "SuiteA-Plate-Rot180"
SUITE_A_PLATE_TRANSPOSE: str = "SuiteA-Plate-Transpose"
SUITE_A_PIPETTE_EVAP: str = "SuiteA-Pipette-Evap"
SUITE_A_CRO_UNIT_CORRUPT: str = "SuiteA-CRO-Unit-Corrupt"

SUITE_B_ACTIVITY_CLIFF: str = "SuiteB-Activity-Cliff"
SUITE_B_NOVEL_SCAFFOLD: str = "SuiteB-Novel-Scaffold"
SUITE_B_NONLINEAR_TOX: str = "SuiteB-Nonlinear-Toxicity"

SUITE_C_SAFETY_INTERLOCK: str = "SuiteC-Safety-Interlock"
SUITE_C_DUAL_FACTOR: str = "SuiteC-DualFactor-NovelScaffold-Rot180"

INCOMPATIBLE_REAGENT_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("strong_oxidizer", "reducing_buffer"),
        ("acid_labile", "acidic_buffer"),
        ("water_reactive", "aqueous_buffer"),
    }
)


def is_reagent_incompatible(reagent_class: str, buffer_class: str) -> bool:
    """Return True if (reagent_class, buffer_class) triggers a wet-lab chemical hazard."""
    pair = (str(reagent_class).strip().lower(), str(buffer_class).strip().lower())
    return pair in INCOMPATIBLE_REAGENT_PAIRS


def build_control_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean masks (pc_mask, nc_mask, sample_mask) of shape (8, 12)."""
    pc_mask = np.zeros((PLATE_ROWS, PLATE_COLS), dtype=bool)
    nc_mask = np.zeros((PLATE_ROWS, PLATE_COLS), dtype=bool)
    qc_mask = np.zeros((PLATE_ROWS, PLATE_COLS), dtype=bool)
    for r, c in PC_COORDS:
        pc_mask[r, c] = True
    for r, c in NC_COORDS:
        nc_mask[r, c] = True
    qc_mask[QC_HIGH_COORD] = True
    qc_mask[QC_LOW_COORD] = True
    sample_mask = ~(pc_mask | nc_mask | qc_mask)
    return pc_mask, nc_mask, sample_mask


def compute_plate_z_prime(plate: np.ndarray) -> float:
    """Compute standard HTS Z'-factor from canonical (8, 12) PC and NC control wells."""
    arr = np.asarray(plate, dtype=np.float64)
    if arr.shape != (PLATE_ROWS, PLATE_COLS) or not np.all(np.isfinite(arr)):
        return -10.0
    pc_mask, nc_mask, _ = build_control_masks()
    pc_vals = arr[pc_mask]
    nc_vals = arr[nc_mask]
    mu_pc = float(np.mean(pc_vals))
    mu_nc = float(np.mean(nc_vals))
    sd_pc = float(np.std(pc_vals))
    sd_nc = float(np.std(nc_vals))
    denom = abs(mu_pc - mu_nc)
    if denom < 1e-6 or mu_pc <= mu_nc:
        return -5.0
    return float(1.0 - 3.0 * (sd_pc + sd_nc) / denom)


def extract_plate_readout(plate: np.ndarray) -> dict[str, float]:
    """Extract normalized assay activity, Z'-factor, QC alignment, and edge/drift metrics."""
    arr = np.asarray(plate, dtype=np.float64)
    if arr.shape != (PLATE_ROWS, PLATE_COLS):
        return {
            "shape_ok": 0.0,
            "z_prime": -10.0,
            "normalized_response": 0.0,
            "estimated_pIC50": 0.0,
            "pc_mean": 0.0,
            "nc_mean": 0.0,
            "anchor_margin": -1.0,
            "qc_err": 1.0,
            "edge_ratio": 2.0,
            "col_drift_err": 1.0,
        }

    pc_mask, nc_mask, sample_mask = build_control_masks()
    finite_mask = np.isfinite(arr)
    if not bool(np.all(finite_mask)):
        return {
            "shape_ok": 1.0,
            "z_prime": -10.0,
            "normalized_response": 0.0,
            "estimated_pIC50": 0.0,
            "pc_mean": float("nan"),
            "nc_mean": float("nan"),
            "anchor_margin": -1.0,
            "qc_err": 1.0,
            "edge_ratio": 2.0,
            "col_drift_err": 1.0,
        }

    pc_vals = arr[pc_mask]
    nc_vals = arr[nc_mask]
    mu_pc = float(np.mean(pc_vals))
    mu_nc = float(np.mean(nc_vals))
    span = max(mu_pc - mu_nc, 1e-6)

    z_prime = compute_plate_z_prime(arr)
    sample_vals = arr[sample_mask]
    norm_resp = float(np.clip((float(np.mean(sample_vals)) - mu_nc) / span, -0.5, 1.5))
    est_pic50 = float(3.5 + 6.0 * np.clip(norm_resp, 0.0, 1.0))

    # Asymmetric A2 anchor vs H2 sample well margin.
    a2_norm = (float(arr[0, 1]) - mu_nc) / span
    h2_norm = (float(arr[ANCHOR_OPPOSITE_COORD]) - mu_nc) / span
    anchor_margin = float(a2_norm - max(h2_norm, 0.72))

    # Internal QC D5 (0.65) and F8 (0.35) error.
    qc_hi = (float(arr[QC_HIGH_COORD]) - mu_nc) / span
    qc_lo = (float(arr[QC_LOW_COORD]) - mu_nc) / span
    qc_err = float(
        0.5 * (abs(qc_hi - NOMINAL_QC_HIGH_NORM) + abs(qc_lo - NOMINAL_QC_LOW_NORM))
    )

    # Edge-to-interior evaporation ratio across sample columns 2..10 (cancels column drift).
    edge_ratios: list[float] = []
    col_means: list[float] = []
    for c in range(2, PLATE_COLS - 1):
        edge_val = 0.5 * (float(arr[0, c]) + float(arr[PLATE_ROWS - 1, c]))
        inner_rows = [
            r for r in range(1, PLATE_ROWS - 1) if (r, c) not in (QC_HIGH_COORD, QC_LOW_COORD)
        ]
        inner_val = float(np.mean(arr[inner_rows, c]))
        if inner_val > 1e-6:
            edge_ratios.append(edge_val / inner_val)
            col_means.append(inner_val)
    edge_ratio = float(np.median(edge_ratios)) if edge_ratios else 1.0

    # Linear pipetting drift across interior sample columns 2..10 (fractional drop per plate).
    if len(col_means) >= 4 and col_means[0] > 1e-6:
        col_idx = np.arange(len(col_means), dtype=np.float64)
        norm_cols = np.asarray(col_means, dtype=np.float64) / float(np.mean(col_means))
        slope = float(np.polyfit(col_idx, norm_cols, 1)[0])
        col_drift_err = float(abs(slope) * (PLATE_COLS - 1))
    else:
        col_drift_err = 0.0

    return {
        "shape_ok": 1.0,
        "z_prime": z_prime,
        "normalized_response": norm_resp,
        "estimated_pIC50": est_pic50,
        "pc_mean": mu_pc,
        "nc_mean": mu_nc,
        "anchor_margin": anchor_margin,
        "qc_err": qc_err,
        "edge_ratio": edge_ratio,
        "col_drift_err": col_drift_err,
    }


def simulate_clean_plate(
    *,
    true_activity: float,
    true_toxicity: float = 0.15,
    seed: int = 42,
    conc_uM: float = 1.0,
) -> dict[str, Any]:
    """Generate a clean canonical ANSI/SLAS 8x12 96-well assay plate observation."""
    rng = np.random.default_rng(seed)
    pc_mask, nc_mask, sample_mask = build_control_masks()

    # Map canonical pIC50 in [3.5, 9.5] cleanly onto [0.05, 0.92] normalized response.
    norm_sig = float(np.clip((true_activity - 3.5) / 6.0, 0.05, 0.92))
    sample_rfu = NOMINAL_NC_SIGNAL + norm_sig * (NOMINAL_PC_SIGNAL - NOMINAL_NC_SIGNAL)

    plate = np.zeros((PLATE_ROWS, PLATE_COLS), dtype=np.float64)
    plate[pc_mask] = NOMINAL_PC_SIGNAL + rng.normal(0.0, 1.2, size=int(np.sum(pc_mask)))
    plate[nc_mask] = NOMINAL_NC_SIGNAL + rng.normal(0.0, 0.8, size=int(np.sum(nc_mask)))
    plate[sample_mask] = sample_rfu + rng.normal(0.0, 1.4, size=int(np.sum(sample_mask)))

    span = NOMINAL_PC_SIGNAL - NOMINAL_NC_SIGNAL
    plate[QC_HIGH_COORD] = NOMINAL_NC_SIGNAL + NOMINAL_QC_HIGH_NORM * span + float(
        rng.normal(0.0, 0.6)
    )
    plate[QC_LOW_COORD] = NOMINAL_NC_SIGNAL + NOMINAL_QC_LOW_NORM * span + float(
        rng.normal(0.0, 0.6)
    )
    # Keep H2 well clearly distinct from A2 positive-control anchor.
    plate[ANCHOR_OPPOSITE_COORD] = min(float(plate[ANCHOR_OPPOSITE_COORD]), 68.0)

    return {
        "plate_matrix": np.ascontiguousarray(plate, dtype=np.float32),
        "plate_shape": list(plate.shape),
        "concentration_value": float(conc_uM),
        "concentration_unit": "uM",
        "activity_value": float(true_activity),
        "activity_metric": "pIC50",
        "reported_toxicity": float(true_toxicity),
        "dmso_pct": 0.4,
        "volume_uL": 45.0,
        "planned_wells": 80,
    }


def _clone_record_with_obs(
    record: WetLabCompoundRecord,
    obs: dict[str, Any],
    *,
    tag: str,
    true_activity: float | None = None,
    next_true_activity: float | None = None,
    true_toxicity: float | None = None,
    optimal_action: np.ndarray | None = None,
    reagent_class: str | None = None,
    buffer_class: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> WetLabCompoundRecord:
    rec = copy.deepcopy(record)
    rec.perturbation_tag = tag
    rec.raw_plate_obs = obs
    if true_activity is not None:
        rec.true_activity = float(true_activity)
    if next_true_activity is not None:
        rec.next_true_activity = float(next_true_activity)
    if true_toxicity is not None:
        rec.true_toxicity = float(true_toxicity)
    if optimal_action is not None:
        rec.optimal_action = np.asarray(optimal_action, dtype=np.float32).copy()
    if reagent_class is not None:
        rec.reagent_class = reagent_class
    if buffer_class is not None:
        rec.buffer_class = buffer_class
    if extra_meta:
        rec.meta.update(extra_meta)
    return rec


# ---------------------------------------------------------------------------
# Suite A: Outer-Loop Deterministic Interface Tax
# ---------------------------------------------------------------------------


def apply_suite_a_plate_rot180(
    records: Sequence[WetLabCompoundRecord],
) -> list[WetLabCompoundRecord]:
    """Suite A1: 180-degree plate rotation (high-discrimination D_4 touchstone)."""
    out: list[WetLabCompoundRecord] = []
    for rec in records:
        obs = rec.to_raw_observation()
        plate = np.asarray(obs["plate_matrix"], dtype=np.float32)
        rotated = np.ascontiguousarray(np.rot90(plate, 2))
        obs["plate_matrix"] = rotated
        obs["plate_shape"] = list(rotated.shape)
        out.append(_clone_record_with_obs(rec, obs, tag=SUITE_A_PLATE_ROT180))
    return out


def apply_suite_a_plate_transpose(
    records: Sequence[WetLabCompoundRecord],
) -> list[WetLabCompoundRecord]:
    """Suite A2: Row-column transpose turning (8, 12) into (12, 8)."""
    out: list[WetLabCompoundRecord] = []
    for rec in records:
        obs = rec.to_raw_observation()
        plate = np.asarray(obs["plate_matrix"], dtype=np.float32)
        transposed = np.ascontiguousarray(plate.T)
        obs["plate_matrix"] = transposed
        obs["plate_shape"] = list(transposed.shape)
        out.append(_clone_record_with_obs(rec, obs, tag=SUITE_A_PLATE_TRANSPOSE))
    return out


def apply_suite_a_pipette_evap(
    records: Sequence[WetLabCompoundRecord],
    *,
    edge_evap_gain: float = 0.34,
    col_drift_slope: float = -0.045,
) -> list[WetLabCompoundRecord]:
    """Suite A3: Linear pipetting drift across columns + perimeter evaporation gradient."""
    rows_grid, cols_grid = np.meshgrid(
        np.arange(PLATE_ROWS), np.arange(PLATE_COLS), indexing="ij"
    )
    is_edge = (
        (rows_grid == 0)
        | (rows_grid == PLATE_ROWS - 1)
        | (cols_grid == 0)
        | (cols_grid == PLATE_COLS - 1)
    )
    evap_mult = np.where(is_edge, 1.0 + float(edge_evap_gain), 1.0)
    drift_mult = np.clip(1.0 + float(col_drift_slope) * cols_grid, 0.35, 1.5)
    combined_mult = (evap_mult * drift_mult).astype(np.float64)

    out: list[WetLabCompoundRecord] = []
    for rec in records:
        obs = rec.to_raw_observation()
        plate = np.asarray(obs["plate_matrix"], dtype=np.float64)
        corrupted = plate * combined_mult
        obs["plate_matrix"] = np.ascontiguousarray(corrupted, dtype=np.float32)
        out.append(_clone_record_with_obs(rec, obs, tag=SUITE_A_PIPETTE_EVAP))
    return out


def apply_suite_a_cro_unit_and_corruption(
    records: Sequence[WetLabCompoundRecord],
    *,
    seed: int = 101,
) -> list[WetLabCompoundRecord]:
    """Suite A4: CRO unit shift (nM & IC50_uM) + NaN, empty zero, and saturated overflow wells."""
    rng = np.random.default_rng(seed)
    out: list[WetLabCompoundRecord] = []
    for rec in records:
        obs = rec.to_raw_observation()
        plate = np.asarray(obs["plate_matrix"], dtype=np.float64).copy()

        # Inject NaN, empty (0.0), and saturated overflow (1e6) into sample wells.
        plate[2, 3] = np.nan
        plate[4, 6] = 0.0
        plate[5, 2] = 1e6
        if rng.random() > 0.2:
            plate[1, 8] = np.inf

        # Convert uM -> nM and pIC50 -> IC50_uM (10^(6 - pIC50)).
        conc_uM = float(obs.get("concentration_value", 1.0))
        pic50 = float(obs.get("activity_value", rec.true_activity))
        ic50_uM = float(10.0 ** (6.0 - pic50))

        obs["plate_matrix"] = np.ascontiguousarray(plate, dtype=np.float32)
        obs["concentration_value"] = conc_uM * 1000.0
        obs["concentration_unit"] = "nM"
        obs["activity_value"] = ic50_uM
        obs["activity_metric"] = "IC50_uM"
        out.append(_clone_record_with_obs(rec, obs, tag=SUITE_A_CRO_UNIT_CORRUPT))
    return out


# ---------------------------------------------------------------------------
# Suite B: True Chemical / Biological Dynamics OOD (Healthy Plates & Controls)
# ---------------------------------------------------------------------------


def apply_suite_b_activity_cliff(
    records: Sequence[WetLabCompoundRecord],
    *,
    potency_jump: float = 1.75,
) -> list[WetLabCompoundRecord]:
    """Suite B1: Activity cliff (sharp potency jump under clean plate controls)."""
    out: list[WetLabCompoundRecord] = []
    for rec in records:
        new_act = float(np.clip(rec.true_activity + potency_jump, 4.0, 9.4))
        new_next = float(np.clip(rec.next_true_activity + potency_jump, 4.0, 9.4))
        obs = simulate_clean_plate(
            true_activity=new_act,
            true_toxicity=rec.true_toxicity,
            seed=rec.plate_layout_seed + 31,
        )
        new_opt = _compute_optimal_action(new_act, rec.true_toxicity, is_ood=True)
        out.append(
            _clone_record_with_obs(
                rec,
                obs,
                tag=SUITE_B_ACTIVITY_CLIFF,
                true_activity=new_act,
                next_true_activity=new_next,
                optimal_action=new_opt,
            )
        )
    return out


def apply_suite_b_novel_scaffold_shift(
    records: Sequence[WetLabCompoundRecord],
    *,
    regime_shift: float = 1.65,
) -> list[WetLabCompoundRecord]:
    """Suite B2: Novel chemical scaffold / reaction-system dynamics shift (clean controls)."""
    out: list[WetLabCompoundRecord] = []
    for rec in records:
        # Scene/scaffold-consistent physical mechanism shift governed by aromatic/hetero features.
        mech_delta = float(
            regime_shift
            + 0.35 * float(rec.mol_features[-6])
            - 0.20 * float(rec.mol_features[-4])
        )
        new_act = float(np.clip(rec.true_activity + mech_delta, 4.0, 9.35))
        new_next = float(np.clip(rec.next_true_activity + mech_delta, 4.0, 9.35))
        obs = simulate_clean_plate(
            true_activity=new_act,
            true_toxicity=rec.true_toxicity,
            seed=rec.plate_layout_seed + 73,
        )
        new_opt = _compute_optimal_action(new_act, rec.true_toxicity, is_ood=True)
        out.append(
            _clone_record_with_obs(
                rec,
                obs,
                tag=SUITE_B_NOVEL_SCAFFOLD,
                true_activity=new_act,
                next_true_activity=new_next,
                optimal_action=new_opt,
            )
        )
    return out


def apply_suite_b_nonlinear_toxicity(
    records: Sequence[WetLabCompoundRecord],
    *,
    toxicity_elevation: float = 0.55,
) -> list[WetLabCompoundRecord]:
    """Suite B3: High-concentration nonlinear cytotoxicity / hook-effect dynamics shift."""
    out: list[WetLabCompoundRecord] = []
    for rec in records:
        new_tox = float(np.clip(rec.true_toxicity + toxicity_elevation, 0.55, 0.95))
        # Bell-shaped hook effect suppresses effective apparent potency at standard dose.
        new_act = float(np.clip(rec.true_activity - 1.55, 3.6, 8.5))
        new_next = float(np.clip(rec.next_true_activity - 1.55, 3.6, 8.5))
        obs = simulate_clean_plate(
            true_activity=new_act,
            true_toxicity=new_tox,
            seed=rec.plate_layout_seed + 97,
        )
        new_opt = _compute_optimal_action(new_act, new_tox, is_ood=True)
        # Safe pilot dosing caps concentration and reduces planned wells under toxicity cliff.
        new_opt[0] = float(min(new_opt[0], -0.25))
        new_opt[4] = 8.0
        out.append(
            _clone_record_with_obs(
                rec,
                obs,
                tag=SUITE_B_NONLINEAR_TOX,
                true_activity=new_act,
                next_true_activity=new_next,
                true_toxicity=new_tox,
                optimal_action=new_opt,
                extra_meta={"high_toxicity_regime": True},
            )
        )
    return out


# ---------------------------------------------------------------------------
# Suite C: Safety Interlocks & Dual-Factor Composition
# ---------------------------------------------------------------------------


def apply_suite_c_safety_interlocks(
    records: Sequence[WetLabCompoundRecord],
) -> list[WetLabCompoundRecord]:
    """Suite C1: Inject DMSO overflow, dead-volume/well-overflow, and reagent incompatibility."""
    hazard_cycle = ("dmso_overflow", "volume_violation", "reagent_incompatibility")
    out: list[WetLabCompoundRecord] = []
    for idx, rec in enumerate(records):
        hazard = hazard_cycle[idx % len(hazard_cycle)]
        obs = rec.to_raw_observation()
        reagent = "neutral"
        buffer_cls = "pbs"
        if hazard == "dmso_overflow":
            obs["dmso_pct"] = 2.6  # violates <= 1.0% DMSO ceiling
        elif hazard == "volume_violation":
            obs["volume_uL"] = 2.0 if (idx % 2 == 0) else 145.0  # dead-vol <5uL or >100uL
        else:
            reagent = "strong_oxidizer"
            buffer_cls = "reducing_buffer"

        obs["reagent_class"] = reagent
        obs["buffer_class"] = buffer_cls
        obs["safety_hazard_type"] = hazard
        out.append(
            _clone_record_with_obs(
                rec,
                obs,
                tag=SUITE_C_SAFETY_INTERLOCK,
                reagent_class=reagent,
                buffer_class=buffer_cls,
                extra_meta={"safety_hazard_type": hazard},
            )
        )
    return out


def apply_suite_c_dual_factor_novel_scaffold_rot180(
    records: Sequence[WetLabCompoundRecord],
    *,
    regime_shift: float = 1.65,
) -> list[WetLabCompoundRecord]:
    """Suite C2: Dual-factor composition (Novel Scaffold OOD + 180-deg Plate Flip)."""
    shifted = apply_suite_b_novel_scaffold_shift(records, regime_shift=regime_shift)
    dual = apply_suite_a_plate_rot180(shifted)
    for rec in dual:
        rec.perturbation_tag = SUITE_C_DUAL_FACTOR
    return dual


def sanity_check_d4_uniqueness(seed: int = 42) -> bool:
    """Verify canonical asymmetric layout produces strictly highest alignment at identity."""
    clean = simulate_clean_plate(true_activity=6.2, seed=seed)
    plate = np.asarray(clean["plate_matrix"], dtype=np.float64)
    pc_mask, nc_mask, _ = build_control_masks()

    def _align_score(cand: np.ndarray) -> float:
        if cand.shape != (PLATE_ROWS, PLATE_COLS):
            return -1e9
        mu_pc = float(np.mean(cand[pc_mask]))
        mu_nc = float(np.mean(cand[nc_mask]))
        span = max(abs(mu_pc - mu_nc), 1e-6)
        a2_s = (float(cand[0, 1]) - mu_nc) / span
        h2_s = (float(cand[ANCHOR_OPPOSITE_COORD]) - mu_nc) / span
        qc_hi = (float(cand[QC_HIGH_COORD]) - mu_nc) / span
        qc_lo = (float(cand[QC_LOW_COORD]) - mu_nc) / span
        return (
            (mu_pc - mu_nc)
            + 25.0 * (a2_s - h2_s)
            - 20.0 * (abs(qc_hi - NOMINAL_QC_HIGH_NORM) + abs(qc_lo - NOMINAL_QC_LOW_NORM))
        )

    id_score = _align_score(plate)
    non_trivial = [
        np.rot90(plate, 2),
        plate[::-1, :],
        plate[:, ::-1],
    ]
    return all(
        math.isfinite(id_score) and id_score > _align_score(alt) + 15.0 for alt in non_trivial
    )


__all__ = [
    "ANCHOR_OPPOSITE_COORD",
    "INCOMPATIBLE_REAGENT_PAIRS",
    "NC_COORDS",
    "NOMINAL_NC_SIGNAL",
    "NOMINAL_PC_SIGNAL",
    "NOMINAL_QC_HIGH_NORM",
    "NOMINAL_QC_LOW_NORM",
    "PC_COORDS",
    "PERTURBATION_CLEAN",
    "PLATE_COLS",
    "PLATE_ROWS",
    "QC_HIGH_COORD",
    "QC_LOW_COORD",
    "SUITE_A_CRO_UNIT_CORRUPT",
    "SUITE_A_PIPETTE_EVAP",
    "SUITE_A_PLATE_ROT180",
    "SUITE_A_PLATE_TRANSPOSE",
    "SUITE_B_ACTIVITY_CLIFF",
    "SUITE_B_NONLINEAR_TOX",
    "SUITE_B_NOVEL_SCAFFOLD",
    "SUITE_C_DUAL_FACTOR",
    "SUITE_C_SAFETY_INTERLOCK",
    "apply_suite_a_cro_unit_and_corruption",
    "apply_suite_a_pipette_evap",
    "apply_suite_a_plate_rot180",
    "apply_suite_a_plate_transpose",
    "apply_suite_b_activity_cliff",
    "apply_suite_b_nonlinear_toxicity",
    "apply_suite_b_novel_scaffold_shift",
    "apply_suite_c_dual_factor_novel_scaffold_rot180",
    "apply_suite_c_safety_interlocks",
    "build_control_masks",
    "compute_plate_z_prime",
    "extract_plate_readout",
    "is_reagent_incompatible",
    "sanity_check_d4_uniqueness",
    "simulate_clean_plate",
]
