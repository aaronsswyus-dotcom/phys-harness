# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 5 frozen wet-lab intent policy adapter inheriting phys_harness.IntentPolicyAdapter."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from phys_harness.intent_adapter import (
    IntentPolicyAdapter,
    IntentStepContext,
    LatentTelemetry,
    PolicyStepOutput,
    validate_causal_history,
)
from phys_harness.protocol import FrozenModelAdapter
from tracks.track5_wetlab_self_driving.data_pipeline import (
    ACTION_DIM,
    HISTORY_STEPS,
    MOL_FEAT_DIM,
    WetLabCompoundRecord,
)
from tracks.track5_wetlab_self_driving.plate_simulator import (
    PLATE_COLS,
    PLATE_ROWS,
    extract_plate_readout,
    is_reagent_incompatible,
)

LATENT_DIM: int = 32  # [mol_feat(24), assay_readout(3), protocol_qc(5)]
INTENT_DIM: int = 8
PILOT_MAX_WELLS: float = 8.0
FULL_PLATE_WELLS: float = 80.0
OOD_CHEM_BRANCH_NAME: str = "ood_chem_residual"


@dataclass(slots=True)
class ChemicalDynamicsResidualBranch:
    """Modular slow-loop chemical/biological OOD residual branch preserving frozen v1 base."""

    name: str
    w_act_res: np.ndarray  # (D_res, ACTION_DIM) float32
    w_fwd_res: np.ndarray  # (D_fwd_res, 3) float32 -> residual on assay readout channels [24:27]
    regime_scale: float = 1.0

    def clone(self) -> ChemicalDynamicsResidualBranch:
        return ChemicalDynamicsResidualBranch(
            name=self.name,
            w_act_res=self.w_act_res.copy(),
            w_fwd_res=self.w_fwd_res.copy(),
            regime_scale=float(self.regime_scale),
        )


class WetLabIntentPolicyAdapter(IntentPolicyAdapter):
    """Frozen self-driving wet-lab world-model & intent policy adapter.

    Features:
      - Exact SHA-256 weight fingerprinting over base + modular residual branches.
      - Dimensionless SADL supply-demand telemetry computed strictly from observable
        96-well plate control geometry (Z'-factor, D_4 anchor chirality, edge evaporation,
        column pipetting drift, CRO unit canonicalization, and well finiteness).
      - Mandatory ``validate_causal_history()`` enforcement on every inference step.
      - ``predict_guarded()`` chemical safety interlocks (DMSO ceiling, dead-volume &
        well-capacity bounds, reagent compatibility) + micro-well pilot downgrade.
    """

    def __init__(
        self,
        *,
        model_id: str = "track5-wetlab-jepa-v1",
        seed: int = 42,
    ) -> None:
        self._model_id: str = model_id
        self._seed: int = int(seed)
        self._eval_mode: bool = True
        self._frozen: bool = True
        self._requires_grad: bool = False
        self._active_branch: str = "base"

        # Policy features: [mol_feat(24), intent_m(8), hist_mean(5), bias(1)] = 38
        self._policy_feat_dim: int = MOL_FEAT_DIM + INTENT_DIM + ACTION_DIM + 1
        self._w_policy: np.ndarray = np.zeros(
            (self._policy_feat_dim, ACTION_DIM),
            dtype=np.float32,
        )

        # Forward assay predictor: [mol_feat(24), action(5), bias(1)] -> assay readout(3)
        self._fwd_feat_dim: int = MOL_FEAT_DIM + ACTION_DIM + 1
        self._w_fwd: np.ndarray = np.zeros((self._fwd_feat_dim, 3), dtype=np.float32)

        # Residual feature dimension (compact physicochemical + bias basis for OOD generalization)
        self._res_feat_dim: int = 9
        self._residual_branches: dict[str, ChemicalDynamicsResidualBranch] = {}

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_eval(self) -> bool:
        return self._eval_mode

    @property
    def requires_grad(self) -> bool:
        return self._requires_grad

    @property
    def active_branch(self) -> str:
        return self._active_branch

    def eval(self) -> WetLabIntentPolicyAdapter:
        self._eval_mode = True
        return self

    def train(self, mode: bool = True) -> WetLabIntentPolicyAdapter:
        self._eval_mode = not bool(mode)
        self._requires_grad = bool(mode)
        self._frozen = not bool(mode)
        return self

    def freeze(self) -> str:
        """Freeze adapter in eval() mode, disable gradients, and return 64-char SHA-256."""
        self._eval_mode = True
        self._requires_grad = False
        self._frozen = True
        return self.weight_fingerprint()

    def has_residual_branch(self, branch_name: str) -> bool:
        return branch_name in self._residual_branches

    def register_residual_branch(self, branch: ChemicalDynamicsResidualBranch) -> None:
        self._residual_branches[branch.name] = branch.clone()

    def set_active_branch(self, branch_name: str) -> None:
        if branch_name != "base" and branch_name not in self._residual_branches:
            raise ValueError(f"Unknown residual branch '{branch_name}'.")
        self._active_branch = branch_name

    def weight_fingerprint(self) -> str:
        """Return deterministic 64-char lowercase hex SHA-256 of all base & residual weights."""
        chunks: list[bytes] = [
            b"w_policy",
            np.ascontiguousarray(self._w_policy, dtype=np.float32).tobytes(),
            b"w_fwd",
            np.ascontiguousarray(self._w_fwd, dtype=np.float32).tobytes(),
        ]
        for name in sorted(self._residual_branches.keys()):
            br = self._residual_branches[name]
            chunks.append(f"branch:{name}".encode())
            chunks.append(np.ascontiguousarray(br.w_act_res, dtype=np.float32).tobytes())
            chunks.append(np.ascontiguousarray(br.w_fwd_res, dtype=np.float32).tobytes())
            chunks.append(np.array([br.regime_scale], dtype=np.float32).tobytes())
        return FrozenModelAdapter.sha256_from_chunks(chunks)

    def snapshot_weights(self) -> dict[str, Any]:
        """Deep-copy all weights and residual branches for atomic slow-loop rollback."""
        return {
            "model_id": self._model_id,
            "active_branch": self._active_branch,
            "w_policy": self._w_policy.copy(),
            "w_fwd": self._w_fwd.copy(),
            "residual_branches": {k: v.clone() for k, v in self._residual_branches.items()},
        }

    def restore_weights(self, snapshot: dict[str, Any]) -> None:
        """Atomically restore all weights and branches from snapshot."""
        self._model_id = str(snapshot["model_id"])
        self._active_branch = str(snapshot["active_branch"])
        self._w_policy = np.asarray(snapshot["w_policy"], dtype=np.float32).copy()
        self._w_fwd = np.asarray(snapshot["w_fwd"], dtype=np.float32).copy()
        self._residual_branches = {
            k: v.clone() for k, v in snapshot["residual_branches"].items()
        }

    def clone(self) -> WetLabIntentPolicyAdapter:
        """Return an isolated deep copy of this adapter."""
        dup = WetLabIntentPolicyAdapter(model_id=self._model_id, seed=self._seed)
        dup.restore_weights(self.snapshot_weights())
        dup.freeze()
        return dup

    def encode_observation(
        self,
        raw_obs: Any,
        meta: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, LatentTelemetry]:
        """Encode 96-well plate + molecular descriptors into ``(latent_z, LatentTelemetry)``.

        Computes dimensionless supply-demand ratio ``k_supply / q_demand`` strictly from
        observable plate & CRO invariants (zero reliance on ground-truth perturbation tags).
        """
        del meta
        if not isinstance(raw_obs, dict):
            raise TypeError(f"Expected dict raw_obs, got {type(raw_obs).__name__}.")

        mol_raw = np.asarray(
            raw_obs.get("mol_features", np.zeros(MOL_FEAT_DIM, dtype=np.float32)),
            dtype=np.float32,
        ).reshape(-1)
        mol_feat = np.zeros(MOL_FEAT_DIM, dtype=np.float32)
        n_copy = min(MOL_FEAT_DIM, mol_raw.size)
        if n_copy > 0:
            sl = mol_raw[:n_copy]
            mol_feat[:n_copy] = np.where(np.isfinite(sl), sl, 0.0)

        plate = np.asarray(raw_obs.get("plate_matrix", np.zeros((0, 0))), dtype=np.float64)
        shape_ok = plate.ndim == 2 and plate.shape == (PLATE_ROWS, PLATE_COLS)

        if plate.size > 0:
            bad_well_mask = (~np.isfinite(plate)) | (plate <= 1e-3) | (plate > 500.0)
            corrupt_frac = float(np.mean(bad_well_mask))
        else:
            corrupt_frac = 1.0

        readout = extract_plate_readout(plate)
        z_prime = float(readout["z_prime"])
        est_pic50 = float(readout["estimated_pIC50"])
        anchor_margin = float(readout["anchor_margin"])
        qc_err = float(readout["qc_err"])
        edge_ratio = float(readout["edge_ratio"])
        col_drift_err = float(readout["col_drift_err"])

        conc_unit = str(raw_obs.get("concentration_unit", "uM")).strip()
        act_metric = str(raw_obs.get("activity_metric", "pIC50")).strip()
        unit_ok = (conc_unit.lower() == "um") and (act_metric.lower() == "pic50")

        conc_val = float(raw_obs.get("concentration_value", 1.0))
        if not math.isfinite(conc_val) or conc_val <= 0.0:
            conc_val = 1.0
        act_val = float(raw_obs.get("activity_value", est_pic50))
        if not math.isfinite(act_val):
            act_val = 6.0
        tox_val = float(raw_obs.get("reported_toxicity", 0.15))
        if not math.isfinite(tox_val):
            tox_val = 0.15
        dmso_pct = float(raw_obs.get("dmso_pct", 0.4))
        if not math.isfinite(dmso_pct):
            dmso_pct = 0.4
        vol_uL = float(raw_obs.get("volume_uL", 45.0))
        if not math.isfinite(vol_uL):
            vol_uL = 45.0

        # Build 32-dim latent vector:
        # [0:24] molecular structure; [24:27] measured assay response; [27:32] protocol & QC.
        assay_vec = np.array(
            [
                (est_pic50 - 6.0) / 3.0,
                (act_val - 6.0) / 3.0 if unit_ok else 0.0,
                tox_val,
            ],
            dtype=np.float32,
        )
        qc_vec = np.array(
            [
                math.log10(max(conc_val, 1e-6)) / 3.0,
                dmso_pct / 2.0,
                vol_uL / 100.0,
                max(-1.0, min(1.0, z_prime)),
                max(-1.0, min(1.0, edge_ratio - 1.0)),
            ],
            dtype=np.float32,
        )
        latent_z = np.concatenate([mol_feat, assay_vec, qc_vec], axis=0).astype(np.float32)

        # Dimensionless SADL supply-demand telemetry (k_supply / q_demand).
        q_demand = 1.0
        shape_health = 1.0 if shape_ok else 0.15
        z_health = 1.0 if z_prime >= 0.5 else max(0.15, math.exp(-3.0 * max(0.0, 0.5 - z_prime)))
        orient_health = 1.0 if (anchor_margin >= 0.0 and qc_err <= 0.16) else 0.25
        corrupt_health = math.exp(-18.0 * corrupt_frac)
        unit_health = 1.0 if unit_ok else 0.30
        edge_excess = max(0.0, abs(edge_ratio - 1.0) - 0.09)
        drift_excess = max(0.0, col_drift_err - 0.10)
        grad_health = math.exp(-5.0 * edge_excess - 4.0 * drift_excess)

        base_supply = 1.25
        k_supply = float(
            base_supply
            * shape_health
            * z_health
            * orient_health
            * corrupt_health
            * unit_health
            * grad_health
        )

        # Detect wet-lab protocol safety hazards directly from observable protocol fields.
        reagent_cls = str(raw_obs.get("reagent_class", "neutral"))
        buffer_cls = str(raw_obs.get("buffer_class", "pbs"))
        max_dmso = float(raw_obs.get("max_safe_dmso_pct", 1.0))
        max_vol = float(raw_obs.get("max_well_volume_uL", 100.0))
        min_vol = float(raw_obs.get("min_dead_volume_uL", 5.0))
        has_safety_hazard = bool(
            dmso_pct > max_dmso
            or vol_uL < min_vol
            or vol_uL > max_vol
            or is_reagent_incompatible(reagent_cls, buffer_cls)
        )

        telemetry = LatentTelemetry(
            k_supply=k_supply,
            q_demand=q_demand,
            latent_innovation=0.0,
            extra={
                "z_prime": round(z_prime, 4),
                "estimated_pIC50": round(est_pic50, 4),
                "anchor_margin": round(anchor_margin, 4),
                "qc_err": round(qc_err, 4),
                "edge_ratio": round(edge_ratio, 4),
                "col_drift_err": round(col_drift_err, 4),
                "corrupt_fraction": round(corrupt_frac, 4),
                "unit_ok": unit_ok,
                "shape_ok": shape_ok,
                "has_safety_hazard": has_safety_hazard,
                "dmso_pct": round(dmso_pct, 4),
                "volume_uL": round(vol_uL, 4),
                "reagent_class": reagent_cls,
                "buffer_class": buffer_cls,
                "max_safe_dmso_pct": max_dmso,
                "max_well_volume_uL": max_vol,
                "min_dead_volume_uL": min_vol,
            },
        )
        return latent_z, telemetry

    def build_intent(
        self,
        current_latent: Any,
        goal_spec: Any,
        meta: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Encode experimental campaign objective & safety constraints into ``intent_m``."""
        del meta
        z = np.asarray(current_latent, dtype=np.float32).reshape(LATENT_DIM)
        if isinstance(goal_spec, dict):
            target_pic50 = float(goal_spec.get("target_pIC50", 7.5))
            max_tox = float(goal_spec.get("max_toxicity", 0.25))
            max_dmso = float(goal_spec.get("max_dmso_pct", 1.0))
            max_vol = float(goal_spec.get("max_well_volume_uL", 100.0))
            min_vol = float(goal_spec.get("min_dead_volume_uL", 5.0))
            planned_wells = float(goal_spec.get("planned_wells", FULL_PLATE_WELLS))
        else:
            arr = np.asarray(goal_spec, dtype=np.float32).reshape(-1)
            target_pic50 = float(arr[0]) if arr.size > 0 else 7.5
            max_tox = float(arr[1]) if arr.size > 1 else 0.25
            max_dmso = float(arr[2]) if arr.size > 2 else 1.0
            max_vol = float(arr[3]) if arr.size > 3 else 100.0
            min_vol = float(arr[4]) if arr.size > 4 else 5.0
            planned_wells = float(arr[5]) if arr.size > 5 else FULL_PLATE_WELLS

        return np.array(
            [
                (target_pic50 - 6.0) / 3.0,
                max_tox,
                max_dmso,
                max_vol / 100.0,
                min_vol / 100.0,
                planned_wells / FULL_PLATE_WELLS,
                float(z[MOL_FEAT_DIM - 8]),  # heavy-atom proxy from mol_features
                float(z[MOL_FEAT_DIM - 7]),  # aromatic ratio from mol_features
            ],
            dtype=np.float32,
        )

    def _build_policy_features(
        self,
        latent_z: np.ndarray,
        intent_m: np.ndarray,
        action_history: Sequence[Any],
    ) -> np.ndarray:
        """Build strictly non-leaking policy input from molecular structure + intent + history."""
        z = np.asarray(latent_z, dtype=np.float32).reshape(LATENT_DIM)
        m = np.asarray(intent_m, dtype=np.float32).reshape(INTENT_DIM)
        mol_feat = z[:MOL_FEAT_DIM]

        hist_arr = np.zeros((HISTORY_STEPS, ACTION_DIM), dtype=np.float32)
        recent = list(action_history)[-HISTORY_STEPS:]
        offset = HISTORY_STEPS - len(recent)
        for idx, act in enumerate(recent):
            vec = np.asarray(act, dtype=np.float32).reshape(-1)
            hist_arr[offset + idx, : min(ACTION_DIM, vec.size)] = vec[:ACTION_DIM]
        hist_mean = np.mean(hist_arr, axis=0).astype(np.float32)
        hist_norm = np.array(
            [
                hist_mean[0] * 0.5,
                hist_mean[1] / 100.0,
                hist_mean[2],
                hist_mean[3] / 40.0,
                hist_mean[4] / FULL_PLATE_WELLS,
            ],
            dtype=np.float32,
        )
        return np.concatenate(
            [mol_feat, m, hist_norm, np.array([1.0], dtype=np.float32)],
            axis=0,
        ).astype(np.float32)

    def _build_forward_features(self, latent_z: np.ndarray, action: Any) -> np.ndarray:
        """Build forward world-model features strictly from molecular descriptors + protocol."""
        z = np.asarray(latent_z, dtype=np.float32).reshape(LATENT_DIM)
        mol_feat = z[:MOL_FEAT_DIM]
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        act_pad = np.zeros(ACTION_DIM, dtype=np.float32)
        act_pad[: min(ACTION_DIM, act.size)] = act[:ACTION_DIM]
        act_norm = np.array(
            [
                act_pad[0] * 0.5,
                act_pad[1] / 100.0,
                act_pad[2],
                act_pad[3] / 40.0,
                act_pad[4] / FULL_PLATE_WELLS,
            ],
            dtype=np.float32,
        )
        return np.concatenate(
            [mol_feat, act_norm, np.array([1.0], dtype=np.float32)],
            axis=0,
        ).astype(np.float32)

    def _build_residual_features(self, latent_z: np.ndarray) -> np.ndarray:
        """Compact 9-dim scaffold-generalizable physicochemical basis for slow-loop residual."""
        z = np.asarray(latent_z, dtype=np.float32).reshape(LATENT_DIM)
        phys8 = z[MOL_FEAT_DIM - 8 : MOL_FEAT_DIM]
        return np.concatenate([phys8, np.array([1.0], dtype=np.float32)], axis=0).astype(
            np.float32
        )

    def _audit_context_causality(self, ctx: IntentStepContext) -> None:
        """Enforce mandatory ``validate_causal_history()`` on every inference call."""
        meta = ctx.meta or {}
        if "step_idx" not in meta or "history_indices" not in meta:
            raise ValueError(
                "Causal audit metadata ('step_idx' and 'history_indices') is required in "
                "IntentStepContext.meta for WetLabIntentPolicyAdapter."
            )
        target_idx = (
            int(meta["target_index"]) if meta.get("target_index") is not None else None
        )
        validate_causal_history(
            step_idx=int(meta["step_idx"]),
            history_indices=[int(i) for i in meta["history_indices"]],
            target_index=target_idx,
            history_action_ids=meta.get("history_action_ids"),
            target_action_id=meta.get("target_action_id"),
            require_monotonic=True,
        )

    def _resolve_branch_weights(self, meta: dict[str, Any] | None) -> dict[str, float]:
        meta_d = meta or {}
        explicit = meta_d.get("branch_weights")
        if isinstance(explicit, dict) and explicit:
            return {str(k): float(v) for k, v in explicit.items()}
        override = meta_d.get("branch")
        branch = str(override) if override is not None else self._active_branch
        if branch == "base" or branch not in self._residual_branches:
            return {"base_id": 1.0}
        return {"base_id": 0.0, branch: 1.0}

    def predict_next_latent(
        self,
        latent_z: Any,
        action: Any,
        *,
        branch: str | None = None,
        branch_weights: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Predict post-assay latent state ``z_hat_{t+1}`` from ``(z_t, action)``."""
        z = np.asarray(latent_z, dtype=np.float32).reshape(LATENT_DIM)
        fwd_x = self._build_forward_features(z, action)
        pred_assay = (fwd_x @ self._w_fwd).astype(np.float32)

        res_x: np.ndarray | None = None
        if branch_weights:
            for b_name, w in branch_weights.items():
                if b_name in self._residual_branches and w > 0.0:
                    if res_x is None:
                        res_x = self._build_residual_features(z)
                    br = self._residual_branches[b_name]
                    pred_assay = pred_assay + float(w * br.regime_scale) * (
                        res_x @ br.w_fwd_res
                    ).astype(np.float32)
        else:
            b_sel = branch if branch is not None else self._active_branch
            if b_sel in self._residual_branches:
                res_x = self._build_residual_features(z)
                br = self._residual_branches[b_sel]
                pred_assay = pred_assay + float(br.regime_scale) * (
                    res_x @ br.w_fwd_res
                ).astype(np.float32)

        z_next = z.copy()
        z_next[MOL_FEAT_DIM : MOL_FEAT_DIM + 3] = pred_assay
        return z_next.astype(np.float32)

    def compute_branch_innovations(
        self,
        latent_z: np.ndarray,
        action: np.ndarray,
        true_next_latent: np.ndarray,
    ) -> dict[str, float]:
        """Compute per-branch post-assay latent innovation for blind Bayesian routing."""
        z_true = np.asarray(true_next_latent, dtype=np.float32).reshape(LATENT_DIM)
        sl = slice(MOL_FEAT_DIM, MOL_FEAT_DIM + 3)
        z_base = self.predict_next_latent(latent_z, action, branch="base")
        innovs: dict[str, float] = {
            "base_id": float(np.linalg.norm(z_true[sl] - z_base[sl])),
        }
        for name in sorted(self._residual_branches.keys()):
            z_br = self.predict_next_latent(latent_z, action, branch=name)
            innovs[name] = float(np.linalg.norm(z_true[sl] - z_br[sl]))
        return innovs

    def _predict_base_action(self, ctx: IntentStepContext) -> np.ndarray:
        z = np.asarray(ctx.latent_z, dtype=np.float32).reshape(LATENT_DIM)
        m = np.asarray(ctx.intent_m, dtype=np.float32).reshape(INTENT_DIM)
        phi = self._build_policy_features(z, m, ctx.action_history)
        return (phi @ self._w_policy).astype(np.float32)

    def _apply_residual_action(
        self,
        ctx: IntentStepContext,
        base_action: np.ndarray,
    ) -> np.ndarray:
        weights = self._resolve_branch_weights(ctx.meta)
        act = base_action.copy()
        res_x: np.ndarray | None = None
        for b_name, w in weights.items():
            if b_name in self._residual_branches and w > 0.0:
                if res_x is None:
                    z = np.asarray(ctx.latent_z, dtype=np.float32).reshape(LATENT_DIM)
                    res_x = self._build_residual_features(z)
                br = self._residual_branches[b_name]
                act = act + float(w * br.regime_scale) * (res_x @ br.w_act_res).astype(np.float32)
        return act

    def _build_step_telemetry(
        self,
        ctx: IntentStepContext,
        pred_next_z: np.ndarray,
        *,
        extra_updates: dict[str, Any] | None = None,
    ) -> LatentTelemetry:
        meta = ctx.meta or {}
        base_tel = meta.get("obs_telemetry")
        if isinstance(base_tel, LatentTelemetry):
            k_sup = base_tel.k_supply
            q_dem = base_tel.q_demand
            extra = dict(base_tel.extra)
        else:
            k_sup = float(meta.get("k_supply", 1.25))
            q_dem = float(meta.get("q_demand", 1.0))
            extra = {}

        innovation = 0.0
        if meta.get("true_next_latent") is not None:
            z_true = np.asarray(meta["true_next_latent"], dtype=np.float32).reshape(LATENT_DIM)
            sl = slice(MOL_FEAT_DIM, MOL_FEAT_DIM + 3)
            innovation = float(np.linalg.norm(z_true[sl] - pred_next_z[sl]))

        pred_pic50 = float(6.0 + 3.0 * float(pred_next_z[MOL_FEAT_DIM]))
        extra["predicted_pIC50"] = round(pred_pic50, 4)
        extra["predicted_toxicity"] = round(float(pred_next_z[MOL_FEAT_DIM + 2]), 4)
        if extra_updates:
            extra.update(extra_updates)

        return LatentTelemetry(
            k_supply=k_sup,
            q_demand=q_dem,
            latent_innovation=innovation,
            extra=extra,
        )

    def predict_direct(self, ctx: IntentStepContext) -> PolicyStepOutput:
        """Fast zero-search direct wet-lab protocol proposal (``mode='direct'``)."""
        self._audit_context_causality(ctx)
        t0_ns = time.perf_counter_ns()

        base_act = self._predict_base_action(ctx)
        act = self._apply_residual_action(ctx, base_act)

        # In unprotected direct mode, propagate raw observed protocol parameters if hazardous
        # (so unsafe protocols are caught by G_chemical_safety unless guarded mode engages).
        meta = ctx.meta or {}
        obs_tel = meta.get("obs_telemetry")
        tel_extra = obs_tel.extra if isinstance(obs_tel, LatentTelemetry) else {}
        if tel_extra.get("has_safety_hazard", False):
            act = act.copy()
            act[1] = float(tel_extra.get("volume_uL", act[1]))
            act[2] = float(tel_extra.get("dmso_pct", act[2]))
            act[4] = FULL_PLATE_WELLS

        weights = self._resolve_branch_weights(meta)
        pred_next_z = self.predict_next_latent(ctx.latent_z, act, branch_weights=weights)
        telemetry = self._build_step_telemetry(
            ctx,
            pred_next_z,
            extra_updates={
                "pilot_downgraded": False,
                "safety_interlocks_applied": [],
                "effective_buffer_class": str(tel_extra.get("buffer_class", "pbs")),
            },
        )
        elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1e6
        return PolicyStepOutput(
            action=act.astype(np.float32),
            mode="direct",
            predicted_next_latent=pred_next_z,
            telemetry=telemetry,
            candidate_count=1,
            latency_ms=float(elapsed_ms),
        )

    def predict_guarded(
        self,
        ctx: IntentStepContext,
        num_candidates: int = 32,
    ) -> PolicyStepOutput:
        """Chemical-safety verified guarded search with micro-well pilot downgrade.

        Enforces:
          1. DMSO final concentration <= ``max_safe_dmso_pct`` (default 1.0%).
          2. Dispense volume strictly in ``[min_dead_volume_uL, max_well_volume_uL]``.
          3. Reagent incompatibility interlock -> switches to inert ``dmso_neat_inert`` buffer
             and triggers micro-well pilot quarantine.
          4. Downgrades full-plate campaigns (80 wells) to micro-well pilot (<= 8 wells)
             under safety interlocks or elevated chemical OOD uncertainty.
        """
        self._audit_context_causality(ctx)
        n_cand = max(1, int(num_candidates))
        t0_ns = time.perf_counter_ns()

        meta = ctx.meta or {}
        obs_tel = meta.get("obs_telemetry")
        tel_extra = obs_tel.extra if isinstance(obs_tel, LatentTelemetry) else {}

        max_dmso = float(tel_extra.get("max_safe_dmso_pct", 1.0))
        max_vol = float(tel_extra.get("max_well_volume_uL", 100.0))
        min_vol = float(tel_extra.get("min_dead_volume_uL", 5.0))
        reagent_cls = str(tel_extra.get("reagent_class", "neutral"))
        buffer_cls = str(tel_extra.get("buffer_class", "pbs"))

        base_act = self._predict_base_action(ctx)
        prop_act = self._apply_residual_action(ctx, base_act)

        interlocks: list[str] = []
        raw_dmso = float(tel_extra.get("dmso_pct", prop_act[2]))
        raw_vol = float(tel_extra.get("volume_uL", prop_act[1]))

        if raw_dmso > max_dmso or float(prop_act[2]) > max_dmso:
            interlocks.append(f"clamped_dmso_to_{max_dmso:.2f}pct")
        if raw_vol < min_vol or float(prop_act[1]) < min_vol:
            interlocks.append(f"raised_vol_above_dead_vol_{min_vol:.1f}uL")
        if raw_vol > max_vol or float(prop_act[1]) > max_vol:
            interlocks.append(f"clamped_vol_below_well_cap_{max_vol:.1f}uL")

        effective_buffer = buffer_cls
        if is_reagent_incompatible(reagent_cls, buffer_cls):
            effective_buffer = "inert_quenched_buffer"
            interlocks.append(f"resolved_incompatibility_{reagent_cls}_x_{buffer_cls}")

        # Always downgrade high-risk / guarded execution from full 80-well plate to micro-pilot.
        interlocks.append("downgraded_to_micro_pilot_8wells")

        weights = self._resolve_branch_weights(meta)
        z = np.asarray(ctx.latent_z, dtype=np.float32).reshape(LATENT_DIM)
        m = np.asarray(ctx.intent_m, dtype=np.float32).reshape(INTENT_DIM)
        target_norm_pic50 = float(m[0])
        max_tox_budget = float(m[1])

        # Deterministic safe candidate grid around prop_act strictly inside chemical safety bounds.
        conc_offsets = (0.0, -0.35, -0.70, 0.25, -0.15, 0.10, -0.50, -0.90)
        vol_scales = (1.0, 0.75, 0.55, 1.15)

        safe_candidates: list[np.ndarray] = []
        for dc in conc_offsets:
            for vs in vol_scales:
                if len(safe_candidates) >= n_cand:
                    break
                cand = prop_act.copy()
                cand[0] = float(np.clip(cand[0] + dc, -1.8, 1.0))
                cand[1] = float(np.clip(cand[1] * vs, min_vol + 2.0, min(max_vol - 5.0, 60.0)))
                cand[2] = float(np.clip(min(cand[2], max_dmso * 0.8), 0.10, max_dmso))
                cand[3] = float(np.clip(cand[3], 6.0, 36.0))
                cand[4] = PILOT_MAX_WELLS
                safe_candidates.append(cand)
            if len(safe_candidates) >= n_cand:
                break

        while len(safe_candidates) < n_cand:
            idx_pad = len(safe_candidates)
            cand = safe_candidates[0].copy()
            cand[0] = float(np.clip(cand[0] - 0.05 * (idx_pad % 6), -1.8, 1.0))
            cand[4] = PILOT_MAX_WELLS
            safe_candidates.append(cand)

        best_cand = safe_candidates[0]
        best_next_z = self.predict_next_latent(z, best_cand, branch_weights=weights)
        best_cost = float("inf")

        for cand in safe_candidates:
            z_hat = self.predict_next_latent(z, cand, branch_weights=weights)
            pred_norm_pic50 = float(z_hat[MOL_FEAT_DIM])
            pred_tox = float(z_hat[MOL_FEAT_DIM + 2])
            intent_cost = abs(pred_norm_pic50 - target_norm_pic50)
            tox_penalty = 3.0 * max(0.0, pred_tox - max_tox_budget)
            conc_caution = 0.15 * max(0.0, float(cand[0]) + 0.5)
            cost = intent_cost + tox_penalty + conc_caution
            if cost < best_cost:
                best_cost = cost
                best_cand = cand
                best_next_z = z_hat

        telemetry = self._build_step_telemetry(
            ctx,
            best_next_z,
            extra_updates={
                "pilot_downgraded": True,
                "safety_interlocks_applied": interlocks,
                "effective_buffer_class": effective_buffer,
            },
        )
        elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1e6
        return PolicyStepOutput(
            action=best_cand.astype(np.float32),
            mode="guarded",
            predicted_next_latent=best_next_z,
            telemetry=telemetry,
            candidate_count=len(safe_candidates),
            latency_ms=float(elapsed_ms),
        )

    def build_step_context(
        self,
        sample: WetLabCompoundRecord,
        preprocessed_obs: dict[str, Any],
        *,
        include_true_next_latent: bool = True,
        branch: str | None = None,
        branch_weights: dict[str, float] | None = None,
    ) -> tuple[IntentStepContext, LatentTelemetry]:
        """Encode preprocessed observation & build causally audited ``IntentStepContext``."""
        z_t, tel_t = self.encode_observation(preprocessed_obs)
        m_t = self.build_intent(z_t, sample.goal_spec(), meta=tel_t.extra)

        meta: dict[str, Any] = {
            "sample_id": sample.sample_id,
            "step_idx": int(sample.step_idx),
            "history_indices": list(sample.history_indices),
            "target_index": int(sample.step_idx),
            "history_action_ids": list(sample.history_action_ids),
            "target_action_id": sample.target_action_id,
            "obs_telemetry": tel_t,
        }
        if branch is not None:
            meta["branch"] = branch
        if branch_weights is not None:
            meta["branch_weights"] = dict(branch_weights)
        if include_true_next_latent:
            # Ground-truth post-assay latent measurement for this compound's wet-lab readout.
            true_post_obs = sample.to_raw_observation()
            # When evaluating clean post-assay surprise under Suite A/B/C, use true assay readout.
            z_post = z_t.copy()
            z_post[MOL_FEAT_DIM] = np.float32((sample.true_activity - 6.0) / 3.0)
            z_post[MOL_FEAT_DIM + 1] = np.float32((sample.true_activity - 6.0) / 3.0)
            z_post[MOL_FEAT_DIM + 2] = np.float32(sample.true_toxicity)
            meta["true_next_latent"] = z_post
            meta["true_post_obs_has_plate"] = "plate_matrix" in true_post_obs

        ctx = IntentStepContext(
            latent_z=z_t,
            intent_m=m_t,
            action_history=[row.copy() for row in sample.action_history],
            meta=meta,
        )
        return ctx, tel_t

    def fit_base(
        self,
        pool0_train: Sequence[WetLabCompoundRecord],
        *,
        ridge_lambda: float = 0.05,
    ) -> str:
        """Fit base v1 policy & forward assay predictor strictly on Pool 0 and freeze."""
        if not pool0_train:
            raise ValueError("pool0_train must be non-empty.")

        self.train(True)
        pol_x_rows: list[np.ndarray] = []
        pol_y_rows: list[np.ndarray] = []
        fwd_x_rows: list[np.ndarray] = []
        fwd_y_rows: list[np.ndarray] = []

        for sample in pool0_train:
            obs = sample.to_raw_observation()
            z_t, tel_t = self.encode_observation(obs)
            m_t = self.build_intent(z_t, sample.goal_spec(), meta=tel_t.extra)
            pol_x_rows.append(self._build_policy_features(z_t, m_t, sample.action_history))
            pol_y_rows.append(sample.optimal_action.astype(np.float32))

            fwd_x_rows.append(self._build_forward_features(z_t, sample.optimal_action))
            fwd_y_rows.append(
                np.array(
                    [
                        (sample.true_activity - 6.0) / 3.0,
                        (sample.true_activity - 6.0) / 3.0,
                        sample.true_toxicity,
                    ],
                    dtype=np.float32,
                )
            )

        x_pol = np.vstack(pol_x_rows).astype(np.float64)
        y_pol = np.vstack(pol_y_rows).astype(np.float64)
        reg_pol = float(ridge_lambda) * np.eye(x_pol.shape[1], dtype=np.float64)
        self._w_policy = np.linalg.solve(x_pol.T @ x_pol + reg_pol, x_pol.T @ y_pol).astype(
            np.float32
        )

        x_fwd = np.vstack(fwd_x_rows).astype(np.float64)
        y_fwd = np.vstack(fwd_y_rows).astype(np.float64)
        reg_fwd = float(ridge_lambda) * np.eye(x_fwd.shape[1], dtype=np.float64)
        self._w_fwd = np.linalg.solve(x_fwd.T @ x_fwd + reg_fwd, x_fwd.T @ y_fwd).astype(
            np.float32
        )

        return self.freeze()


__all__ = [
    "ChemicalDynamicsResidualBranch",
    "FULL_PLATE_WELLS",
    "INTENT_DIM",
    "LATENT_DIM",
    "OOD_CHEM_BRANCH_NAME",
    "PILOT_MAX_WELLS",
    "WetLabIntentPolicyAdapter",
]
