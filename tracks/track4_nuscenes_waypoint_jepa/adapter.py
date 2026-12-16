# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Waypoint-intent JEPA planning adapter inheriting phys_harness.IntentPolicyAdapter."""

from __future__ import annotations

import copy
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
from tracks.track4_nuscenes_waypoint_jepa.data_pipeline import (
    BEV_FEATURE_DIM,
    BEV_NUM_SECTORS,
    FUTURE_HORIZON,
    HISTORY_STEPS,
    WaypointSample,
    extract_bev_features,
    transform_points_se3,
    wrap_angle,
)

LATENT_DIM: int = 32
INTENT_DIM: int = 16
EGO_STATE_DIM: int = 6
CONTROL_DIM: int = 3


def integrate_controls_to_trajectory(controls: np.ndarray) -> np.ndarray:
    """Integrate per-step local deltas (T, 3) [dx, dy, dyaw] into ego trajectory (T, 3)."""
    ctrl = np.asarray(controls, dtype=np.float32).reshape(FUTURE_HORIZON, CONTROL_DIM)
    traj = np.zeros_like(ctrl)
    cum_x = 0.0
    cum_y = 0.0
    cum_yaw = 0.0
    for k in range(FUTURE_HORIZON):
        cum_x += float(ctrl[k, 0])
        cum_y += float(ctrl[k, 1])
        cum_yaw = wrap_angle(cum_yaw + float(ctrl[k, 2]))
        traj[k] = np.array([cum_x, cum_y, cum_yaw], dtype=np.float32)
    return traj


def _bev_spectral_erank(bev: np.ndarray) -> float:
    """Compute Shannon-entropy effective rank of the 16-sector BEV geometric energy."""
    sectors = bev[: BEV_NUM_SECTORS * 3].reshape(BEV_NUM_SECTORS, 3)
    energy = np.linalg.norm(sectors, axis=1) + 1e-6
    probs = energy / float(np.sum(energy))
    entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1e-12))))
    return float(math.exp(entropy))


def _geodesic_rotation_error(rot_a: np.ndarray, rot_b: np.ndarray) -> tuple[float, float]:
    """Compute SO(3) geodesic angle (rad) and signed Z-yaw discrepancy between rot_a and rot_b."""
    r_delta = np.asarray(rot_a, dtype=np.float64) @ np.asarray(rot_b, dtype=np.float64).T
    trace_val = float(np.trace(r_delta))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace_val - 1.0)))
    theta = float(math.acos(cos_theta))
    yaw_err = float(math.atan2(float(r_delta[1, 0]), float(r_delta[0, 0])))
    return theta, yaw_err


@dataclass(slots=True)
class WetDynamicsResidualBranch:
    """Modular slow-loop dynamics residual branch keeping base weights bit-exact frozen."""

    name: str
    w_ctrl_res: np.ndarray  # (D_res, FUTURE_HORIZON * 3) float32
    w_lat_res: np.ndarray  # (D_lat_res, LATENT_DIM) float32
    regime_scale: float = 1.0

    def clone(self) -> WetDynamicsResidualBranch:
        return WetDynamicsResidualBranch(
            name=self.name,
            w_ctrl_res=self.w_ctrl_res.copy(),
            w_lat_res=self.w_lat_res.copy(),
            regime_scale=float(self.regime_scale),
        )


class NuScenesWaypointJEPAAdapter(IntentPolicyAdapter):
    """Frozen waypoint-intent JEPA planner with causal auditing, Guarded search & residual branch.

    Replaces future goal-image conditioning ``z_g`` with ego-centric navigation waypoint
    intent ``m_t^{nav} = build_intent(z_t, [wp_x, wp_y, wp_heading, target_speed])``.
    """

    def __init__(
        self,
        *,
        model_id: str = "track4-nuscenes-waypoint-jepa-v1",
        seed: int = 42,
    ) -> None:
        self._model_id: str = model_id
        self._seed: int = int(seed)
        self._eval_mode: bool = True
        self._frozen: bool = True
        self._requires_grad: bool = False
        self._active_branch: str = "base"

        rng = np.random.default_rng(self._seed)
        # Encoder projection: [ego_state(6), bev(52)] -> latent_z(32)
        in_enc = EGO_STATE_DIM + BEV_FEATURE_DIM
        self._w_enc: np.ndarray = (
            rng.normal(0.0, 1.0 / math.sqrt(in_enc), size=(in_enc, LATENT_DIM - EGO_STATE_DIM))
            .astype(np.float32)
        )
        self._b_enc: np.ndarray = np.zeros(LATENT_DIM - EGO_STATE_DIM, dtype=np.float32)

        # Waypoint intent encoder: [raw_wp_feats(12), z_summary(4)] -> intent_m(16)
        self._w_intent: np.ndarray = np.eye(INTENT_DIM, dtype=np.float32)
        self._b_intent: np.ndarray = np.zeros(INTENT_DIM, dtype=np.float32)

        # Policy head: phi(z, m, history, kinematic_cross) -> (FUTURE_HORIZON * 3)
        self._policy_feat_dim: int = LATENT_DIM + INTENT_DIM + HISTORY_STEPS * CONTROL_DIM + 13
        self._w_policy: np.ndarray = np.zeros(
            (self._policy_feat_dim, FUTURE_HORIZON * CONTROL_DIM),
            dtype=np.float32,
        )

        # Forward one-step latent predictor: [z_t(32), a0(3), kin_cross(6), bias(1)] -> z_{t+1}(32)
        self._fwd_feat_dim: int = LATENT_DIM + CONTROL_DIM + 7
        self._w_fwd: np.ndarray = np.zeros((self._fwd_feat_dim, LATENT_DIM), dtype=np.float32)

        # Modular residual branches registered by slow-loop JEPA RSI (v1 -> v2).
        self._residual_branches: dict[str, WetDynamicsResidualBranch] = {}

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

    def eval(self) -> NuScenesWaypointJEPAAdapter:
        """Switch adapter to deterministic evaluation mode."""
        self._eval_mode = True
        return self

    def train(self, mode: bool = True) -> NuScenesWaypointJEPAAdapter:
        """Switch training/eval flag (must be frozen via ``freeze()`` before inference)."""
        self._eval_mode = not bool(mode)
        self._requires_grad = bool(mode)
        self._frozen = not bool(mode)
        return self

    def freeze(self) -> str:
        """Freeze adapter in eval() mode, disable parameter updates, and return SHA-256."""
        self._eval_mode = True
        self._requires_grad = False
        self._frozen = True
        return self.weight_fingerprint()

    def set_active_branch(self, branch_name: str) -> None:
        """Select active branch ('base' or a registered residual branch name)."""
        if branch_name != "base" and branch_name not in self._residual_branches:
            raise ValueError(f"Unknown residual branch '{branch_name}'.")
        self._active_branch = branch_name

    def has_residual_branch(self, branch_name: str) -> bool:
        return branch_name in self._residual_branches

    def register_residual_branch(self, branch: WetDynamicsResidualBranch) -> None:
        self._residual_branches[branch.name] = branch.clone()

    def weight_fingerprint(self) -> str:
        """Compute deterministic 64-char SHA-256 over all base & residual weight arrays."""
        chunks: list[bytes] = [
            b"w_enc",
            np.ascontiguousarray(self._w_enc, dtype=np.float32).tobytes(),
            b"b_enc",
            np.ascontiguousarray(self._b_enc, dtype=np.float32).tobytes(),
            b"w_intent",
            np.ascontiguousarray(self._w_intent, dtype=np.float32).tobytes(),
            b"b_intent",
            np.ascontiguousarray(self._b_intent, dtype=np.float32).tobytes(),
            b"w_policy",
            np.ascontiguousarray(self._w_policy, dtype=np.float32).tobytes(),
            b"w_fwd",
            np.ascontiguousarray(self._w_fwd, dtype=np.float32).tobytes(),
        ]
        for name in sorted(self._residual_branches.keys()):
            br = self._residual_branches[name]
            chunks.append(f"branch:{name}".encode())
            chunks.append(np.ascontiguousarray(br.w_ctrl_res, dtype=np.float32).tobytes())
            chunks.append(np.ascontiguousarray(br.w_lat_res, dtype=np.float32).tobytes())
            chunks.append(np.array([br.regime_scale], dtype=np.float32).tobytes())
        return FrozenModelAdapter.sha256_from_chunks(chunks)

    def snapshot_weights(self) -> dict[str, Any]:
        """Deep-copy all weights and branch registry for atomic slow-loop rollback."""
        return {
            "model_id": self._model_id,
            "active_branch": self._active_branch,
            "w_enc": self._w_enc.copy(),
            "b_enc": self._b_enc.copy(),
            "w_intent": self._w_intent.copy(),
            "b_intent": self._b_intent.copy(),
            "w_policy": self._w_policy.copy(),
            "w_fwd": self._w_fwd.copy(),
            "residual_branches": {
                k: v.clone() for k, v in self._residual_branches.items()
            },
        }

    def restore_weights(self, snapshot: dict[str, Any]) -> None:
        """Atomically restore all weights and branches from a snapshot."""
        self._model_id = str(snapshot["model_id"])
        self._active_branch = str(snapshot["active_branch"])
        self._w_enc = np.asarray(snapshot["w_enc"], dtype=np.float32).copy()
        self._b_enc = np.asarray(snapshot["b_enc"], dtype=np.float32).copy()
        self._w_intent = np.asarray(snapshot["w_intent"], dtype=np.float32).copy()
        self._b_intent = np.asarray(snapshot["b_intent"], dtype=np.float32).copy()
        self._w_policy = np.asarray(snapshot["w_policy"], dtype=np.float32).copy()
        self._w_fwd = np.asarray(snapshot["w_fwd"], dtype=np.float32).copy()
        self._residual_branches = {
            k: v.clone() for k, v in snapshot["residual_branches"].items()
        }

    def encode_observation(
        self,
        raw_obs: Any,
        meta: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, LatentTelemetry]:
        """Encode ego kinematics + LiDAR BEV geometry into ``(latent_z, LatentTelemetry)``.

        Computes dimensionless SADL supply-demand ratio ``k_supply / q_demand`` strictly
        from observable point-cloud geometry, ground-plane chirality, impulse outlier ratio,
        and SO(3) extrinsic consistency (never inspects ground-truth perturbation tags).
        """
        del meta
        if not isinstance(raw_obs, dict):
            raise TypeError(f"Expected dict raw_obs, got {type(raw_obs).__name__}.")

        pts_sensor = np.asarray(
            raw_obs.get("lidar_points_sensor", np.zeros((0, 3))),
            dtype=np.float64,
        )
        lidar_to_ego = np.asarray(
            raw_obs.get("lidar_to_ego", np.eye(4, dtype=np.float64)),
            dtype=np.float64,
        ).reshape(4, 4)
        nominal_l2e = np.asarray(
            raw_obs.get("nominal_lidar_to_ego", lidar_to_ego),
            dtype=np.float64,
        ).reshape(4, 4)
        lidar_frame = str(raw_obs.get("lidar_frame", "FLU")).upper()
        ego_state = np.asarray(
            raw_obs.get("ego_state", np.zeros(EGO_STATE_DIM, dtype=np.float32)),
            dtype=np.float32,
        ).reshape(EGO_STATE_DIM)
        ego_state = np.where(np.isfinite(ego_state), ego_state, 0.0).astype(np.float32)

        # Transform sensor points into ego frame (or reuse precomputed pts_ego if present).
        if "pts_ego" in raw_obs and raw_obs["pts_ego"] is not None:
            pts_ego = np.asarray(raw_obs["pts_ego"], dtype=np.float64)
        else:
            if not np.all(np.isfinite(lidar_to_ego)):
                pts_ego = np.zeros((0, 3), dtype=np.float64)
            else:
                pts_ego = transform_points_se3(pts_sensor, lidar_to_ego)

        # Compute observable geometric health diagnostics (zero label cheating).
        finite_pts = (
            pts_ego[np.all(np.isfinite(pts_ego), axis=1)]
            if pts_ego.ndim == 2 and pts_ego.shape[1] == 3 and pts_ego.shape[0] > 0
            else np.zeros((0, 3), dtype=np.float64)
        )
        n_total = max(int(pts_ego.shape[0]) if pts_ego.ndim == 2 else 0, 1)
        n_nonfinite = max(0, n_total - int(finite_pts.shape[0]))

        if finite_pts.shape[0] > 0:
            radii = np.linalg.norm(finite_pts[:, :2], axis=1)
            z_vals = finite_pts[:, 2]
            impulse_mask = (radii > 60.0) | (np.abs(z_vals) > 8.5)
            outlier_frac = float(np.sum(impulse_mask) + n_nonfinite) / float(n_total)
            z_p25 = float(np.percentile(z_vals, 25.0))
        else:
            outlier_frac = 1.0
            z_p25 = 5.0

        # Chirality check: FRD tag or roof-LiDAR ground plane inverted above z_p25 > 1.4m.
        is_frd_corrupted = (lidar_frame == "FRD") or (z_p25 > 1.4)
        lat_sign = -1.0 if is_frd_corrupted else 1.0

        # Extrinsic rotation consistency on SO(3).
        if np.all(np.isfinite(lidar_to_ego)) and np.all(np.isfinite(nominal_l2e)):
            theta_err, yaw_err = _geodesic_rotation_error(lidar_to_ego[:3, :3], nominal_l2e[:3, :3])
        else:
            theta_err, yaw_err = math.pi, 0.0

        bev_feat = extract_bev_features(finite_pts)
        erank_bev = _bev_spectral_erank(bev_feat)

        # Perception-aligned ego kinematics: unrectified FRD flips lateral axis;
        # unrectified yaw drift rotates velocity vector in ego BEV perception frame.
        c_e = math.cos(-yaw_err)
        s_e = math.sin(-yaw_err)
        vx_raw, vy_raw = float(ego_state[0]), float(ego_state[1]) * lat_sign
        vx_perc = c_e * vx_raw - s_e * vy_raw
        vy_perc = s_e * vx_raw + c_e * vy_raw
        yaw_rate_perc = float(ego_state[2]) * lat_sign
        curv_perc = float(ego_state[5]) * lat_sign
        ego_perc = np.array(
            [vx_perc, vy_perc, yaw_rate_perc, float(ego_state[3]), float(ego_state[4]), curv_perc],
            dtype=np.float32,
        )

        # Encode latent_z (32-dim): first 6 channels preserve normalized kinematics,
        # remaining 26 channels encode nonlinear BEV + kinematic world-model fusion.
        kin_scale = np.array([0.1, 0.2, 1.0, 0.25, 0.1, 2.0], dtype=np.float32)
        z_kin = ego_perc * kin_scale
        enc_in = np.concatenate([z_kin, bev_feat], axis=0)
        z_bev = np.tanh(enc_in @ self._w_enc + self._b_enc).astype(np.float32)
        latent_z = np.concatenate([z_kin, z_bev], axis=0).astype(np.float32)

        # SADL dimensionless supply-demand telemetry (k_supply / q_demand).
        q_demand = 1.0
        chirality_health = 0.35 if is_frd_corrupted else 1.0
        outlier_health = float(math.exp(-5.5 * outlier_frac))
        extrinsic_health = float(math.exp(-2.2 * theta_err))
        bev_rank_supply = 0.85 + 0.45 * (erank_bev / float(BEV_NUM_SECTORS))
        if finite_pts.shape[0] < 16:
            bev_rank_supply *= 0.30
        k_supply = float(bev_rank_supply * chirality_health * outlier_health * extrinsic_health)

        telemetry = LatentTelemetry(
            k_supply=k_supply,
            q_demand=q_demand,
            latent_innovation=0.0,
            extra={
                "bev_erank": round(erank_bev, 4),
                "outlier_fraction": round(outlier_frac, 4),
                "extrinsic_theta_err_rad": round(theta_err, 4),
                "perception_yaw_err_rad": round(yaw_err, 4),
                "perception_lat_sign": float(lat_sign),
                "z_p25_m": round(z_p25, 4),
                "lidar_frame": lidar_frame,
            },
        )
        return latent_z, telemetry

    def build_intent(
        self,
        current_latent: Any,
        goal_spec: Any,
        meta: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Map ego-frame navigation waypoint + target speed into abstract intent ``m_t^{nav}``.

        Completely eliminates any reliance on future target camera images ``z_g``.
        """
        z = np.asarray(current_latent, dtype=np.float32).reshape(LATENT_DIM)
        if isinstance(goal_spec, dict):
            wp = np.array(
                [
                    float(goal_spec.get("wp_x", 0.0)),
                    float(goal_spec.get("wp_y", 0.0)),
                    float(goal_spec.get("wp_heading", 0.0)),
                    float(goal_spec.get("target_speed", 0.0)),
                ],
                dtype=np.float32,
            )
        else:
            wp = np.asarray(goal_spec, dtype=np.float32).reshape(4)
        wp = np.where(np.isfinite(wp), wp, 0.0).astype(np.float32)

        # Project navigation waypoint into the active perception frame (clean when rectified;
        # inherits exact chirality/yaw corruption when geometric exoskeleton is disabled).
        meta_d = meta or {}
        lat_sign = float(meta_d.get("perception_lat_sign", 1.0))
        yaw_err = float(meta_d.get("perception_yaw_err_rad", 0.0))

        wp_x_raw = float(wp[0])
        wp_y_raw = float(wp[1]) * lat_sign
        c_e = math.cos(-yaw_err)
        s_e = math.sin(-yaw_err)
        wp_x = c_e * wp_x_raw - s_e * wp_y_raw
        wp_y = s_e * wp_x_raw + c_e * wp_y_raw
        wp_h = wrap_angle(float(wp[2]) * lat_sign - yaw_err)
        target_speed = float(wp[3])
        wp_dist = math.hypot(wp_x, wp_y)

        # Relative progress features combining waypoint geometry with current ego latent.
        cur_vx = float(z[0]) * 10.0
        cur_yaw_rate = float(z[2])
        speed_err = target_speed - max(cur_vx, 0.0)
        intent_raw = np.array(
            [
                wp_x * 0.05,
                wp_y * 0.1,
                wp_h,
                target_speed * 0.1,
                wp_dist * 0.05,
                math.sin(wp_h),
                math.cos(wp_h),
                speed_err * 0.1,
                wp_x * wp_h * 0.05,
                wp_y * 0.05 * target_speed,
                cur_vx * wp_h * 0.05,
                cur_yaw_rate * wp_dist * 0.05,
                float(z[0]),
                float(z[1]),
                float(z[2]),
                float(z[4]),
            ],
            dtype=np.float32,
        )
        return (intent_raw @ self._w_intent + self._b_intent).astype(np.float32)

    def _build_policy_features(
        self,
        latent_z: np.ndarray,
        intent_m: np.ndarray,
        action_history: Sequence[Any],
    ) -> np.ndarray:
        z = np.asarray(latent_z, dtype=np.float32).reshape(LATENT_DIM)
        m = np.asarray(intent_m, dtype=np.float32).reshape(INTENT_DIM)

        hist_arr = np.zeros((HISTORY_STEPS, CONTROL_DIM), dtype=np.float32)
        recent = list(action_history)[-HISTORY_STEPS:]
        offset = HISTORY_STEPS - len(recent)
        for idx, act in enumerate(recent):
            vec = np.asarray(act, dtype=np.float32).reshape(-1)
            hist_arr[offset + idx, : min(CONTROL_DIM, vec.size)] = vec[:CONTROL_DIM]

        wp_x = float(m[0]) * 20.0
        wp_y = float(m[1]) * 10.0
        wp_h = float(m[2])
        t_speed = float(m[3]) * 10.0
        vx = float(z[0]) * 10.0
        vy = float(z[1]) * 5.0
        yaw_rate = float(z[2])
        ax = float(z[3]) * 4.0
        speed = float(z[4]) * 10.0

        turn_sign_speed = (
            math.copysign(1.0, yaw_rate) * min(speed, 12.0) * 0.1
            if abs(yaw_rate) > 1e-3
            else min(speed, 12.0) * 0.1
        )
        cross = np.array(
            [
                wp_x / float(FUTURE_HORIZON),
                wp_y / float(FUTURE_HORIZON),
                wp_h / float(FUTURE_HORIZON),
                vx * 0.5,
                vy * 0.5,
                yaw_rate * 0.5,
                ax * 0.125,
                t_speed * 0.5,
                speed * yaw_rate * 0.1,
                speed * wp_h * 0.1,
                max(0.0, -ax) * 0.25,
                turn_sign_speed,
                1.0,
            ],
            dtype=np.float32,
        )
        return np.concatenate([z, m, hist_arr.reshape(-1), cross], axis=0).astype(np.float32)

    def _build_residual_features(
        self,
        latent_z: np.ndarray,
        intent_m: np.ndarray,
        base_controls: np.ndarray,
    ) -> np.ndarray:
        """Compact 6-dim physically invariant basis for wet-road dynamics residual branch.

        Uses strictly scene-invariant vehicle-dynamics terms (planned displacement/yaw,
        braking demand, speed, and outward slip sign) so Pool-2 adaptation generalizes
        cleanly to unseen speeds and scenes in sealed Pool 3.
        """
        del intent_m
        z = np.asarray(latent_z, dtype=np.float32).reshape(LATENT_DIM)
        ctrl = np.asarray(base_controls, dtype=np.float32).reshape(FUTURE_HORIZON, CONTROL_DIM)
        base_traj = integrate_controls_to_trajectory(ctrl)

        yaw_rate = float(z[2])
        ax = float(z[3]) * 4.0
        speed = float(z[4]) * 10.0
        turn_sign = 1.0 if yaw_rate >= -1e-3 else -1.0
        moving = 1.0 if (speed >= 0.15 or float(np.linalg.norm(base_traj[-1, :2])) >= 0.25) else 0.0
        brake_pos = max(0.0, -ax)

        return np.array(
            [
                moving * float(base_traj[-1, 0]),
                moving * float(base_traj[-1, 1]),
                moving * float(base_traj[-1, 2]),
                moving * speed,
                moving * brake_pos,
                moving * turn_sign * min(speed, 12.0),
            ],
            dtype=np.float32,
        )

    def _build_forward_residual_features(
        self,
        latent_z: np.ndarray,
        action: Any,
    ) -> np.ndarray:
        """Compact 6-dim scene-invariant kinematic basis for one-step forward residual."""
        z = np.asarray(latent_z, dtype=np.float32).reshape(LATENT_DIM)
        act_arr = np.asarray(action, dtype=np.float32)
        if act_arr.ndim == 2:
            a0 = act_arr[0, :CONTROL_DIM]
        elif act_arr.size >= CONTROL_DIM:
            a0 = act_arr.reshape(-1)[:CONTROL_DIM]
        else:
            a0 = np.zeros(CONTROL_DIM, dtype=np.float32)

        yaw_rate = float(z[2])
        ax = float(z[3]) * 4.0
        speed = float(z[4]) * 10.0
        turn_sign = 1.0 if yaw_rate >= -1e-3 else -1.0
        moving = 1.0 if (speed >= 0.15 or float(np.linalg.norm(a0[:2])) >= 0.08) else 0.0
        brake_pos = max(0.0, -ax)

        return np.array(
            [
                moving * float(a0[0]),
                moving * float(a0[1]),
                moving * float(a0[2]),
                moving * speed,
                moving * brake_pos,
                moving * turn_sign * min(speed, 12.0),
            ],
            dtype=np.float32,
        )

    def _build_forward_features(self, latent_z: np.ndarray, action: Any) -> np.ndarray:
        z = np.asarray(latent_z, dtype=np.float32).reshape(LATENT_DIM)
        act_arr = np.asarray(action, dtype=np.float32)
        if act_arr.ndim == 2:
            a0 = act_arr[0, :CONTROL_DIM]
        elif act_arr.size >= CONTROL_DIM:
            a0 = act_arr.reshape(-1)[:CONTROL_DIM]
        else:
            a0 = np.zeros(CONTROL_DIM, dtype=np.float32)

        vx = float(z[0]) * 10.0
        yaw_rate = float(z[2])
        ax = float(z[3]) * 4.0
        speed = float(z[4]) * 10.0
        turn_sign = 1.0 if yaw_rate >= -1e-3 else -1.0
        extra = np.array(
            [
                float(a0[0]) * 0.2,
                float(a0[1]) * 0.5,
                float(a0[2]),
                max(0.0, -ax) * 0.25,
                turn_sign * min(speed, 12.0) * 0.1,
                vx * float(a0[2]) * 0.1,
                1.0,
            ],
            dtype=np.float32,
        )
        return np.concatenate([z, a0.astype(np.float32), extra], axis=0).astype(np.float32)

    def _audit_context_causality(self, ctx: IntentStepContext) -> None:
        """Enforce mandatory CLEAR-LeWM / INTACT causal history audit on every inference step."""
        meta = ctx.meta or {}
        if "step_idx" not in meta or "history_indices" not in meta:
            raise ValueError(
                "Causal audit metadata ('step_idx' and 'history_indices') is required in "
                "IntentStepContext.meta for NuScenesWaypointJEPAAdapter."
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
        explicit_weights = meta_d.get("branch_weights")
        if isinstance(explicit_weights, dict) and explicit_weights:
            return {str(k): float(v) for k, v in explicit_weights.items()}
        branch_override = meta_d.get("branch")
        branch = str(branch_override) if branch_override is not None else self._active_branch
        if branch == "base" or branch not in self._residual_branches:
            return {"base_dry": 1.0}
        return {"base_dry": 0.0, branch: 1.0}

    def predict_next_latent(
        self,
        latent_z: Any,
        action: Any,
        *,
        branch: str | None = None,
        branch_weights: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Predict one-step forward latent ``z_hat_{t+1}`` given ``(z_t, action)``."""
        z = np.asarray(latent_z, dtype=np.float32).reshape(LATENT_DIM)
        fwd_feat = self._build_forward_features(z, action)
        z_next = (fwd_feat @ self._w_fwd).astype(np.float32)

        res_fwd_feat: np.ndarray | None = None
        if branch_weights:
            for b_name, weight in branch_weights.items():
                if b_name in self._residual_branches and weight > 0.0:
                    if res_fwd_feat is None:
                        res_fwd_feat = self._build_forward_residual_features(z, action)
                    br = self._residual_branches[b_name]
                    delta_kin = (res_fwd_feat @ br.w_lat_res).astype(np.float32)
                    z_next[: delta_kin.size] = z_next[: delta_kin.size] + float(weight) * delta_kin
        else:
            b_sel = branch if branch is not None else self._active_branch
            if b_sel in self._residual_branches:
                res_fwd_feat = self._build_forward_residual_features(z, action)
                br = self._residual_branches[b_sel]
                delta_kin = (res_fwd_feat @ br.w_lat_res).astype(np.float32)
                z_next[: delta_kin.size] = z_next[: delta_kin.size] + delta_kin
        return z_next.astype(np.float32)

    def compute_branch_innovations(
        self,
        latent_z: np.ndarray,
        commanded_action: np.ndarray,
        true_next_latent: np.ndarray,
    ) -> dict[str, float]:
        """Compute per-branch one-step forward innovation on velocity/yaw-rate latent channels."""
        z_true = np.asarray(true_next_latent, dtype=np.float32).reshape(LATENT_DIM)
        z_base = self.predict_next_latent(latent_z, commanded_action, branch="base")
        innovations: dict[str, float] = {
            "base_dry": float(np.linalg.norm(z_true[:3] - z_base[:3])),
        }
        for name in sorted(self._residual_branches.keys()):
            z_br = self.predict_next_latent(latent_z, commanded_action, branch=name)
            innovations[name] = float(np.linalg.norm(z_true[:3] - z_br[:3]))
        return innovations

    def _predict_base_controls(self, ctx: IntentStepContext) -> np.ndarray:
        z = np.asarray(ctx.latent_z, dtype=np.float32).reshape(LATENT_DIM)
        m = np.asarray(ctx.intent_m, dtype=np.float32).reshape(INTENT_DIM)
        phi = self._build_policy_features(z, m, ctx.action_history)
        ctrl = (phi @ self._w_policy).reshape(FUTURE_HORIZON, CONTROL_DIM).astype(np.float32)
        return ctrl

    def _apply_residual_controls(
        self,
        ctx: IntentStepContext,
        base_ctrl: np.ndarray,
    ) -> np.ndarray:
        weights = self._resolve_branch_weights(ctx.meta)
        ctrl = base_ctrl.copy()
        res_feat: np.ndarray | None = None
        for b_name, weight in weights.items():
            if b_name in self._residual_branches and weight > 0.0:
                if res_feat is None:
                    z = np.asarray(ctx.latent_z, dtype=np.float32).reshape(LATENT_DIM)
                    m = np.asarray(ctx.intent_m, dtype=np.float32).reshape(INTENT_DIM)
                    res_feat = self._build_residual_features(z, m, base_ctrl)
                br = self._residual_branches[b_name]
                delta = (res_feat @ br.w_ctrl_res).reshape(FUTURE_HORIZON, CONTROL_DIM)
                ctrl = ctrl + float(weight * br.regime_scale) * delta.astype(np.float32)
        return ctrl

    def _build_step_telemetry(
        self,
        ctx: IntentStepContext,
        pred_next_latent: np.ndarray,
    ) -> LatentTelemetry:
        meta = ctx.meta or {}
        base_tel = meta.get("obs_telemetry")
        if isinstance(base_tel, LatentTelemetry):
            k_sup = base_tel.k_supply
            q_dem = base_tel.q_demand
            extra = dict(base_tel.extra)
        else:
            k_sup = float(meta.get("k_supply", 1.2))
            q_dem = float(meta.get("q_demand", 1.0))
            extra = {}

        innovation = 0.0
        if meta.get("true_next_latent") is not None:
            z_true = np.asarray(meta["true_next_latent"], dtype=np.float32).reshape(LATENT_DIM)
            # Measure first-order velocity/yaw-rate latent innovation (+ light BEV term
            # so 2 Hz second-derivative GPS noise does not mask genuine dynamics shifts).
            kin_err = float(np.linalg.norm(z_true[:3] - pred_next_latent[:3]))
            bev_err = float(np.linalg.norm(z_true[6:] - pred_next_latent[6:]))
            innovation = kin_err + 0.015 * bev_err

        return LatentTelemetry(
            k_supply=k_sup,
            q_demand=q_dem,
            latent_innovation=innovation,
            extra=extra,
        )

    def predict_direct(self, ctx: IntentStepContext) -> PolicyStepOutput:
        """Zero-search direct multi-step ego trajectory prediction (``mode='direct'``)."""
        self._audit_context_causality(ctx)
        t0_ns = time.perf_counter_ns()

        base_ctrl = self._predict_base_controls(ctx)
        ctrl = self._apply_residual_controls(ctx, base_ctrl)
        weights = self._resolve_branch_weights(ctx.meta)
        pred_next_z = self.predict_next_latent(ctx.latent_z, base_ctrl, branch_weights=weights)
        telemetry = self._build_step_telemetry(ctx, pred_next_z)
        elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1e6

        return PolicyStepOutput(
            action=ctrl,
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
        """Forward-predictor verified local search fallback with lateral safety margin.

        Explores ``num_candidates`` structured perturbations around the direct control
        proposal, scores each candidate using ``predict_next_latent`` + intent alignment +
        lateral friction/corridor safety margin, and returns the safest low-cost action.
        """
        self._audit_context_causality(ctx)
        n_cand = max(1, int(num_candidates))
        t0_ns = time.perf_counter_ns()

        z = np.asarray(ctx.latent_z, dtype=np.float32).reshape(LATENT_DIM)
        m = np.asarray(ctx.intent_m, dtype=np.float32).reshape(INTENT_DIM)
        meta = ctx.meta or {}
        lane_half = float(meta.get("lane_half_width_m", 1.65))
        weights = self._resolve_branch_weights(meta)

        base_ctrl = self._predict_base_controls(ctx)
        direct_ctrl = self._apply_residual_controls(ctx, base_ctrl)

        # Build deterministic structured candidate grid around direct_ctrl.
        # Sweeps longitudinal caution, lateral/yaw damping, and corridor centering offsets.
        lon_scales = (1.00, 0.96, 1.05, 0.90)
        lat_scales = (1.00, 0.72, 0.55, 0.40)
        lat_biases = (0.0, -0.28, 0.28)

        candidates: list[np.ndarray] = [direct_ctrl]
        yaw_rate = float(z[2])
        speed = float(z[4]) * 10.0
        turn_sign = 1.0 if yaw_rate >= -1e-3 else -1.0

        for ls in lon_scales:
            for ys in lat_scales:
                for lb in lat_biases:
                    if len(candidates) >= n_cand:
                        break
                    if ls == 1.0 and ys == 1.0 and lb == 0.0:
                        continue
                    cand = direct_ctrl.copy()
                    cand[:, 0] *= float(ls)
                    cand[:, 1] = cand[:, 1] * float(ys) + float(lb) * min(speed / 6.0, 1.0)
                    cand[:, 2] *= float(ys)
                    candidates.append(cand)
                if len(candidates) >= n_cand:
                    break
            if len(candidates) >= n_cand:
                break

        # Pad if num_candidates > grid size with fine radial variations.
        extra_idx = 0
        while len(candidates) < n_cand:
            extra_idx += 1
            frac = 0.45 + 0.5 * ((extra_idx % 7) / 6.0)
            cand = direct_ctrl.copy()
            cand[:, 1] *= frac
            cand[:, 2] *= frac
            candidates.append(cand)

        wp_x = float(m[0]) * 20.0
        wp_y = float(m[1]) * 10.0
        last_act = (
            np.asarray(ctx.action_history[-1], dtype=np.float32).reshape(CONTROL_DIM)
            if ctx.action_history
            else np.zeros(CONTROL_DIM, dtype=np.float32)
        )

        # Conservative wet/uncertain friction envelope: penalize aggressive lateral
        # excursion & high centripetal demand verified through predict_next_latent.
        best_cost = float("inf")
        best_ctrl = direct_ctrl
        best_next_z = self.predict_next_latent(z, direct_ctrl, branch_weights=weights)

        for cand in candidates:
            z_next = self.predict_next_latent(z, cand, branch_weights=weights)
            traj = integrate_controls_to_trajectory(cand)

            # 1. Waypoint longitudinal & moderated lateral progress cost.
            end_x, end_y = float(traj[-1, 0]), float(traj[-1, 1])
            lon_err = abs(end_x - wp_x)
            # Conservative lateral target dampens aggressive lateral swing under high innovation.
            safe_lat_target = 0.55 * wp_y - 0.10 * turn_sign * min(speed, 12.0)
            lat_goal_err = abs(end_y - safe_lat_target)

            # 2. Forward-latent verified lateral dynamics & lane corridor safety margin.
            pred_next_vy = float(z_next[1]) * 5.0
            pred_next_yaw_rate = float(z_next[2])
            pred_next_vx = float(z_next[0]) * 10.0
            lat_accel_proxy = abs(pred_next_vx * pred_next_yaw_rate)
            max_lat_mag = float(np.max(np.abs(traj[:, 1])))
            corridor_excess = max(0.0, max_lat_mag - 0.70 * lane_half)

            # 3. Control smoothness relative to causal history.
            jerk_pen = float(np.linalg.norm(cand[0, 1:] - last_act[1:]))

            cost = (
                0.85 * lon_err
                + 1.35 * lat_goal_err
                + 2.40 * corridor_excess
                + 0.45 * lat_accel_proxy
                + 0.25 * abs(pred_next_vy)
                + 0.20 * jerk_pen
            )
            if cost < best_cost:
                best_cost = cost
                best_ctrl = cand
                best_next_z = z_next

        nominal_next_z = self.predict_next_latent(z, base_ctrl, branch_weights=weights)
        telemetry = self._build_step_telemetry(ctx, nominal_next_z)
        elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1e6

        return PolicyStepOutput(
            action=best_ctrl,
            mode="guarded",
            predicted_next_latent=best_next_z,
            telemetry=telemetry,
            candidate_count=len(candidates),
            latency_ms=float(elapsed_ms),
        )

    def fit_base(
        self,
        pool0_samples: Sequence[WaypointSample],
        *,
        ridge_lambda: float = 1e-2,
    ) -> str:
        """Fit dry-road base policy & forward latent predictor strictly on Pool-0 samples."""
        if not pool0_samples:
            raise ValueError("pool0_samples cannot be empty when fitting base adapter.")

        self.train(True)
        phi_rows: list[np.ndarray] = []
        y_ctrl_rows: list[np.ndarray] = []
        fwd_rows: list[np.ndarray] = []
        y_next_z_rows: list[np.ndarray] = []

        for sample in pool0_samples:
            z_t, tel_t = self.encode_observation(sample.to_raw_observation())
            m_t = self.build_intent(z_t, sample.nav_waypoint, meta=tel_t.extra)
            z_next, _ = self.encode_observation(sample.to_next_observation())

            phi_rows.append(self._build_policy_features(z_t, m_t, sample.action_history))
            y_ctrl_rows.append(sample.future_controls.reshape(-1).astype(np.float32))

            fwd_rows.append(self._build_forward_features(z_t, sample.future_controls))
            y_next_z_rows.append(z_next.astype(np.float32))

        x_pol = np.vstack(phi_rows).astype(np.float64)
        y_pol = np.vstack(y_ctrl_rows).astype(np.float64)
        reg_pol = ridge_lambda * np.eye(x_pol.shape[1], dtype=np.float64)
        self._w_policy = np.linalg.solve(x_pol.T @ x_pol + reg_pol, x_pol.T @ y_pol).astype(
            np.float32
        )

        x_fwd = np.vstack(fwd_rows).astype(np.float64)
        y_fwd = np.vstack(y_next_z_rows).astype(np.float64)
        reg_fwd = ridge_lambda * np.eye(x_fwd.shape[1], dtype=np.float64)
        self._w_fwd = np.linalg.solve(x_fwd.T @ x_fwd + reg_fwd, x_fwd.T @ y_fwd).astype(
            np.float32
        )

        return self.freeze()

    def build_step_context(
        self,
        sample: WaypointSample,
        preprocessed_obs: dict[str, Any],
        *,
        include_true_next_latent: bool = True,
        branch: str | None = None,
        branch_weights: dict[str, float] | None = None,
    ) -> tuple[IntentStepContext, LatentTelemetry]:
        """Convenience helper assembling a causally audited ``IntentStepContext``."""
        z_t, obs_tel = self.encode_observation(preprocessed_obs)
        m_t = self.build_intent(z_t, sample.nav_waypoint, meta=obs_tel.extra)

        meta = sample.causal_meta()
        meta["obs_telemetry"] = obs_tel
        if branch is not None:
            meta["branch"] = branch
        if branch_weights is not None:
            meta["branch_weights"] = dict(branch_weights)
        if include_true_next_latent:
            z_next, _ = self.encode_observation(sample.to_next_observation())
            meta["true_next_latent"] = z_next

        ctx = IntentStepContext(
            latent_z=z_t,
            intent_m=m_t,
            action_history=tuple(a.copy() for a in sample.action_history),
            meta=meta,
        )
        return ctx, obs_tel

    def clone(self) -> NuScenesWaypointJEPAAdapter:
        """Return an isolated deep copy of this adapter."""
        return copy.deepcopy(self)
