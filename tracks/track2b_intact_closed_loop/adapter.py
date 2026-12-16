# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Pure-CPU INTACT + SADL intent-conditioned world-model adapter for Track 2B.

Implements ``LightweightIntactSADLAdapter(IntentPolicyAdapter)`` with:
  - Explicit 4-slot INTACT grammar: ``x_t(m_t) = [z_t, m_t, z_t * m_t, A(a_{t-1})]``
  - Mandatory causal action-history audit via ``validate_causal_history()``
  - Dual execution modes: millisecond ``predict_direct`` and forward-predictor
    verified ``predict_guarded(num_candidates=32)``
  - Dimensionless SADL supply-demand telemetry ``LatentTelemetry(k_supply, q_demand, r_t)``
  - Bit-exact SHA-256 weight fingerprinting and backward-compatible modular residual
    dynamics/policy branch for Level-2 JEPA RSI and blind Bayesian branch switching.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from phys_harness.intent_adapter import (
    IntentPolicyAdapter,
    IntentStepContext,
    LatentTelemetry,
    PolicyStepOutput,
    validate_causal_history,
)
from tracks.track2b_intact_closed_loop.env import (
    CHANNEL_CALIBRATION_RAMP,
    EPISODE_HORIZON,
    SENSOR_ROTATIONS,
    U_MAX,
    VISUAL_BASE_OFFSET,
    VISUAL_SIGNAL_SCALE,
    EpisodeSpec,
    IntactClosedLoopEnv,
    compute_nominal_expert_action,
)

LATENT_DIM: int = 8
ACTION_DIM: int = 2
ACTION_SLOT_DIM: int = 4
FOUR_SLOT_DIM: int = LATENT_DIM * 3 + ACTION_SLOT_DIM  # 28
Q_DEMAND_TASK: float = 4.0  # Intrinsic 2D position + velocity degrees of freedom.
NOMINAL_K_SUPPLY: float = 6.2


def _build_candidate_offsets(num_candidates: int) -> np.ndarray:
    """Build deterministic multi-ring action perturbation offsets of shape (K, 2)."""
    if num_candidates <= 1:
        return np.zeros((1, 2), dtype=np.float32)

    offsets: list[tuple[float, float]] = [(0.0, 0.0)]
    remaining = num_candidates - 1
    # Ring 1: fine local neighborhood; Ring 2: medium correction; Ring 3: evasive maneuver.
    rings = [
        (0.45, min(8, remaining)),
        (1.05, min(11, max(0, remaining - 8))),
        (1.90, max(0, remaining - 19)),
    ]
    for radius, count in rings:
        if count <= 0:
            continue
        angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
        for ang in angles:
            offsets.append((radius * math.cos(float(ang)), radius * math.sin(float(ang))))

    arr = np.asarray(offsets[:num_candidates], dtype=np.float32)
    return arr


class LightweightIntactSADLAdapter(IntentPolicyAdapter):
    """Pure-NumPy INTACT+SADL world model and intent-conditioned policy adapter."""

    def __init__(
        self,
        *,
        hidden_dim: int = 32,
        residual_hidden_dim: int = 16,
        seed: int = 2026,
        model_version: str = "v1",
    ) -> None:
        self._hidden_dim = int(hidden_dim)
        self._residual_hidden_dim = int(residual_hidden_dim)
        self._model_version = model_version
        self._frozen: bool = False
        self._residual_enabled: bool = False

        rng = np.random.default_rng(seed)

        # Encoder linear projection (8 -> 8, initialized near identity for physical alignment).
        self.W_enc: np.ndarray = np.eye(LATENT_DIM, dtype=np.float32)
        self.b_enc: np.ndarray = np.zeros(LATENT_DIM, dtype=np.float32)

        # Base 4-slot INTACT policy MLP: 28 -> hidden_dim -> 2.
        self.W1: np.ndarray = (
            rng.standard_normal((FOUR_SLOT_DIM, self._hidden_dim)) * 0.15
        ).astype(np.float32)
        self.b1: np.ndarray = np.zeros(self._hidden_dim, dtype=np.float32)
        self.W2: np.ndarray = (
            rng.standard_normal((self._hidden_dim, ACTION_DIM)) * 0.15
        ).astype(np.float32)
        self.b2: np.ndarray = np.zeros(ACTION_DIM, dtype=np.float32)

        # Base forward latent dynamics predictor: z_{t+1} = z_t + z_t @ W_dyn_z + a_t @ W_dyn_a + b.
        self.W_dyn_z: np.ndarray = np.zeros((LATENT_DIM, LATENT_DIM), dtype=np.float32)
        self.W_dyn_a: np.ndarray = np.zeros((ACTION_DIM, LATENT_DIM), dtype=np.float32)
        self.b_dyn: np.ndarray = np.zeros(LATENT_DIM, dtype=np.float32)

        # Modular residual dynamics + residual policy branch (for Level-2 JEPA RSI).
        self.res_W_dyn_z: np.ndarray = np.zeros((LATENT_DIM, LATENT_DIM), dtype=np.float32)
        self.res_W_dyn_a: np.ndarray = np.zeros((ACTION_DIM, LATENT_DIM), dtype=np.float32)
        self.res_b_dyn: np.ndarray = np.zeros(LATENT_DIM, dtype=np.float32)

        self.res_W1: np.ndarray = (
            rng.standard_normal((FOUR_SLOT_DIM, self._residual_hidden_dim)) * 0.08
        ).astype(np.float32)
        self.res_b1: np.ndarray = np.zeros(self._residual_hidden_dim, dtype=np.float32)
        self.res_W2: np.ndarray = np.zeros(
            (self._residual_hidden_dim, ACTION_DIM), dtype=np.float32
        )
        self.res_b2: np.ndarray = np.zeros(ACTION_DIM, dtype=np.float32)

        # Cached deterministic candidate offsets for fast guarded local search.
        self._offsets_cache: dict[int, np.ndarray] = {32: _build_candidate_offsets(32)}

    @property
    def model_id(self) -> str:
        return f"lightweight-intact-sadl-2d-{self._model_version}"

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    @property
    def residual_enabled(self) -> bool:
        return self._residual_enabled

    @property
    def branch_names(self) -> tuple[str, ...]:
        if self._residual_enabled:
            return ("base", "residual")
        return ("base",)

    def freeze(self) -> str:
        """Freeze adapter parameters into read-only eval state and return SHA-256 digest."""
        self._frozen = True
        return self.weight_fingerprint()

    def unfreeze(self) -> None:
        """Unlock adapter parameters strictly inside slow-loop weight evolution."""
        self._frozen = False

    def enable_residual_branch(self, enabled: bool = True) -> None:
        """Activate or deactivate the modular residual dynamics/policy branch."""
        self._residual_enabled = bool(enabled)

    def _ordered_weight_arrays(self) -> list[tuple[str, np.ndarray]]:
        return [
            ("W_enc", self.W_enc),
            ("b_enc", self.b_enc),
            ("W1", self.W1),
            ("b1", self.b1),
            ("W2", self.W2),
            ("b2", self.b2),
            ("W_dyn_z", self.W_dyn_z),
            ("W_dyn_a", self.W_dyn_a),
            ("b_dyn", self.b_dyn),
            ("res_W_dyn_z", self.res_W_dyn_z),
            ("res_W_dyn_a", self.res_W_dyn_a),
            ("res_b_dyn", self.res_b_dyn),
            ("res_W1", self.res_W1),
            ("res_b1", self.res_b1),
            ("res_W2", self.res_W2),
            ("res_b2", self.res_b2),
        ]

    def weight_fingerprint(self) -> str:
        """Return 64-character lowercase hex SHA-256 fingerprint of all weights and branch state."""
        chunks: list[bytes] = [
            b"residual_enabled:" + (b"1" if self._residual_enabled else b"0")
        ]
        for name, arr in self._ordered_weight_arrays():
            chunks.append(name.encode("utf-8"))
            chunks.append(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
        return self.sha256_from_chunks(chunks)

    def state_dict(self) -> dict[str, Any]:
        """Return an isolated deep copy of all parameters and metadata."""
        return {
            "weights": {name: arr.copy() for name, arr in self._ordered_weight_arrays()},
            "residual_enabled": self._residual_enabled,
            "frozen": self._frozen,
            "model_version": self._model_version,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Atomically restore all parameters and flags from a ``state_dict`` snapshot."""
        weights = state["weights"]
        for name, _ in self._ordered_weight_arrays():
            setattr(self, name, np.array(weights[name], dtype=np.float32, copy=True))
        self._residual_enabled = bool(state["residual_enabled"])
        self._frozen = bool(state["frozen"])
        self._model_version = str(state["model_version"])

    def _compute_visual_health(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, float, dict[str, float]]:
        """Decode redundant 4-channel frame and measure visual SADL supply ``k_vis``."""
        arr = np.asarray(frame, dtype=np.float32)
        if arr.shape != (4, 8):
            flat = np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
            padded = np.zeros(32, dtype=np.float32)
            padded[: min(32, flat.size)] = flat[: min(32, flat.size)]
            arr = padded.reshape(4, 8)

        finite_mask = np.isfinite(arr)
        if not bool(np.all(finite_mask)):
            arr = np.nan_to_num(arr, nan=VISUAL_BASE_OFFSET, posinf=1.5, neginf=-0.5)

        # 1. Measure exact differential-pair contrast/polarity gain (cancels signal identically).
        pair01 = np.sort(arr[0] + arr[1])
        pair23 = np.sort(arr[2] + arr[3])
        med01 = 0.5 * float(pair01[3] + pair01[4])
        med23 = 0.5 * float(pair23[3] + pair23[4])
        ramp_gain = (med01 - med23) / 0.48

        # 2. Measure impulse spike energy outside nominal bounded sensor range [-0.35, 1.35].
        spike_excess = np.maximum(0.0, np.abs(arr - VISUAL_BASE_OFFSET) - 0.85)
        spike_energy = float(np.mean(spike_excess))

        # 3. Inverse-rotate each channel back to shared 8-D latent coordinates and check coherence.
        debiased = arr - VISUAL_BASE_OFFSET - CHANNEL_CALIBRATION_RAMP[:, None]
        views = np.matmul(debiased[:, None, :], SENSOR_ROTATIONS)[:, 0, :] / VISUAL_SIGNAL_SCALE
        # Cross-channel dispersion (zero on clean frames, high under spikes/contrast shift).
        channel_var = float(np.mean(np.var(views, axis=0)))
        z_raw = np.mean(views, axis=0).astype(np.float32)

        # Combine polarity/contrast fidelity, spike penalty, and cross-channel coherence into k_vis.
        if ramp_gain <= 0.0:
            gain_factor = 0.22
        else:
            gain_factor = float(np.clip(min(ramp_gain, 1.0 / max(ramp_gain, 1e-4)), 0.15, 1.0))

        coherence_factor = 1.0 / (1.0 + 1.8 * channel_var + 6.0 * spike_energy)
        k_vis = float(NOMINAL_K_SUPPLY * gain_factor * coherence_factor)
        diag = {
            "k_vis": round(k_vis, 4),
            "ramp_gain": round(ramp_gain, 4),
            "channel_var": round(channel_var, 4),
            "spike_energy": round(spike_energy, 4),
        }
        return z_raw, k_vis, diag

    @staticmethod
    def _compute_actuator_health(
        encoder_ref: np.ndarray | None,
    ) -> tuple[float, dict[str, float]]:
        """Measure actuator-slot A(a_{t-1}) isomorphism health ``k_act`` from numeric echo."""
        if encoder_ref is None:
            return NOMINAL_K_SUPPLY, {"k_act": NOMINAL_K_SUPPLY, "act_iso_err": 0.0}

        ref = np.asarray(encoder_ref, dtype=np.float64)
        if ref.shape != (3, 2) or not bool(np.all(np.isfinite(ref))):
            return 0.5, {"k_act": 0.5, "act_iso_err": 10.0}

        bias = ref[0]
        mat = np.column_stack([ref[1] - bias, ref[2] - bias])
        mat_err = float(np.linalg.norm(mat - np.eye(2), ord="fro"))
        bias_err = float(np.linalg.norm(bias))
        polarity_penalty = 5.0 if (mat[0, 0] <= 0.0 or mat[1, 1] <= 0.0) else 0.0
        iso_err = mat_err + bias_err + polarity_penalty
        k_act = float(NOMINAL_K_SUPPLY / (1.0 + 2.8 * iso_err))
        return k_act, {
            "k_act": round(k_act, 4),
            "act_iso_err": round(iso_err, 4),
        }

    def encode_observation(
        self,
        raw_obs: Any,
        meta: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, LatentTelemetry]:
        """Encode raw ``(4, 8)`` visual observation into ``(latent_z, LatentTelemetry)``."""
        meta_dict = meta or {}
        z_raw, k_vis, vis_diag = self._compute_visual_health(np.asarray(raw_obs, dtype=np.float32))
        z = (z_raw @ self.W_enc + self.b_enc).astype(np.float32)

        k_act, act_diag = self._compute_actuator_health(meta_dict.get("encoder_ref"))
        k_supply = min(k_vis, k_act)
        latent_innovation = float(meta_dict.get("prev_innovation", 0.0))

        telemetry = LatentTelemetry(
            k_supply=k_supply,
            q_demand=Q_DEMAND_TASK,
            latent_innovation=latent_innovation,
            extra={**vis_diag, **act_diag},
        )
        return z, telemetry

    def build_intent(
        self,
        current_latent: Any,
        goal_spec: Any,
        meta: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Construct 8-D intent vector ``m_t`` aligned with ``z_t`` for ``z_t * m_t``."""
        del meta
        z = np.asarray(current_latent, dtype=np.float32).reshape(LATENT_DIM)
        goal = np.asarray(goal_spec, dtype=np.float32).reshape(2)

        pos_est = np.array([z[0] * 3.0, z[1] * 2.0], dtype=np.float32)
        rel = goal - pos_est
        dist = float(np.linalg.norm(rel))
        direction = rel / max(dist, 1e-4)
        v_des = np.clip(1.4 * rel, -2.0, 2.0) / 2.5

        intent = np.array(
            [
                direction[0],
                direction[1],
                v_des[0],
                v_des[1],
                rel[0] / 4.0,
                rel[1] / 3.0,
                -z[6],
                -z[7],
            ],
            dtype=np.float32,
        )
        return intent

    def _encode_action_history_slot(self, ctx: IntentStepContext) -> np.ndarray:
        """Audit strict causal action history via kernel validator and encode ``A(a_{t-1})``."""
        meta = ctx.meta or {}
        hist_len = len(ctx.action_history)
        step_idx = int(meta.get("step_idx", hist_len))
        if "history_indices" in meta and meta["history_indices"] is not None:
            history_indices = list(meta["history_indices"])
        else:
            history_indices = list(range(hist_len))

        # Mandatory CLEAR-LeWM / INTACT causal leakage audit at every single control step.
        validate_causal_history(
            step_idx=step_idx,
            history_indices=history_indices,
            target_index=meta.get("target_index"),
            history_action_ids=meta.get("history_action_ids"),
            target_action_id=meta.get("target_action_id"),
            require_monotonic=True,
        )

        if hist_len == 0:
            return np.zeros(ACTION_SLOT_DIM, dtype=np.float32)

        actions = np.stack(
            [np.asarray(a, dtype=np.float32).reshape(ACTION_DIM) for a in ctx.action_history],
            axis=0,
        )
        last_a = actions[-1] / U_MAX
        # Exponentially weighted causal moving average over strictly past actions.
        weights = np.power(0.6, np.arange(hist_len - 1, -1, -1, dtype=np.float32))
        weights /= float(np.sum(weights))
        ema_a = np.sum(actions * weights[:, None], axis=0) / U_MAX
        return np.array([last_a[0], last_a[1], ema_a[0], ema_a[1]], dtype=np.float32)

    def build_four_slot_vector(self, ctx: IntentStepContext) -> np.ndarray:
        """Construct INTACT 4-slot input ``x_t(m_t) = [z_t, m_t, z_t * m_t, A(a_{t-1})]``."""
        z = np.asarray(ctx.latent_z, dtype=np.float32).reshape(LATENT_DIM)
        m = np.asarray(ctx.intent_m, dtype=np.float32).reshape(LATENT_DIM)
        hadamard = (z * m).astype(np.float32)
        act_slot = self._encode_action_history_slot(ctx)
        return np.concatenate([z, m, hadamard, act_slot], axis=0).astype(np.float32)

    def _policy_forward_base(self, x: np.ndarray) -> np.ndarray:
        h = np.tanh(x @ self.W1 + self.b1)
        return (U_MAX * np.tanh(h @ self.W2 + self.b2)).astype(np.float32)

    def _policy_forward_residual(self, x: np.ndarray) -> np.ndarray:
        u_base = self._policy_forward_base(x)
        h_r = np.tanh(x @ self.res_W1 + self.res_b1)
        du = (h_r @ self.res_W2 + self.res_b2).astype(np.float32)
        return np.clip(u_base + du, -U_MAX, U_MAX).astype(np.float32)

    def _resolve_branch_weights(self, meta: dict[str, Any]) -> tuple[float, float]:
        if not self._residual_enabled:
            return 1.0, 0.0
        bw = meta.get("branch_weights")
        if not bw:
            return 0.5, 0.5
        w_base = max(0.0, float(bw.get("base", 0.5)))
        w_res = max(0.0, float(bw.get("residual", 0.5)))
        total = w_base + w_res
        if total <= 0.0:
            return 0.5, 0.5
        return w_base / total, w_res / total

    def predict_next_latent_branch(
        self,
        latent_z: Any,
        action: Any,
        branch_name: str = "base",
    ) -> np.ndarray:
        """Predict one-step forward latent state under a specific dynamics branch."""
        z = np.asarray(latent_z, dtype=np.float32)
        a = np.asarray(action, dtype=np.float32)
        z_next = z + z @ self.W_dyn_z + a @ self.W_dyn_a + self.b_dyn
        if branch_name == "residual" and self._residual_enabled:
            z_next = z_next + z @ self.res_W_dyn_z + a @ self.res_W_dyn_a + self.res_b_dyn
        return z_next.astype(np.float32)

    def predict_next_latent(
        self,
        latent_z: Any,
        action: Any,
        *,
        branch_weights: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Predict one-step forward latent state ``z_hat_{t+1}`` given ``(z_t, action)``."""
        z_base = self.predict_next_latent_branch(latent_z, action, "base")
        if not self._residual_enabled:
            return z_base
        w_base, w_res = self._resolve_branch_weights({"branch_weights": branch_weights})
        if w_res <= 1e-6:
            return z_base
        z_res = self.predict_next_latent_branch(latent_z, action, "residual")
        return (w_base * z_base + w_res * z_res).astype(np.float32)

    def compute_branch_innovations(
        self,
        prev_latent_z: np.ndarray,
        prev_action: np.ndarray,
        actual_next_latent_z: np.ndarray,
    ) -> dict[str, float]:
        """Compute per-branch one-step dynamical latent innovation residuals ``d(z_hat, z)``."""
        actual = np.asarray(actual_next_latent_z, dtype=np.float32).reshape(LATENT_DIM)
        pred_base = self.predict_next_latent_branch(prev_latent_z, prev_action, "base")
        # Measure one-step forward prediction error over the dynamical latent coordinates z[0:6].
        innovations = {"base": float(np.linalg.norm(pred_base[:6] - actual[:6]))}
        if self._residual_enabled:
            pred_res = self.predict_next_latent_branch(prev_latent_z, prev_action, "residual")
            innovations["residual"] = float(np.linalg.norm(pred_res[:6] - actual[:6]))
        return innovations

    def _extract_step_telemetry(self, ctx: IntentStepContext) -> LatentTelemetry:
        meta = ctx.meta or {}
        tel = meta.get("telemetry")
        if isinstance(tel, LatentTelemetry):
            return tel
        return LatentTelemetry(
            k_supply=float(meta.get("k_supply", NOMINAL_K_SUPPLY)),
            q_demand=float(meta.get("q_demand", Q_DEMAND_TASK)),
            latent_innovation=float(meta.get("prev_innovation", 0.0)),
        )

    def predict_direct(self, ctx: IntentStepContext) -> PolicyStepOutput:
        """Fast zero-search direct INTACT 4-slot policy inference (``mode='direct'``)."""
        t0 = time.perf_counter()
        x = self.build_four_slot_vector(ctx)
        meta = ctx.meta or {}

        w_base, w_res = self._resolve_branch_weights(meta)
        if w_res > 1e-6 and self._residual_enabled:
            u_base = self._policy_forward_base(x)
            u_res = self._policy_forward_residual(x)
            action = np.clip(w_base * u_base + w_res * u_res, -U_MAX, U_MAX).astype(np.float32)
        else:
            action = self._policy_forward_base(x)

        z_next = self.predict_next_latent(
            ctx.latent_z,
            action,
            branch_weights=meta.get("branch_weights"),
        )
        telemetry = self._extract_step_telemetry(ctx)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PolicyStepOutput(
            action=action,
            mode="direct",
            predicted_next_latent=z_next,
            telemetry=telemetry,
            candidate_count=1,
            latency_ms=elapsed_ms,
        )

    def predict_guarded(
        self,
        ctx: IntentStepContext,
        num_candidates: int = 32,
    ) -> PolicyStepOutput:
        """Forward-predictor verified local search fallback (``mode='guarded'``).

        Evaluates ``num_candidates`` actions in the neighborhood of the Direct action
        using vectorized 2-step forward latent rollouts (plus causal one-step innovation
        disturbance compensation) to avoid obstacles and minimize target distance.
        """
        t0 = time.perf_counter()
        x = self.build_four_slot_vector(ctx)
        meta = ctx.meta or {}
        z = np.asarray(ctx.latent_z, dtype=np.float32).reshape(LATENT_DIM)

        w_base, w_res = self._resolve_branch_weights(meta)
        if w_res > 1e-6 and self._residual_enabled:
            u_direct = np.clip(
                w_base * self._policy_forward_base(x)
                + w_res * self._policy_forward_residual(x),
                -U_MAX,
                U_MAX,
            ).astype(np.float32)
        else:
            u_direct = self._policy_forward_base(x)

        k_cand = max(1, int(num_candidates))
        offsets = self._offsets_cache.get(k_cand)
        if offsets is None:
            offsets = _build_candidate_offsets(k_cand)
            self._offsets_cache[k_cand] = offsets

        candidates = np.clip(u_direct[None, :] + offsets, -U_MAX, U_MAX).astype(np.float32)

        # Causal online innovation disturbance vector (strictly from t-1, zero regime labels).
        prev_innov_vec = meta.get("prev_innovation_vec")
        if prev_innov_vec is not None:
            dz_disturb = np.asarray(prev_innov_vec, dtype=np.float32).reshape(LATENT_DIM)
            if not bool(np.all(np.isfinite(dz_disturb))):
                dz_disturb = np.zeros(LATENT_DIM, dtype=np.float32)
        else:
            dz_disturb = np.zeros(LATENT_DIM, dtype=np.float32)

        # Vectorized 3-step forward latent prediction across all candidates.
        z_batch = np.broadcast_to(z[None, :], (k_cand, LATENT_DIM))
        bw = meta.get("branch_weights")
        z_next_1 = self.predict_next_latent(z_batch, candidates, branch_weights=bw)
        z_corr_1 = z_next_1 + 0.95 * dz_disturb[None, :]
        z_corr_2 = (
            self.predict_next_latent(z_corr_1, candidates, branch_weights=bw)
            + 0.95 * dz_disturb[None, :]
        )
        z_corr_3 = (
            self.predict_next_latent(z_corr_2, candidates, branch_weights=bw)
            + 0.95 * dz_disturb[None, :]
        )

        # Decode predicted positions in world coordinates.
        pos_1 = np.column_stack([z_corr_1[:, 0] * 3.0, z_corr_1[:, 1] * 2.0])
        pos_2 = np.column_stack([z_corr_2[:, 0] * 3.0, z_corr_2[:, 1] * 2.0])
        pos_3 = np.column_stack([z_corr_3[:, 0] * 3.0, z_corr_3[:, 1] * 2.0])
        vel_2 = np.column_stack([z_corr_2[:, 2] * 2.5, z_corr_2[:, 3] * 2.5])

        # Target cost (prefers moving smoothly toward goal without overshoot).
        goal_pos = meta.get("goal_pos")
        if goal_pos is not None:
            goal = np.asarray(goal_pos, dtype=np.float32).reshape(2)
        else:
            pos_now = np.array([z[0] * 3.0, z[1] * 2.0], dtype=np.float32)
            goal = pos_now + np.array([z[4] * 4.0, z[5] * 3.0], dtype=np.float32)

        dist_1 = np.linalg.norm(pos_1 - goal[None, :], axis=1)
        dist_2 = np.linalg.norm(pos_2 - goal[None, :], axis=1)
        dist_3 = np.linalg.norm(pos_3 - goal[None, :], axis=1)
        goal_cost = (
            0.45 * dist_1
            + 0.75 * dist_2
            + 0.95 * dist_3
            + 0.08 * np.sum(vel_2 ** 2, axis=1)
        )

        # Safety barrier against obstacles (purely physical geometric clearance).
        safety_cost = np.zeros(k_cand, dtype=np.float32)
        obstacles = meta.get("obstacles")
        if obstacles is not None:
            obs_arr = np.asarray(obstacles, dtype=np.float32).reshape(-1, 3)
            if obs_arr.shape[0] > 0:
                margin = 0.50
                for pred_pos, weight in ((pos_1, 1.5), (pos_2, 1.8), (pos_3, 1.4)):
                    diffs = pred_pos[:, None, :] - obs_arr[None, :, :2]
                    clearances = np.linalg.norm(diffs, axis=2) - obs_arr[None, :, 2]
                    penetration = np.maximum(0.0, margin - clearances)
                    hard_hit = (clearances <= 0.12).astype(np.float32) * 320.0
                    safety_cost += weight * np.sum(240.0 * (penetration ** 2) + hard_hit, axis=1)

        # Mild regularization toward direct action when safe.
        reg_cost = 0.03 * np.sum((candidates - u_direct[None, :]) ** 2, axis=1)
        total_cost = goal_cost + safety_cost + reg_cost

        best_idx = int(np.argmin(total_cost))
        best_action = candidates[best_idx].astype(np.float32)
        best_z_next = z_next_1[best_idx].astype(np.float32)

        telemetry = self._extract_step_telemetry(ctx)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PolicyStepOutput(
            action=best_action,
            mode="guarded",
            predicted_next_latent=best_z_next,
            telemetry=telemetry,
            candidate_count=k_cand,
            latency_ms=elapsed_ms,
        )

    def clone(self) -> LightweightIntactSADLAdapter:
        """Create an independent deep copy of this adapter."""
        return copy.deepcopy(self)


def collect_pool0_training_data(
    adapter: LightweightIntactSADLAdapter,
    pool0_episodes: Sequence[EpisodeSpec],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect clean Pool-0 expert demonstrations for initial offline pretraining."""
    xs: list[np.ndarray] = []
    us: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    a_dyn: list[np.ndarray] = []
    z_nexts: list[np.ndarray] = []

    for ep in pool0_episodes:
        env = IntactClosedLoopEnv(ep)
        obs = env.reset()
        action_hist: list[np.ndarray] = []
        hist_indices: list[int] = []

        for step_idx in range(ep.horizon):
            z_t, tel = adapter.encode_observation(
                obs.raw_obs,
                meta={"encoder_ref": obs.encoder_ref},
            )
            intent_m = adapter.build_intent(z_t, obs.goal_pos)
            ctx = IntentStepContext(
                latent_z=z_t,
                intent_m=intent_m,
                action_history=list(action_hist),
                meta={
                    "step_idx": step_idx,
                    "history_indices": list(hist_indices),
                    "telemetry": tel,
                },
            )
            x_t = adapter.build_four_slot_vector(ctx)
            u_exp = compute_nominal_expert_action(
                env.pos, env.vel, env.goal, ep.obstacle_matrix()
            )
            next_obs, _, _ = env.step(u_exp)
            z_tp1, _ = adapter.encode_observation(
                next_obs.raw_obs,
                meta={"encoder_ref": next_obs.encoder_ref},
            )

            xs.append(x_t)
            us.append(u_exp)
            zs.append(z_t)
            a_dyn.append(u_exp)
            z_nexts.append(z_tp1)

            action_hist.append(u_exp.copy())
            hist_indices.append(step_idx)
            obs = next_obs

    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.stack(us, axis=0).astype(np.float32),
        np.stack(zs, axis=0).astype(np.float32),
        np.stack(a_dyn, axis=0).astype(np.float32),
        np.stack(z_nexts, axis=0).astype(np.float32),
    )


def fit_linear_dynamics(
    zs: np.ndarray,
    actions: np.ndarray,
    z_nexts: np.ndarray,
    *,
    ridge: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form ridge fit for ``z_{t+1} - z_t = z_t @ W_z + a_t @ W_a + b``."""
    n = zs.shape[0]
    dz = (z_nexts - zs).astype(np.float64)
    design = np.concatenate(
        [zs.astype(np.float64), actions.astype(np.float64), np.ones((n, 1), dtype=np.float64)],
        axis=1,
    )
    reg = ridge * np.eye(design.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    theta = np.linalg.solve(design.T @ design + reg, design.T @ dz)
    w_z = theta[:LATENT_DIM, :].astype(np.float32)
    w_a = theta[LATENT_DIM : LATENT_DIM + ACTION_DIM, :].astype(np.float32)
    bias = theta[-1, :].astype(np.float32)
    return w_z, w_a, bias


def train_mlp_adam(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    x_data: np.ndarray,
    y_target: np.ndarray,
    *,
    lr: float = 0.025,
    steps: int = 160,
    l2_reg: float = 1e-4,
    output_tanh_scale: float | None = U_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized pure-NumPy Adam trainer for a compact 2-layer tanh MLP."""
    params = [
        w1.astype(np.float64).copy(),
        b1.astype(np.float64).copy(),
        w2.astype(np.float64).copy(),
        b2.astype(np.float64).copy(),
    ]
    m_state = [np.zeros_like(p) for p in params]
    v_state = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    x64 = x_data.astype(np.float64)
    y64 = y_target.astype(np.float64)
    inv_n = 1.0 / max(x64.shape[0], 1)

    for step in range(1, steps + 1):
        pw1, pb1, pw2, pb2 = params
        pre_h = x64 @ pw1 + pb1
        h = np.tanh(pre_h)
        raw_out = h @ pw2 + pb2
        if output_tanh_scale is not None:
            t_out = np.tanh(raw_out)
            pred = output_tanh_scale * t_out
            d_raw = (2.0 * inv_n) * (pred - y64) * output_tanh_scale * (1.0 - t_out ** 2)
        else:
            pred = raw_out
            d_raw = (2.0 * inv_n) * (pred - y64)

        g_w2 = h.T @ d_raw + 2.0 * l2_reg * pw2
        g_b2 = np.sum(d_raw, axis=0)
        d_h = (d_raw @ pw2.T) * (1.0 - h ** 2)
        g_w1 = x64.T @ d_h + 2.0 * l2_reg * pw1
        g_b1 = np.sum(d_h, axis=0)

        grads = [g_w1, g_b1, g_w2, g_b2]
        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        for idx, g in enumerate(grads):
            m_state[idx] = beta1 * m_state[idx] + (1.0 - beta1) * g
            v_state[idx] = beta2 * v_state[idx] + (1.0 - beta2) * (g * g)
            m_hat = m_state[idx] / bc1
            v_hat = v_state[idx] / bc2
            params[idx] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return (
        params[0].astype(np.float32),
        params[1].astype(np.float32),
        params[2].astype(np.float32),
        params[3].astype(np.float32),
    )


def train_frozen_v1_adapter(
    pool0_episodes: Sequence[EpisodeSpec],
    *,
    seed: int = 2026,
    policy_steps: int = 180,
) -> tuple[LightweightIntactSADLAdapter, str]:
    """Train a compact INTACT+SADL adapter strictly on Pool 0 and freeze to ``sha256_v1``."""
    adapter = LightweightIntactSADLAdapter(seed=seed, model_version="v1")
    xs, us, zs, a_dyn, z_nexts = collect_pool0_training_data(adapter, pool0_episodes)

    # 1. Fit base linear forward latent predictor on Pool 0 transitions.
    w_z, w_a, b_d = fit_linear_dynamics(zs, a_dyn, z_nexts, ridge=1e-4)
    adapter.W_dyn_z = w_z
    adapter.W_dyn_a = w_a
    adapter.b_dyn = b_d

    # 2. Fit base 4-slot INTACT policy MLP on Pool 0 expert demonstrations.
    w1, b1, w2, b2 = train_mlp_adam(
        adapter.W1,
        adapter.b1,
        adapter.W2,
        adapter.b2,
        xs,
        us,
        lr=0.025,
        steps=policy_steps,
        l2_reg=1e-4,
        output_tanh_scale=U_MAX,
    )
    adapter.W1, adapter.b1, adapter.W2, adapter.b2 = w1, b1, w2, b2

    sha256_v1 = adapter.freeze()
    return adapter, sha256_v1


__all__ = [
    "ACTION_DIM",
    "ACTION_SLOT_DIM",
    "EPISODE_HORIZON",
    "FOUR_SLOT_DIM",
    "LATENT_DIM",
    "LightweightIntactSADLAdapter",
    "NOMINAL_K_SUPPLY",
    "Q_DEMAND_TASK",
    "collect_pool0_training_data",
    "fit_linear_dynamics",
    "train_frozen_v1_adapter",
    "train_mlp_adam",
]
