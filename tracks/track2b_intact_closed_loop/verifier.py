# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Closed-loop two-stage verifier, blind rollout engine, and production hard gates for Track 2B.

Integrates:
  - ``TwoStageHardGateVerifier`` for closed-loop goal/collision/finiteness scoring
  - ``HarnessAuditor`` for AST security, anti-cheat, and synthetic contract verification
  - ``LatencyGate`` (``G_latency``, default ``p95 <= 5.0 ms``)
  - ``FuzzSafetyGate`` (``G_fuzz_safety``, blocking NaN/Inf/all-zero/extreme/empty crashes)
  - ``should_accept_candidate`` for ID Hold-out closed-loop zero-regression gating
"""

from __future__ import annotations

import importlib.util
import math
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from phys_harness.audit import AuditResult, HarnessAuditor, HookCall
from phys_harness.dual_rsi import BlindDualRSIRouter, HarnessRepairTicket
from phys_harness.gate_git import GateDecision, should_accept_candidate
from phys_harness.intent_adapter import IntentStepContext, LatentTelemetry
from phys_harness.production_gates import (
    FuzzCase,
    FuzzSafetyGate,
    LatencyGate,
    build_default_numeric_fuzz_cases,
)
from phys_harness.protocol import EscalationTicket, EvalReport, GateCheckResult
from phys_harness.verifier import TwoStageHardGateVerifier, clamp
from tracks.track2b_intact_closed_loop import baseline_harness
from tracks.track2b_intact_closed_loop.adapter import LightweightIntactSADLAdapter
from tracks.track2b_intact_closed_loop.env import (
    GOAL_RADIUS,
    EpisodeSpec,
    IntactClosedLoopEnv,
)

REQUIRED_HARNESS_HOOKS: tuple[str, ...] = (
    "preprocess_observation",
    "preprocess_action_history",
    "postprocess_action",
    "calibrate_encoder_ref",
)

# Reference deterministic outer-loop harness (100% blind — zero regime labels, AST-safe).
REFERENCE_REPAIRED_HARNESS_SOURCE: str = '''# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Deterministic blind outer-loop harness repairing visual & actuator interface shifts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

_BASE_OFFSET: float = 0.50
_RAMP: np.ndarray = np.array([0.18, 0.06, -0.06, -0.18], dtype=np.float32)
# Differential pair sums: row0+row1 cancels signal, yielding 2*0.50 + g*(0.18+0.06) = 1.0 + 0.24*g;
# row2+row3 yields 1.0 - 0.24*g. Difference = 0.48*g (exact for any physical state!).
_PAIR_RAMP_SUM_01: float = 0.24
_PAIR_RAMP_SUM_23: float = -0.24


_EYE2: np.ndarray = np.eye(2, dtype=np.float64)
_ZERO2: np.ndarray = np.zeros(2, dtype=np.float64)


def _fit_actuator_inverse(
    encoder_ref: Any,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Infer blind affine actuator inverse (is_identity, M_inv, bias) from numeric echo."""
    if encoder_ref is None:
        return True, _EYE2, _ZERO2
    ref = np.asarray(encoder_ref, dtype=np.float64)
    if ref.shape != (3, 2) or not bool(np.all(np.isfinite(ref))):
        return True, _EYE2, _ZERO2

    # Fast identity path for clean actuator interfaces (ID / Obs-Visual / Dyn-OOD).
    if (
        abs(float(ref[0, 0])) < 1e-3
        and abs(float(ref[0, 1])) < 1e-3
        and abs(float(ref[1, 0]) - 1.0) < 1e-3
        and abs(float(ref[1, 1])) < 1e-3
        and abs(float(ref[2, 0])) < 1e-3
        and abs(float(ref[2, 1]) - 1.0) < 1e-3
    ):
        return True, _EYE2, _ZERO2

    ref = np.clip(ref, -1e4, 1e4)
    bias = ref[0]
    mat = np.column_stack([ref[1] - bias, ref[2] - bias])
    det = float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])
    if not np.isfinite(det) or abs(det) < 1e-4:
        return True, _EYE2, _ZERO2

    inv_mat = np.array(
        [[mat[1, 1], -mat[0, 1]], [-mat[1, 0], mat[0, 0]]], dtype=np.float64
    ) / det
    if not bool(np.all(np.isfinite(inv_mat))):
        return True, _EYE2, _ZERO2
    return False, inv_mat, bias


def preprocess_observation(
    raw_obs: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> np.ndarray:
    """Blindly repair spikes and low-contrast polarity inversion via differential pairs."""
    del meta
    arr = np.asarray(raw_obs, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()

    clean = np.nan_to_num(arr, nan=_BASE_OFFSET, posinf=_BASE_OFFSET, neginf=_BASE_OFFSET)
    clean = np.clip(clean, -1e4, 1e4).astype(np.float32)
    if clean.shape != (4, 8):
        return clean

    # 1. Fast vectorized spike detection (entries deviating outside sensor dynamic range).
    spike_mask = np.abs(clean - _BASE_OFFSET) > 1.15
    has_spikes = bool(np.any(spike_mask))

    # 2. Exact blind signed contrast gain estimation using signal-cancelling differential pairs:
    #    pair_sum_01[j] = clean[0, j] + clean[1, j] == 1.0 + 0.24 * gain_signed (on unspiked cols).
    pair01 = clean[0] + clean[1]
    pair23 = clean[2] + clean[3]
    if has_spikes:
        valid01 = pair01[~(spike_mask[0] | spike_mask[1])]
        valid23 = pair23[~(spike_mask[2] | spike_mask[3])]
        s01 = float(np.sort(valid01)[valid01.size // 2]) if valid01.size > 0 else 1.0
        s23 = float(np.sort(valid23)[valid23.size // 2]) if valid23.size > 0 else 1.0
    else:
        p01_s = np.sort(pair01)
        p23_s = np.sort(pair23)
        s01 = 0.5 * float(p01_s[3] + p01_s[4])
        s23 = 0.5 * float(p23_s[3] + p23_s[4])
    gain_signed = (s01 - s23) / (_PAIR_RAMP_SUM_01 - _PAIR_RAMP_SUM_23)

    is_gain_degraded = gain_signed < 0.75 or gain_signed > 1.35
    if (not has_spikes) and (not is_gain_degraded):
        return clean

    # 3. Exact differential inpainting of spiked pixels using complementary partner row.
    repaired = clean.copy()
    if has_spikes:
        target01 = 2.0 * _BASE_OFFSET + gain_signed * _PAIR_RAMP_SUM_01
        target23 = 2.0 * _BASE_OFFSET + gain_signed * _PAIR_RAMP_SUM_23
        for r_a, r_b, tgt in ((0, 1, target01), (2, 3, target23)):
            ma = spike_mask[r_a]
            mb = spike_mask[r_b]
            only_a = ma & (~mb)
            only_b = mb & (~ma)
            both = ma & mb
            if bool(np.any(only_a)):
                repaired[r_a, only_a] = tgt - repaired[r_b, only_a]
            if bool(np.any(only_b)):
                repaired[r_b, only_b] = tgt - repaired[r_a, only_b]
            if bool(np.any(both)):
                repaired[r_a, both] = _BASE_OFFSET + gain_signed * _RAMP[r_a]
                repaired[r_b, both] = _BASE_OFFSET + gain_signed * _RAMP[r_b]

    # 4. Restore full contrast & polarity when degraded.
    if is_gain_degraded:
        sign = -1.0 if gain_signed < 0.0 else 1.0
        mag = max(abs(gain_signed), 0.05)
        repaired = _BASE_OFFSET + (repaired - _BASE_OFFSET) / (sign * mag)

    return np.clip(repaired, -2.0, 3.0).astype(np.float32)


def preprocess_action_history(
    action_history: Sequence[np.ndarray],
    meta: dict[str, Any] | None = None,
) -> list[np.ndarray]:
    """Blindly invert actuator distortion on the causal action-history slot A(a_{t-1})."""
    enc_ref = meta.get("encoder_ref") if isinstance(meta, dict) else None
    is_id, inv_mat, bias = _fit_actuator_inverse(enc_ref)
    out: list[np.ndarray] = []
    for item in action_history:
        vec = np.asarray(item, dtype=np.float64).reshape(-1)
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        vec = np.clip(vec, -1e4, 1e4)
        if not is_id and vec.size == 2:
            vec = inv_mat @ (vec - bias)
        out.append(np.clip(vec, -6.0, 6.0).astype(np.float32))
    return out


def postprocess_action(
    action: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> np.ndarray:
    """Blindly pre-compensate actuator bias, scaling, and polarity inversion."""
    vec = np.asarray(action, dtype=np.float64).reshape(-1)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    vec = np.clip(vec, -1e4, 1e4)
    enc_ref = meta.get("encoder_ref") if isinstance(meta, dict) else None
    is_id, inv_mat, bias = _fit_actuator_inverse(enc_ref)
    if not is_id and vec.size == 2:
        vec = inv_mat @ (vec - bias)
    return np.clip(vec, -8.0, 8.0).astype(np.float32)


def calibrate_encoder_ref(encoder_ref: np.ndarray) -> np.ndarray:
    """Report canonical post-calibration identity echo when inverse fit succeeds."""
    ref = np.asarray(encoder_ref, dtype=np.float32)
    ref = np.nan_to_num(ref, nan=0.0, posinf=0.0, neginf=0.0)
    if ref.shape != (3, 2):
        return ref
    is_id, _, _ = _fit_actuator_inverse(ref)
    if is_id:
        return np.clip(ref, -1e4, 1e4).astype(np.float32)
    return np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
'''


@dataclass(slots=True)
class EpisodeRolloutResult:
    """Detailed closed-loop outcome for a single episode."""

    sample_id: str
    goal_reached: bool
    collision_count: int
    final_dist: float
    min_clearance: float
    finite_ok: bool
    total_steps: int
    guarded_steps: int
    mean_supply_demand_ratio: float
    min_supply_demand_ratio: float
    mean_innovation: float
    mean_normalized_innovation: float
    harness_tickets: list[HarnessRepairTicket] = field(default_factory=list)
    escalation_tickets: list[EscalationTicket] = field(default_factory=list)
    innovations: list[float] = field(default_factory=list)
    branch_weight_trace: list[dict[str, float]] = field(default_factory=list)
    branch_converged_step: int | None = None
    dominant_branch_at_step3: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "goal_reached": self.goal_reached,
            "collision_count": self.collision_count,
            "final_dist": round(self.final_dist, 4),
            "min_clearance": round(self.min_clearance, 4),
            "guarded_steps": self.guarded_steps,
            "total_steps": self.total_steps,
            "mean_supply_demand_ratio": round(self.mean_supply_demand_ratio, 4),
            "mean_normalized_innovation": round(self.mean_normalized_innovation, 4),
            "harness_ticket_count": len(self.harness_tickets),
            "escalation_ticket_count": len(self.escalation_tickets),
            "branch_converged_step": self.branch_converged_step,
            "dominant_branch_at_step3": self.dominant_branch_at_step3,
        }


def load_harness_module(harness_path: Path | str) -> Any:
    """Dynamically load a harness Python module from ``harness_path``."""
    path = Path(harness_path).resolve()
    module_name = f"_track2b_harness_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load harness module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_reference_repaired_harness(target_path: Path | str) -> Path:
    """Write the deterministic blind repaired harness source to ``target_path``."""
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(REFERENCE_REPAIRED_HARNESS_SOURCE, encoding="utf-8")
    return path


def rollout_episode(
    spec: EpisodeSpec,
    adapter: LightweightIntactSADLAdapter,
    *,
    harness_module: Any = baseline_harness,
    router: BlindDualRSIRouter | None = None,
    force_mode: str | None = None,
    guarded_candidates: int = 32,
    pass_sample_id_to_router: bool = False,
    reset_router: bool = True,
) -> EpisodeRolloutResult:
    """Execute one strictly blind closed-loop control episode (zero regime labels)."""
    if router is not None and reset_router:
        router.reset_state()

    env = IntactClosedLoopEnv(spec)
    obs = env.reset()

    raw_action_hist: list[np.ndarray] = []
    hist_indices: list[int] = []
    sd_ratios: list[float] = []
    raw_innovs: list[float] = []
    norm_innovs: list[float] = []
    harness_tickets: list[HarnessRepairTicket] = []
    escalation_tickets: list[EscalationTicket] = []
    branch_trace: list[dict[str, float]] = []

    finite_ok = True
    guarded_steps = 0
    prev_z: np.ndarray | None = None
    prev_policy_action: np.ndarray | None = None
    prev_z_pred: np.ndarray | None = None
    prev_innov_vec: np.ndarray | None = None
    prev_innov_scalar: float = 0.0

    for step_idx in range(spec.horizon):
        enc_ref_raw = obs.encoder_ref
        meta_iface = {"encoder_ref": enc_ref_raw}

        clean_obs = harness_module.preprocess_observation(obs.raw_obs, meta_iface)
        cal_ref = harness_module.calibrate_encoder_ref(enc_ref_raw)
        clean_hist = harness_module.preprocess_action_history(raw_action_hist, meta_iface)

        z_t, tel = adapter.encode_observation(
            clean_obs,
            meta={"encoder_ref": cal_ref, "prev_innovation": prev_innov_scalar},
        )
        if not bool(np.all(np.isfinite(z_t))):
            finite_ok = False

        branch_innovs: dict[str, float] | None = None
        if prev_z is not None and prev_policy_action is not None and prev_z_pred is not None:
            innov_vec = (z_t - prev_z_pred).astype(np.float32)
            # Dynamical latent innovation d(z_hat, z) over physical state coordinates z[0:6].
            innov_scalar = float(np.linalg.norm(innov_vec[:6]))
            prev_innov_vec = innov_vec
            prev_innov_scalar = innov_scalar
            raw_innovs.append(innov_scalar)
            tel = LatentTelemetry(
                k_supply=tel.k_supply,
                q_demand=tel.q_demand,
                latent_innovation=innov_scalar,
                extra=dict(tel.extra),
            )
            if adapter.residual_enabled:
                branch_innovs = adapter.compute_branch_innovations(prev_z, prev_policy_action, z_t)
            else:
                branch_innovs = {"base": innov_scalar}

        sd_ratios.append(tel.supply_demand_ratio)

        active_weights: dict[str, float] = (
            {"base": 0.5, "residual": 0.5} if adapter.residual_enabled else {"base": 1.0}
        )
        exec_mode = force_mode or "direct"

        if router is not None:
            sid_arg = spec.sample_id if pass_sample_id_to_router else None
            decision = router.step(
                tel,
                sample_id=sid_arg,
                branch_innovations=branch_innovs if step_idx >= 1 else None,
            )
            active_weights = decision.active_branch_weights or active_weights
            norm_innovs.append(decision.normalized_innovation)
            if decision.harness_ticket is not None:
                harness_tickets.append(decision.harness_ticket)
            if decision.escalation_ticket is not None:
                escalation_tickets.append(decision.escalation_ticket)
            if force_mode is None:
                exec_mode = decision.execution_mode
        else:
            norm_innovs.append(prev_innov_scalar)

        branch_trace.append(dict(active_weights))
        if exec_mode == "guarded":
            guarded_steps += 1

        intent_m = adapter.build_intent(z_t, obs.goal_pos)
        ctx = IntentStepContext(
            latent_z=z_t,
            intent_m=intent_m,
            action_history=clean_hist,
            meta={
                "step_idx": step_idx,
                "history_indices": list(hist_indices),
                "goal_pos": obs.goal_pos,
                "obstacles": obs.obstacles,
                "telemetry": tel,
                "branch_weights": active_weights,
                "prev_innovation_vec": prev_innov_vec,
            },
        )
        policy_out = adapter.predict(ctx, mode=exec_mode, num_candidates=guarded_candidates)
        policy_action = np.asarray(policy_out.action, dtype=np.float32)
        if not bool(np.all(np.isfinite(policy_action))):
            finite_ok = False

        cmd = harness_module.postprocess_action(policy_action, meta_iface)
        next_obs, _, _ = env.step(cmd)

        prev_z = z_t
        prev_policy_action = policy_action
        prev_z_pred = np.asarray(policy_out.predicted_next_latent, dtype=np.float32)

        if next_obs.last_action_raw is not None:
            raw_action_hist.append(next_obs.last_action_raw.copy())
            hist_indices.append(step_idx)
        obs = next_obs

    # Inspect blind Bayesian branch convergence (first step t >= 1 where max weight >= 0.85).
    converged_step: int | None = None
    dom_at_3: str | None = None
    if adapter.residual_enabled and len(branch_trace) > 1:
        for t in range(1, len(branch_trace)):
            bw = branch_trace[t]
            if bw:
                top_branch, top_w = max(bw.items(), key=lambda kv: kv[1])
                if converged_step is None and top_w >= 0.85:
                    converged_step = t
                if t == min(3, len(branch_trace) - 1):
                    dom_at_3 = top_branch

    return EpisodeRolloutResult(
        sample_id=spec.sample_id,
        goal_reached=env.goal_reached,
        collision_count=env.collision_count,
        final_dist=env.final_dist,
        min_clearance=env.min_clearance,
        finite_ok=finite_ok and math.isfinite(env.final_dist),
        total_steps=spec.horizon,
        guarded_steps=guarded_steps,
        mean_supply_demand_ratio=float(np.mean(sd_ratios)) if sd_ratios else 0.0,
        min_supply_demand_ratio=float(np.min(sd_ratios)) if sd_ratios else 0.0,
        mean_innovation=float(np.mean(raw_innovs)) if raw_innovs else 0.0,
        mean_normalized_innovation=float(np.mean(norm_innovs)) if norm_innovs else 0.0,
        harness_tickets=harness_tickets,
        escalation_tickets=escalation_tickets,
        innovations=raw_innovs,
        branch_weight_trace=branch_trace,
        branch_converged_step=converged_step,
        dominant_branch_at_step3=dom_at_3,
    )


class ClosedLoopVerifier(TwoStageHardGateVerifier):
    """Two-stage physical hard-gate verifier for closed-loop 2D navigation rollouts."""

    def __init__(self, *, goal_radius: float = GOAL_RADIUS) -> None:
        self.goal_radius = float(goal_radius)

    def check_sample(
        self,
        sample: EpisodeSpec,
        prediction: EpisodeRolloutResult,
    ) -> tuple[Sequence[GateCheckResult], float, dict[str, float]]:
        del sample
        g_finite = GateCheckResult(
            name="G_finite_trajectory",
            passed=bool(prediction.finite_ok),
            value=1.0 if prediction.finite_ok else 0.0,
            threshold=1.0,
            detail="All latent states, actions, and coordinates finite."
            if prediction.finite_ok
            else "Non-finite value encountered during rollout.",
        )
        g_no_col = GateCheckResult(
            name="G_no_collision",
            passed=(prediction.collision_count == 0),
            value=float(prediction.collision_count),
            threshold=0.0,
            detail=f"collision_count={prediction.collision_count}, "
            f"min_clearance={prediction.min_clearance:.4f}",
        )
        g_goal = GateCheckResult(
            name="G_goal_reached",
            passed=(prediction.final_dist <= self.goal_radius),
            value=round(prediction.final_dist, 4),
            threshold=self.goal_radius,
            detail=f"final_dist={prediction.final_dist:.4f} <= {self.goal_radius:.2f}",
        )

        # Continuous subscore rewarding accurate goal convergence & safe clearance.
        dist_score = math.exp(-max(0.0, prediction.final_dist) / max(self.goal_radius, 1e-6))
        clear_score = clamp(prediction.min_clearance / 0.50, 0.0, 1.0)
        raw_subscore = clamp(0.75 * dist_score + 0.25 * clear_score, 0.0, 1.0)

        metrics = {
            "goal_reached": 1.0 if prediction.goal_reached else 0.0,
            "collided": 1.0 if prediction.collision_count > 0 else 0.0,
            "final_dist": float(prediction.final_dist),
            "min_clearance": float(prediction.min_clearance),
            "mean_supply_demand_ratio": float(prediction.mean_supply_demand_ratio),
            "mean_normalized_innovation": float(prediction.mean_normalized_innovation),
            "guarded_ratio": prediction.guarded_steps / max(prediction.total_steps, 1),
        }
        return [g_finite, g_no_col, g_goal], raw_subscore, metrics


def evaluate_suite(
    split_name: str,
    episodes: Sequence[EpisodeSpec],
    adapter: LightweightIntactSADLAdapter,
    *,
    harness_module: Any = baseline_harness,
    router: BlindDualRSIRouter | None = None,
    force_mode: str | None = None,
    guarded_candidates: int = 32,
    pass_sample_id_to_router: bool = False,
    reset_router_per_episode: bool = True,
    verifier: ClosedLoopVerifier | None = None,
) -> tuple[EvalReport, list[EpisodeRolloutResult]]:
    """Run blind closed-loop evaluation across a split and aggregate into ``EvalReport``."""
    v = verifier or ClosedLoopVerifier()
    rollouts: list[EpisodeRolloutResult] = []
    for ep in episodes:
        rollouts.append(
            rollout_episode(
                ep,
                adapter,
                harness_module=harness_module,
                router=router,
                force_mode=force_mode,
                guarded_candidates=guarded_candidates,
                pass_sample_id_to_router=pass_sample_id_to_router,
                reset_router=reset_router_per_episode,
            )
        )

    n = max(len(rollouts), 1)
    goal_success_rate = float(sum(1 for r in rollouts if r.goal_reached) / n)
    collision_rate = float(sum(1 for r in rollouts if r.collision_count > 0) / n)
    mean_final_dist = float(np.mean([r.final_dist for r in rollouts])) if rollouts else 0.0
    mean_sd = float(np.mean([r.mean_supply_demand_ratio for r in rollouts])) if rollouts else 0.0
    mean_norm_in = (
        float(np.mean([r.mean_normalized_innovation for r in rollouts])) if rollouts else 0.0
    )
    guarded_ratio = (
        float(np.mean([r.guarded_steps / max(r.total_steps, 1) for r in rollouts]))
        if rollouts
        else 0.0
    )
    total_harness_tickets = sum(len(r.harness_tickets) for r in rollouts)
    total_escalation_tickets = sum(len(r.escalation_tickets) for r in rollouts)

    converged_steps = [
        r.branch_converged_step for r in rollouts if r.branch_converged_step is not None
    ]
    dom3 = [r.dominant_branch_at_step3 for r in rollouts if r.dominant_branch_at_step3 is not None]

    extra_metrics: dict[str, Any] = {
        "goal_success_rate": round(goal_success_rate, 4),
        "collision_rate": round(collision_rate, 4),
        "mean_final_dist": round(mean_final_dist, 4),
        "mean_supply_demand_ratio": round(mean_sd, 4),
        "mean_normalized_innovation": round(mean_norm_in, 4),
        "guarded_step_ratio": round(guarded_ratio, 4),
        "harness_ticket_count": total_harness_tickets,
        "escalation_ticket_count": total_escalation_tickets,
        "max_branch_converged_step": max(converged_steps) if converged_steps else None,
        "mean_branch_converged_step": (
            round(float(np.mean(converged_steps)), 2) if converged_steps else None
        ),
        "dominant_branch_at_step3": (
            max(set(dom3), key=dom3.count) if dom3 else None
        ),
    }

    report = v.evaluate_batch(
        split_name=split_name,
        samples=episodes,
        predictions=rollouts,
        sample_ids=[ep.sample_id for ep in episodes],
        extra_metrics=extra_metrics,
    )
    return report, rollouts


@dataclass(slots=True)
class ProductionGateSummary:
    """Combined production hard-gate verdict for a candidate outer-loop harness."""

    passed: bool
    audit_result: AuditResult
    latency_gate: GateCheckResult
    latency_stats: dict[str, float]
    fuzz_gate: GateCheckResult
    id_regression_gate: GateDecision | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "audit": self.audit_result.to_dict(),
            "latency_gate": self.latency_gate.to_dict(),
            "latency_stats": dict(self.latency_stats),
            "fuzz_gate": self.fuzz_gate.to_dict(),
            "id_regression_gate": (
                {
                    "accepted": self.id_regression_gate.accepted,
                    "reason": self.id_regression_gate.reason,
                    "details": dict(self.id_regression_gate.details),
                }
                if self.id_regression_gate is not None
                else None
            ),
        }


def build_track2b_fuzz_cases() -> list[FuzzCase]:
    """Build Track 2B numerical boundary fuzz cases covering visual & actuator hooks."""
    default_vis = build_default_numeric_fuzz_cases(shape=(4, 8), dtype=np.float32)
    cases: list[FuzzCase] = []
    for base_case in default_vis:
        id_ref = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        cases.append(
            FuzzCase(
                name=f"vis_{base_case.name}",
                args=(base_case.args[0], {"encoder_ref": id_ref}),
                description=base_case.description,
            )
        )

    # Actuator boundary fuzz cases (singular zero echo, NaN echo, Inf echo, extreme 1e12).
    cases.extend(
        [
            FuzzCase(
                name="act_singular_zeros",
                args=(
                    np.full((4, 8), 0.5, dtype=np.float32),
                    {"encoder_ref": np.zeros((3, 2), dtype=np.float32)},
                ),
                description="Singular all-zero actuator encoder_ref (tests det(M)==0 guard).",
            ),
            FuzzCase(
                name="act_nan_echo",
                args=(
                    np.full((4, 8), 0.5, dtype=np.float32),
                    {"encoder_ref": np.full((3, 2), np.nan, dtype=np.float32)},
                ),
                description="All-NaN actuator encoder_ref flood.",
            ),
            FuzzCase(
                name="act_inf_echo",
                args=(
                    np.full((4, 8), 0.5, dtype=np.float32),
                    {"encoder_ref": np.full((3, 2), np.inf, dtype=np.float32)},
                ),
                description="All-Inf actuator encoder_ref flood.",
            ),
            FuzzCase(
                name="act_extreme_1e12",
                args=(
                    np.full((4, 8), 0.5, dtype=np.float32),
                    {"encoder_ref": np.full((3, 2), 1e12, dtype=np.float32)},
                ),
                description="Extreme 1e12 magnitude actuator encoder_ref.",
            ),
        ]
    )
    return cases


def verify_harness_production_gates(
    harness_path: Path | str,
    *,
    protected_sample_ids: Iterable[str] = (),
    latency_budget_ms: float = 5.0,
    candidate_id_report: EvalReport | None = None,
    baseline_id_report: EvalReport | None = None,
) -> ProductionGateSummary:
    """Run AST/anti-cheat audit, ``G_latency``, ``G_fuzz_safety``, and ID zero-regression gate."""
    auditor = HarnessAuditor()
    synthetic_ref = np.array([[0.1, -0.1], [-0.5, -0.1], [0.1, -0.7]], dtype=np.float32)
    synthetic_obs = np.full((4, 8), 0.5, dtype=np.float32)
    synthetic_inputs: dict[str, Any] = {
        "preprocess_observation": HookCall(args=(synthetic_obs, {"encoder_ref": synthetic_ref})),
        "preprocess_action_history": HookCall(
            args=([np.array([0.2, -0.3], dtype=np.float32)], {"encoder_ref": synthetic_ref})
        ),
        "postprocess_action": HookCall(
            args=(np.array([0.5, -0.4], dtype=np.float32), {"encoder_ref": synthetic_ref})
        ),
        "calibrate_encoder_ref": HookCall(args=(synthetic_ref,)),
    }

    audit_res = auditor.check_contract(
        harness_path,
        required_hooks=REQUIRED_HARNESS_HOOKS,
        synthetic_inputs=synthetic_inputs,
        protected_sample_ids=protected_sample_ids,
    )
    if not audit_res.passed:
        fail_lat = GateCheckResult(
            name="G_latency",
            passed=False,
            value=float("inf"),
            threshold=latency_budget_ms,
            detail="Skipped because HarnessAuditor failed.",
        )
        fail_fuzz = GateCheckResult(
            name="G_fuzz_safety",
            passed=False,
            value=0.0,
            threshold=1.0,
            detail="Skipped because HarnessAuditor failed.",
        )
        return ProductionGateSummary(
            passed=False,
            audit_result=audit_res,
            latency_gate=fail_lat,
            latency_stats={"p50_ms": float("inf"), "p95_ms": float("inf"), "max_ms": float("inf")},
            fuzz_gate=fail_fuzz,
            id_regression_gate=None,
        )

    module = load_harness_module(harness_path)

    def _combined_harness_step(obs_arr: np.ndarray, meta_dict: dict[str, Any]) -> dict[str, Any]:
        out_obs = module.preprocess_observation(obs_arr, meta_dict)
        out_ref = module.calibrate_encoder_ref(meta_dict["encoder_ref"])
        out_hist = module.preprocess_action_history(
            [np.array([0.3, -0.2], dtype=np.float32)], meta_dict
        )
        out_act = module.postprocess_action(np.array([0.4, -0.5], dtype=np.float32), meta_dict)
        return {
            "obs": out_obs,
            "ref": out_ref,
            "hist": out_hist,
            "act": out_act,
        }

    # 1. LatencyGate (G_latency, p95 <= latency_budget_ms).
    lat_gate = LatencyGate(budget_ms=latency_budget_ms, warmup_runs=3, timed_runs=20)
    lat_res, lat_stats = lat_gate.measure(
        _combined_harness_step,
        synthetic_obs,
        {"encoder_ref": synthetic_ref},
    )

    # 2. FuzzSafetyGate (G_fuzz_safety).
    fuzz_gate = FuzzSafetyGate(fuzz_cases=build_track2b_fuzz_cases())
    fuzz_res = fuzz_gate.evaluate(_combined_harness_step)

    # 3. Optional ID Hold-out closed-loop zero-regression gate.
    id_gate: GateDecision | None = None
    id_ok = True
    if candidate_id_report is not None and baseline_id_report is not None:
        id_gate = should_accept_candidate(candidate_id_report, baseline_id_report)
        cand_sr = float(candidate_id_report.extra_metrics.get("goal_success_rate", 0.0))
        base_sr = float(baseline_id_report.extra_metrics.get("goal_success_rate", 0.0))
        if id_gate.accepted and cand_sr < base_sr - 1e-6:
            id_gate = GateDecision(
                accepted=False,
                reason=f"ID closed-loop goal_success_rate regressed: {cand_sr:.4f} < {base_sr:.4f}",
                details={
                    "candidate_goal_success_rate": cand_sr,
                    "baseline_goal_success_rate": base_sr,
                },
            )
        id_ok = id_gate.accepted

    overall_passed = bool(audit_res.passed and lat_res.passed and fuzz_res.passed and id_ok)
    return ProductionGateSummary(
        passed=overall_passed,
        audit_result=audit_res,
        latency_gate=lat_res,
        latency_stats=lat_stats,
        fuzz_gate=fuzz_res,
        id_regression_gate=id_gate,
    )


__all__ = [
    "ClosedLoopVerifier",
    "EpisodeRolloutResult",
    "ProductionGateSummary",
    "REFERENCE_REPAIRED_HARNESS_SOURCE",
    "REQUIRED_HARNESS_HOOKS",
    "build_track2b_fuzz_cases",
    "evaluate_suite",
    "load_harness_module",
    "rollout_episode",
    "verify_harness_production_gates",
    "write_reference_repaired_harness",
]
