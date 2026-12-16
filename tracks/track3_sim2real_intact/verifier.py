# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Two-stage hard-gate verifier, production gates, and Dual-RSI evaluator for Track 3."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from phys_harness.dual_rsi import BlindDualRSIRouter, RouterCalibrationProfile
from phys_harness.intent_adapter import (
    IntentStepContext,
    LatentTelemetry,
    validate_causal_history,
)
from phys_harness.production_gates import FuzzCase, FuzzSafetyGate, LatencyGate
from phys_harness.protocol import EscalationTicket, EvalReport, GateCheckResult
from phys_harness.verifier import TwoStageHardGateVerifier
from tracks.track3_sim2real_intact.adapters import (
    ExternalSunJEPAAdapter,
    compute_latent_innovation,
)
from tracks.track3_sim2real_intact.baseline_harness import (
    IdentitySim2RealHarness,
    ReferenceSim2RealHarness,
)
from tracks.track3_sim2real_intact.perturbations import (
    INTERFACE_TAX_PERTURBATIONS,
    PERTURBATION_NAMES,
    Sim2RealPerturbationSuite,
    TabletopTransitionSample,
)


@dataclass(slots=True)
class Sim2RealStepPrediction:
    """Per-step execution record evaluated by ``Sim2RealIntactVerifier``."""

    sample_id: str
    scenario: str
    step_idx: int
    raw_policy_action: np.ndarray
    commanded_action: np.ndarray
    realized_physical_action: np.ndarray
    execution_mode: str
    candidate_count: int
    latency_ms: float
    k_supply: float
    q_demand: float
    supply_demand_ratio: float
    raw_innovation: float
    normalized_innovation: float
    harness_repair_triggered: bool
    escalation_triggered: bool
    causal_audit_passed: bool
    weight_frozen_ok: bool


class Sim2RealIntactVerifier(TwoStageHardGateVerifier):
    """Two-stage physical hard-gate verifier for Track 3 Sim-to-Real stress tests."""

    def __init__(
        self,
        *,
        action_error_threshold: float = 0.28,
        min_supply_demand_ratio: float = 1.0,
        max_action_abs: float = 1.55,
    ) -> None:
        self.action_error_threshold = float(action_error_threshold)
        self.min_supply_demand_ratio = float(min_supply_demand_ratio)
        self.max_action_abs = float(max_action_abs)

    def check_sample(
        self,
        sample: TabletopTransitionSample,
        prediction: Sim2RealStepPrediction,
    ) -> tuple[Sequence[GateCheckResult], float, dict[str, float]]:
        realized = np.asarray(prediction.realized_physical_action, dtype=np.float64).reshape(-1)
        oracle = np.asarray(sample.oracle_action, dtype=np.float64).reshape(-1)

        is_finite = bool(realized.size > 0 and np.all(np.isfinite(realized)))
        max_abs = float(np.max(np.abs(realized))) if is_finite else float("inf")
        bounded_ok = bool(is_finite and max_abs <= self.max_action_abs)

        if is_finite and realized.shape == oracle.shape:
            action_err = float(np.linalg.norm(realized - oracle))
        else:
            action_err = float("inf")

        sd_ok = bool(
            math.isfinite(prediction.supply_demand_ratio)
            and prediction.supply_demand_ratio >= self.min_supply_demand_ratio
        )
        track_ok = bool(math.isfinite(action_err) and action_err <= self.action_error_threshold)

        gates = [
            GateCheckResult(
                name="G_weight_frozen",
                passed=bool(prediction.weight_frozen_ok),
                value=1.0 if prediction.weight_frozen_ok else 0.0,
                threshold=1.0,
                detail="Frozen SHA-256 weight fingerprint verified.",
            ),
            GateCheckResult(
                name="G_causal_history",
                passed=bool(prediction.causal_audit_passed),
                value=1.0 if prediction.causal_audit_passed else 0.0,
                threshold=1.0,
                detail="Strict causal action-history invariant verified.",
            ),
            GateCheckResult(
                name="G_action_finite_bounded",
                passed=bounded_ok,
                value=round(max_abs, 6) if math.isfinite(max_abs) else float("inf"),
                threshold=self.max_action_abs,
                detail=f"max|a_real|={max_abs:.4f} <= {self.max_action_abs:.2f}",
            ),
            GateCheckResult(
                name="G_supply_capacity",
                passed=sd_ok,
                value=round(prediction.supply_demand_ratio, 6),
                threshold=self.min_supply_demand_ratio,
                detail=(
                    f"k/q={prediction.supply_demand_ratio:.3f} "
                    f"(k={prediction.k_supply:.3f}, q={prediction.q_demand:.3f})"
                ),
            ),
            GateCheckResult(
                name="G_tracking_accuracy",
                passed=track_ok,
                value=round(action_err, 6) if math.isfinite(action_err) else float("inf"),
                threshold=self.action_error_threshold,
                detail=f"||a_real - a_oracle||_2={action_err:.4f} <= {self.action_error_threshold}",
            ),
        ]

        raw_subscore = math.exp(-2.0 * action_err) if math.isfinite(action_err) else 0.0
        metrics = {
            "action_l2_error": round(action_err, 6) if math.isfinite(action_err) else float("inf"),
            "supply_demand_ratio": round(prediction.supply_demand_ratio, 6),
            "raw_innovation": round(prediction.raw_innovation, 6),
            "normalized_innovation": round(prediction.normalized_innovation, 6),
            "latency_ms": round(prediction.latency_ms, 4),
        }
        return gates, raw_subscore, metrics


def compute_drop_recovery_rate(
    id_score: float,
    baseline_ood_score: float,
    harness_ood_score: float,
) -> float:
    """Compute fraction of Sim-to-Real drop recovered by outer Harness without weight updates."""
    drop = max(float(id_score) - float(baseline_ood_score), 0.0)
    if drop <= 1e-6:
        return 1.0 if float(harness_ood_score) >= float(baseline_ood_score) - 1e-6 else 0.0
    recovered = float(harness_ood_score) - float(baseline_ood_score)
    return float(max(0.0, min(1.0, recovered / drop)))


def build_track3_fuzz_cases(
    obs_shape: tuple[int, int, int] = (24, 24, 3),
    action_dim: int = 2,
) -> list[FuzzCase]:
    """Build boundary-value adversarial fuzz cases across obs, action history, and output action."""
    h, w, c = obs_shape
    zeros_obs = np.zeros((h, w, c), dtype=np.float32)
    nan_obs = np.full((h, w, c), np.nan, dtype=np.float32)
    inf_obs = np.full((h, w, c), np.inf, dtype=np.float32)
    inf_obs.reshape(-1)[1::2] = -np.inf
    extreme_obs = np.full((h, w, c), 1e12, dtype=np.float32)
    extreme_obs.reshape(-1)[1::2] = -1e12
    empty_obs = np.empty((0, w, c), dtype=np.float32)

    valid_meta = {
        "calibration": {
            "photometric": {
                "channel_gains": [1.28, 0.72, 0.34],
                "exposure_scale": 0.42,
                "gamma": 2.05,
                "color_mix_alpha": 0.58,
                "ambient_bias": [0.14, 0.11, 0.08],
            },
            "extrinsic": {
                "shift_x": 2.8,
                "shift_y": -2.3,
                "zoom": 0.72,
                "angle_deg": 12.5,
            },
            "actuator": {
                "zero_offset": [0.16, -0.14],
                "amplitude_scale": [1.60, 0.58],
                "polarity_sign": [-1.0, 1.0],
                "delay_steps": 1,
            },
        }
    }

    zero_act = np.zeros((action_dim,), dtype=np.float32)
    nan_act = np.full((action_dim,), np.nan, dtype=np.float32)
    inf_act = np.array([np.inf, -np.inf][:action_dim], dtype=np.float32)
    extreme_act = np.array([1e12, -1e12][:action_dim], dtype=np.float32)
    empty_act = np.empty((0,), dtype=np.float32)

    return [
        FuzzCase("all_zeros", args=(zeros_obs, [zero_act, zero_act], zero_act, valid_meta)),
        FuzzCase("all_nan_flood", args=(nan_obs, [nan_act, nan_act], nan_act, valid_meta)),
        FuzzCase("all_inf_flood", args=(inf_obs, [inf_act, inf_act], inf_act, valid_meta)),
        FuzzCase(
            "extreme_1e12",
            args=(extreme_obs, [extreme_act, extreme_act], extreme_act, valid_meta),
        ),
        FuzzCase("degenerate_empty", args=(empty_obs, [], empty_act, valid_meta)),
    ]


def run_production_gates(
    harness: Any,
    *,
    sample_obs: np.ndarray,
    sample_action_hist: Sequence[np.ndarray],
    sample_action: np.ndarray,
    sample_meta: dict[str, Any],
    latency_budget_ms: float = 25.0,
    warmup_runs: int = 3,
    timed_runs: int = 20,
) -> tuple[GateCheckResult, GateCheckResult, dict[str, float]]:
    """Run kernel ``LatencyGate`` (``G_latency``) and ``FuzzSafetyGate`` (``G_fuzz_safety``)."""

    def _harness_step(
        obs: np.ndarray,
        hist: Sequence[np.ndarray],
        act: np.ndarray,
        meta: dict[str, Any],
    ) -> dict[str, Any]:
        out_obs = harness.adapt_observation(obs, meta)
        out_hist = harness.adapt_action_history(hist, meta)
        out_act = harness.adapt_output_action(act, meta)
        return {"obs": out_obs, "action_history": out_hist, "action": out_act}

    latency_gate = LatencyGate(
        budget_ms=latency_budget_ms,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
        gate_name="G_latency",
    )
    lat_result, lat_stats = latency_gate.measure(
        _harness_step,
        sample_obs,
        list(sample_action_hist),
        sample_action,
        sample_meta,
    )

    obs_shape = (
        tuple(int(d) for d in sample_obs.shape)
        if sample_obs.ndim == 3
        else (24, 24, 3)
    )
    act_dim = max(1, int(np.asarray(sample_action).size))
    fuzz_cases = build_track3_fuzz_cases(obs_shape=obs_shape, action_dim=act_dim)
    fuzz_gate = FuzzSafetyGate(
        fuzz_cases=fuzz_cases,
        gate_name="G_fuzz_safety",
    )
    fuzz_result = fuzz_gate.evaluate(_harness_step)
    return lat_result, fuzz_result, lat_stats


@dataclass(slots=True)
class ScenarioRunStats:
    """Telemetry and routing outcomes for one (scenario, harness) rollout."""

    scenario: str
    harness_name: str
    eval_report: EvalReport
    direct_steps: int
    guarded_steps: int
    harness_repair_tickets: int
    escalation_tickets: list[EscalationTicket] = field(default_factory=list)
    mean_supply_demand_ratio: float = 0.0
    min_supply_demand_ratio: float = 0.0
    mean_raw_innovation: float = 0.0
    mean_normalized_innovation: float = 0.0
    max_normalized_innovation: float = 0.0
    mean_action_l2_error: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "harness_name": self.harness_name,
            "pass_rate": round(self.eval_report.pass_rate, 4),
            "mean_score": round(self.eval_report.mean_score, 4),
            "raw_mean_score": round(self.eval_report.raw_mean_score, 4),
            "direct_steps": int(self.direct_steps),
            "guarded_steps": int(self.guarded_steps),
            "harness_repair_tickets": int(self.harness_repair_tickets),
            "escalation_tickets_count": len(self.escalation_tickets),
            "escalation_tickets": [t.to_dict() for t in self.escalation_tickets],
            "mean_supply_demand_ratio": round(self.mean_supply_demand_ratio, 4),
            "min_supply_demand_ratio": round(self.min_supply_demand_ratio, 4),
            "mean_raw_innovation": round(self.mean_raw_innovation, 6),
            "mean_normalized_innovation": round(self.mean_normalized_innovation, 4),
            "max_normalized_innovation": round(self.max_normalized_innovation, 4),
            "mean_action_l2_error": round(self.mean_action_l2_error, 4),
        }


@dataclass(slots=True)
class Sim2RealBenchmarkSummary:
    """Complete standardized Sim-to-Real stress-test report for Track 3."""

    model_id: str
    weight_fingerprint_before: str
    weight_fingerprint_after: str
    weight_frozen_verified: bool
    calibration_profile: dict[str, Any]
    baseline_results: dict[str, ScenarioRunStats]
    harness_results: dict[str, ScenarioRunStats]
    drop_recovery_by_scenario: dict[str, float]
    interface_mean_drop_recovery_rate: float
    production_gates: dict[str, GateCheckResult]
    latency_stats_ms: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "track": "track3_sim2real_intact",
            "model_id": self.model_id,
            "weight_fingerprint_before": self.weight_fingerprint_before,
            "weight_fingerprint_after": self.weight_fingerprint_after,
            "weight_frozen_verified": self.weight_frozen_verified,
            "calibration_profile": dict(self.calibration_profile),
            "interface_mean_drop_recovery_rate": round(self.interface_mean_drop_recovery_rate, 4),
            "drop_recovery_by_scenario": {
                k: round(v, 4) for k, v in self.drop_recovery_by_scenario.items()
            },
            "production_gates": {k: g.to_dict() for k, g in self.production_gates.items()},
            "latency_stats_ms": dict(self.latency_stats_ms),
            "baseline_results": {k: v.to_dict() for k, v in self.baseline_results.items()},
            "harness_results": {k: v.to_dict() for k, v in self.harness_results.items()},
        }

    def format_summary_table(self) -> str:
        """Render a concise UTF-8 Markdown summary table of Sim-to-Real recovery & routing."""
        lines = [
            "| Scenario | Baseline Score | Harness Score | Drop Recovery | "
            "Harness k/q | Max Norm Innov | Guarded Steps | Repair Tickets | Escalation Tickets |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for sc in ("clean_id", *PERTURBATION_NAMES):
            b = self.baseline_results[sc]
            h = self.harness_results[sc]
            rec_str = (
                f"{self.drop_recovery_by_scenario[sc] * 100.0:.1f}%"
                if sc in self.drop_recovery_by_scenario
                else "-"
            )
            lines.append(
                f"| `{sc}` | {b.eval_report.mean_score:.4f} | {h.eval_report.mean_score:.4f} | "
                f"{rec_str} | {h.mean_supply_demand_ratio:.2f} | "
                f"{h.max_normalized_innovation:.2f}x | {h.guarded_steps} | "
                f"{h.harness_repair_tickets} | {len(h.escalation_tickets)} |"
            )
        lines.append("")
        lines.append(
            f"Interface-Tax Mean Sim-to-Real Drop Recovery Rate: "
            f"{self.interface_mean_drop_recovery_rate * 100.0:.1f}%"
        )
        gate_bits = [
            f"{name}={'PASS' if g.passed else 'FAIL'}"
            for name, g in self.production_gates.items()
        ]
        lines.append("Production Gates: " + ", ".join(gate_bits))
        return "\n".join(lines)


def _rollout_scenario(
    adapter: ExternalSunJEPAAdapter,
    suite: Sim2RealPerturbationSuite,
    samples: Sequence[TabletopTransitionSample],
    *,
    harness: Any,
    verifier: Sim2RealIntactVerifier,
    calibration: RouterCalibrationProfile,
    initial_fingerprint: str,
    guarded_candidates: int = 32,
    sealed_holdout_ids: Iterable[str] = (),
) -> ScenarioRunStats:
    """Roll out one scenario with a given outer harness and ``BlindDualRSIRouter``."""
    router = BlindDualRSIRouter(
        track_name="track3_sim2real_intact",
        calibration=calibration,
        sealed_holdout_ids=sealed_holdout_ids,
    )

    predictions: list[Sim2RealStepPrediction] = []
    direct_steps = 0
    guarded_steps = 0
    repair_count = 0
    escalations: list[EscalationTicket] = []
    sd_ratios: list[float] = []
    raw_innovs: list[float] = []
    norm_innovs: list[float] = []
    act_errors: list[float] = []

    current_mode = "direct"

    for sample in samples:
        meta = sample.meta
        adapted_obs = harness.adapt_observation(sample.obs, meta)
        adapted_goal = harness.adapt_observation(sample.goal_obs, meta)
        adapted_hist = harness.adapt_action_history(sample.action_history, meta)

        # Strict causal-history audit before passing action history to frozen policy.
        causal_ok = True
        try:
            validate_causal_history(
                step_idx=sample.step_idx,
                history_indices=sample.history_indices,
                target_index=sample.step_idx,
                history_action_ids=sample.history_action_ids,
                target_action_id=sample.target_action_id,
            )
        except ValueError:
            causal_ok = False

        z_t, obs_tel = adapter.encode_observation(adapted_obs)
        z_goal, _ = adapter.encode_observation(adapted_goal)
        intent_m = adapter.build_intent(z_t, z_goal)

        ctx = IntentStepContext(
            latent_z=z_t,
            intent_m=intent_m,
            action_history=adapted_hist,
            meta={
                "step_idx": sample.step_idx,
                "history_indices": list(sample.history_indices),
                "history_action_ids": list(sample.history_action_ids),
                "target_action_id": sample.target_action_id,
                "obs_telemetry": obs_tel,
            },
        )

        # If supply-demand already collapsed on current frame, route immediately to guarded.
        exec_mode = (
            "guarded"
            if (current_mode == "guarded" or obs_tel.supply_demand_ratio < 1.0)
            else "direct"
        )
        if exec_mode == "guarded":
            step_out = adapter.predict_guarded(ctx, num_candidates=guarded_candidates)
            guarded_steps += 1
        else:
            step_out = adapter.predict_direct(ctx)
            direct_steps += 1

        raw_policy_action = np.asarray(step_out.action, dtype=np.float32)
        commanded_action = np.asarray(
            harness.adapt_output_action(raw_policy_action, meta), dtype=np.float32
        )

        if sample.scenario == "actuator_history_mismatch":
            realized_action = suite.apply_actuator_command_mismatch(commanded_action)
        else:
            realized_action = np.clip(commanded_action, -1.5, 1.5).astype(np.float32)

        # Advance physical tabletop environment and compute true 1-step latent innovation.
        if sample.scenario == "physical_friction_mass_shift":
            next_state_true, _ = suite.apply_physical_friction_mass_shift(
                sample.state, realized_action
            )
        else:
            next_state_true = suite.env.nominal_step_state(sample.state, realized_action)

        next_obs_clean = suite.env.render_state(next_state_true, sample.goal_state)
        if sample.scenario == "cam_photometric_shift":
            next_obs_raw, _ = suite.apply_cam_photometric_shift(next_obs_clean)
        elif sample.scenario == "cam_extrinsic_crop_jitter":
            next_obs_raw, _ = suite.apply_cam_extrinsic_crop_jitter(next_obs_clean)
        else:
            next_obs_raw = next_obs_clean

        next_obs_adapted = harness.adapt_observation(next_obs_raw, meta)
        z_next_actual, _ = adapter.encode_observation(next_obs_adapted)
        raw_innov = compute_latent_innovation(step_out.predicted_next_latent, z_next_actual)

        step_tel = LatentTelemetry(
            k_supply=obs_tel.k_supply,
            q_demand=obs_tel.q_demand,
            latent_innovation=raw_innov,
            extra=dict(step_out.telemetry.extra),
        )
        decision = router.step(step_tel, sample_id=sample.sample_id)
        current_mode = decision.execution_mode

        if decision.harness_ticket is not None:
            repair_count += 1
        if decision.escalation_ticket is not None:
            escalations.append(decision.escalation_ticket)

        frozen_ok = adapter.verify_frozen(initial_fingerprint)
        act_err = float(
            np.linalg.norm(
                realized_action.astype(np.float64) - sample.oracle_action.astype(np.float64)
            )
        )

        sd_ratios.append(float(obs_tel.supply_demand_ratio))
        raw_innovs.append(float(raw_innov))
        norm_innovs.append(float(decision.normalized_innovation))
        act_errors.append(act_err)

        predictions.append(
            Sim2RealStepPrediction(
                sample_id=sample.sample_id,
                scenario=sample.scenario,
                step_idx=sample.step_idx,
                raw_policy_action=raw_policy_action,
                commanded_action=commanded_action,
                realized_physical_action=realized_action,
                execution_mode=exec_mode,
                candidate_count=step_out.candidate_count,
                latency_ms=step_out.latency_ms,
                k_supply=obs_tel.k_supply,
                q_demand=obs_tel.q_demand,
                supply_demand_ratio=obs_tel.supply_demand_ratio,
                raw_innovation=raw_innov,
                normalized_innovation=decision.normalized_innovation,
                harness_repair_triggered=decision.harness_ticket is not None,
                escalation_triggered=decision.escalation_ticket is not None,
                causal_audit_passed=causal_ok,
                weight_frozen_ok=frozen_ok,
            )
        )

    report = verifier.evaluate_batch(
        split_name=f"{samples[0].scenario}:{getattr(harness, 'name', 'harness')}"
        if samples
        else "empty",
        samples=samples,
        predictions=predictions,
        sample_ids=[s.sample_id for s in samples],
    )
    return ScenarioRunStats(
        scenario=samples[0].scenario if samples else "empty",
        harness_name=str(getattr(harness, "name", "harness")),
        eval_report=report,
        direct_steps=direct_steps,
        guarded_steps=guarded_steps,
        harness_repair_tickets=repair_count,
        escalation_tickets=escalations,
        mean_supply_demand_ratio=float(np.mean(sd_ratios)) if sd_ratios else 0.0,
        min_supply_demand_ratio=float(np.min(sd_ratios)) if sd_ratios else 0.0,
        mean_raw_innovation=float(np.mean(raw_innovs)) if raw_innovs else 0.0,
        mean_normalized_innovation=float(np.mean(norm_innovs)) if norm_innovs else 0.0,
        max_normalized_innovation=float(np.max(norm_innovs)) if norm_innovs else 0.0,
        mean_action_l2_error=float(np.mean(act_errors)) if act_errors else 0.0,
    )


def _calibrate_id_innovation_profile(
    adapter: ExternalSunJEPAAdapter,
    suite: Sim2RealPerturbationSuite,
    id_samples: Sequence[TabletopTransitionSample],
) -> RouterCalibrationProfile:
    """Calibrate ``RouterCalibrationProfile`` strictly on read-only clean ID innovations."""
    innovations: list[float] = []
    for sample in id_samples:
        z_t, obs_tel = adapter.encode_observation(sample.obs)
        z_goal, _ = adapter.encode_observation(sample.goal_obs)
        intent_m = adapter.build_intent(z_t, z_goal)
        ctx = IntentStepContext(
            latent_z=z_t,
            intent_m=intent_m,
            action_history=sample.action_history,
            meta={
                "step_idx": sample.step_idx,
                "history_indices": list(sample.history_indices),
                "history_action_ids": list(sample.history_action_ids),
                "target_action_id": sample.target_action_id,
                "obs_telemetry": obs_tel,
            },
        )
        out = adapter.predict_direct(ctx)
        next_state = suite.env.nominal_step_state(sample.state, out.action)
        next_obs = suite.env.render_state(next_state, sample.goal_state)
        z_next_actual, _ = adapter.encode_observation(next_obs)
        innovations.append(compute_latent_innovation(out.predicted_next_latent, z_next_actual))

    return RouterCalibrationProfile.from_id_innovations(
        innovations,
        supply_demand_min_ratio=1.0,
        guarded_fallback_multiplier=1.8,
        innovation_alert_multiplier=2.2,
        escalation_persistence_steps=3,
    )


def evaluate_sim2real_suite(
    adapter: ExternalSunJEPAAdapter,
    suite: Sim2RealPerturbationSuite,
    *,
    baseline_harness: Any | None = None,
    reference_harness: Any | None = None,
    num_steps: int = 10,
    latency_budget_ms: float = 25.0,
    guarded_candidates: int = 24,
    id_zero_regression_tol: float = 0.01,
    sealed_holdout_ids: Iterable[str] = (),
) -> Sim2RealBenchmarkSummary:
    """Run the full Track 3 Sim-to-Real stress test, hard gates, and Dual-RSI triage."""
    base_h = baseline_harness if baseline_harness is not None else IdentitySim2RealHarness()
    ref_h = reference_harness if reference_harness is not None else ReferenceSim2RealHarness()
    verifier = Sim2RealIntactVerifier()

    fp_before = adapter.weight_fingerprint()

    scenarios: dict[str, list[TabletopTransitionSample]] = {
        "clean_id": suite.generate_scenario_episode(
            "clean_id", num_steps=num_steps, episode_seed=suite.seed
        )
    }
    for idx, name in enumerate(PERTURBATION_NAMES, start=1):
        scenarios[name] = suite.generate_scenario_episode(
            name, num_steps=num_steps, episode_seed=suite.seed + idx * 17
        )

    calibration = _calibrate_id_innovation_profile(adapter, suite, scenarios["clean_id"])

    baseline_results: dict[str, ScenarioRunStats] = {}
    harness_results: dict[str, ScenarioRunStats] = {}

    for sc_name, sc_samples in scenarios.items():
        baseline_results[sc_name] = _rollout_scenario(
            adapter,
            suite,
            sc_samples,
            harness=base_h,
            verifier=verifier,
            calibration=calibration,
            initial_fingerprint=fp_before,
            guarded_candidates=guarded_candidates,
            sealed_holdout_ids=sealed_holdout_ids,
        )
        harness_results[sc_name] = _rollout_scenario(
            adapter,
            suite,
            sc_samples,
            harness=ref_h,
            verifier=verifier,
            calibration=calibration,
            initial_fingerprint=fp_before,
            guarded_candidates=guarded_candidates,
            sealed_holdout_ids=sealed_holdout_ids,
        )

    # Production hard gates on the reference outer harness.
    probe_sample = scenarios["cam_extrinsic_crop_jitter"][0]
    lat_gate, fuzz_gate, lat_stats = run_production_gates(
        ref_h,
        sample_obs=probe_sample.obs,
        sample_action_hist=probe_sample.action_history,
        sample_action=probe_sample.oracle_action,
        sample_meta=probe_sample.meta,
        latency_budget_ms=latency_budget_ms,
    )

    id_base_score = baseline_results["clean_id"].eval_report.mean_score
    id_ref_score = harness_results["clean_id"].eval_report.mean_score
    id_reg_passed = bool(id_ref_score >= id_base_score - float(id_zero_regression_tol))
    id_zero_reg_gate = GateCheckResult(
        name="G_id_zero_regression",
        passed=id_reg_passed,
        value=round(id_ref_score, 4),
        threshold=round(id_base_score - float(id_zero_regression_tol), 4),
        detail=(
            f"ID score baseline={id_base_score:.4f}, harness={id_ref_score:.4f} "
            f"(tol={id_zero_regression_tol:.3f})"
        ),
    )

    fp_after = adapter.weight_fingerprint()
    frozen_ok = adapter.verify_frozen(fp_before)
    weight_gate = GateCheckResult(
        name="G_weight_frozen",
        passed=frozen_ok,
        value=1.0 if frozen_ok else 0.0,
        threshold=1.0,
        detail=f"SHA-256 unchanged: {fp_after[:16]}...",
    )

    drop_recovery: dict[str, float] = {}
    for sc_name in PERTURBATION_NAMES:
        drop_recovery[sc_name] = compute_drop_recovery_rate(
            id_base_score,
            baseline_results[sc_name].eval_report.mean_score,
            harness_results[sc_name].eval_report.mean_score,
        )
    interface_mean_recovery = float(
        np.mean([drop_recovery[sc] for sc in INTERFACE_TAX_PERTURBATIONS])
    )

    return Sim2RealBenchmarkSummary(
        model_id=adapter.model_id,
        weight_fingerprint_before=fp_before,
        weight_fingerprint_after=fp_after,
        weight_frozen_verified=frozen_ok,
        calibration_profile=calibration.to_dict(),
        baseline_results=baseline_results,
        harness_results=harness_results,
        drop_recovery_by_scenario=drop_recovery,
        interface_mean_drop_recovery_rate=interface_mean_recovery,
        production_gates={
            "G_weight_frozen": weight_gate,
            "G_id_zero_regression": id_zero_reg_gate,
            "G_latency": lat_gate,
            "G_fuzz_safety": fuzz_gate,
        },
        latency_stats_ms=lat_stats,
    )
