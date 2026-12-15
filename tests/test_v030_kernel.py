# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Zero-API unit tests for v0.3.0-kernel domain-agnostic protocols, router, and gates."""

from __future__ import annotations

import ast
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phys_harness import (
    BlindDualRSIRouter,
    EscalationTicket,
    EvolvableSlowLoopExecutor,
    FrozenModelAdapter,
    FuzzSafetyGate,
    HarnessAuditor,
    IntentPolicyAdapter,
    IntentStepContext,
    LatencyGate,
    LatentTelemetry,
    PolicyStepOutput,
    RouterCalibrationProfile,
    SlowLoopRecipe,
    WeightGateDecision,
    validate_causal_history,
)


class _ToyIntentAdapter(IntentPolicyAdapter):
    """Domain-agnostic synthetic numpy-only IntentPolicyAdapter (zero track coupling)."""

    def __init__(self, gain: float = 0.5) -> None:
        self._weights = np.array([gain, -0.25, 0.75, 1.0], dtype=np.float64)
        self._frozen = True

    @property
    def model_id(self) -> str:
        return "toy-domain-agnostic-jepa-v1"

    def weight_fingerprint(self) -> str:
        return self.sha256_from_chunks([self._weights.tobytes()])

    def encode_observation(
        self,
        raw_obs: Any,
        meta: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, LatentTelemetry]:
        del meta
        z = np.asarray(raw_obs, dtype=np.float64).reshape(-1)
        tel = LatentTelemetry(k_supply=6.0, q_demand=4.0, latent_innovation=0.1)
        return z, tel

    def build_intent(
        self,
        current_latent: Any,
        goal_spec: Any,
        meta: dict[str, Any] | None = None,
    ) -> np.ndarray:
        del meta
        return np.asarray(goal_spec, dtype=np.float64) - np.asarray(
            current_latent, dtype=np.float64
        )

    def predict_next_latent(self, latent_z: Any, action: Any) -> np.ndarray:
        z = np.asarray(latent_z, dtype=np.float64)
        a = np.asarray(action, dtype=np.float64)
        return z + self._weights[0] * a

    def predict_direct(self, ctx: IntentStepContext) -> PolicyStepOutput:
        t0 = time.perf_counter()
        action = np.asarray(ctx.intent_m, dtype=np.float64) / max(self._weights[0], 1e-6)
        z_next = self.predict_next_latent(ctx.latent_z, action)
        tel = LatentTelemetry(k_supply=6.0, q_demand=4.0, latent_innovation=0.05)
        return PolicyStepOutput(
            action=action,
            mode="direct",
            predicted_next_latent=z_next,
            telemetry=tel,
            candidate_count=1,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def predict_guarded(
        self,
        ctx: IntentStepContext,
        num_candidates: int = 64,
    ) -> PolicyStepOutput:
        t0 = time.perf_counter()
        z = np.asarray(ctx.latent_z, dtype=np.float64)
        target_z = z + np.asarray(ctx.intent_m, dtype=np.float64)
        base_action = np.asarray(ctx.intent_m, dtype=np.float64) / max(self._weights[0], 1e-6)
        rng = np.random.default_rng(7)
        candidates = [base_action] + [
            base_action + rng.normal(0.0, 0.2, size=base_action.shape)
            for _ in range(max(0, num_candidates - 1))
        ]
        best_action = min(
            candidates,
            key=lambda a: float(np.sum((self.predict_next_latent(z, a) - target_z) ** 2)),
        )
        z_next = self.predict_next_latent(z, best_action)
        tel = LatentTelemetry(k_supply=6.0, q_demand=4.0, latent_innovation=0.02)
        return PolicyStepOutput(
            action=best_action,
            mode="guarded",
            predicted_next_latent=z_next,
            telemetry=tel,
            candidate_count=len(candidates),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


def test_intent_adapter_contract_and_causal_history_validation() -> None:
    adapter = _ToyIntentAdapter(gain=0.5)
    fp = adapter.weight_fingerprint()
    assert len(fp) == 64 and adapter.verify_frozen(fp)

    z, tel = adapter.encode_observation([1.0, 2.0, 3.0])
    intent = adapter.build_intent(z, [2.0, 4.0, 6.0])
    ctx = IntentStepContext(
        latent_z=z,
        intent_m=intent,
        action_history=[np.array([0.1, 0.1, 0.1]), np.array([0.2, 0.2, 0.2])],
        meta={"sensor": "synthetic"},
    )
    assert ctx.to_dict()["action_history_len"] == 2
    assert tel.supply_demand_ratio == pytest.approx(1.5)

    out_direct = adapter.predict(ctx, mode="direct")
    assert out_direct.mode == "direct"
    assert out_direct.candidate_count == 1
    assert np.allclose(out_direct.predicted_next_latent, [2.0, 4.0, 6.0])
    assert out_direct.to_dict()["mode"] == "direct"

    out_guarded = adapter.predict(ctx, mode="guarded", num_candidates=16)
    assert out_guarded.mode == "guarded"
    assert out_guarded.candidate_count == 16
    assert np.allclose(out_guarded.predicted_next_latent, [2.0, 4.0, 6.0])
    assert adapter.verify_frozen(fp)

    # Valid causal histories pass cleanly.
    validate_causal_history(step_idx=0, history_indices=[])
    validate_causal_history(
        step_idx=4,
        history_indices=[1, 2, 3],
        target_index=4,
        history_action_ids=["a1", "a2", "a3"],
        target_action_id="a4",
    )

    # Current-step or future-step index leakage rejected.
    with pytest.raises(ValueError, match="not strictly earlier"):
        validate_causal_history(step_idx=3, history_indices=[1, 2, 3])
    with pytest.raises(ValueError, match="not strictly earlier"):
        validate_causal_history(step_idx=3, history_indices=[1, 5])

    # Duplicate or non-monotonic history indices rejected.
    with pytest.raises(ValueError, match="duplicate history index"):
        validate_causal_history(step_idx=4, history_indices=[1, 2, 2])
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_causal_history(step_idx=4, history_indices=[2, 1])

    # Explicit target action injection rejected.
    with pytest.raises(ValueError, match="target action ID"):
        validate_causal_history(
            step_idx=4,
            history_indices=[1, 2, 3],
            history_action_ids=["a1", "a4", "a3"],
            target_action_id="a4",
        )


def test_blind_dual_rsi_router_scale_invariance_triage_and_bayesian_switching() -> None:
    # 1. Scale invariance across 7 orders of magnitude of innovation units.
    for scale in (1e-4, 1e3):
        id_stream = [scale * (0.2 + 0.04 * i) for i in range(21)]
        profile = RouterCalibrationProfile.from_id_innovations(
            id_stream,
            supply_demand_min_ratio=1.0,
            guarded_fallback_multiplier=1.5,
            innovation_alert_multiplier=2.0,
            escalation_persistence_steps=3,
        )
        router = BlindDualRSIRouter(
            track_name="toy_track",
            calibration=profile,
            sealed_holdout_ids=["sealed_ho_001"],
        )

        # Sealed hold-out sample ID must be rejected immediately.
        with pytest.raises(ValueError, match="Zero-leakage violation"):
            router.step(
                LatentTelemetry(k_supply=6.0, q_demand=4.0, latent_innovation=0.5 * scale),
                sample_id="sealed_ho_001",
            )

        p95 = profile.id_innovation_p95

        # Level 1: Supply-demand collapse (k/q < 1.0) -> HarnessRepairTicket, NO EscalationTicket.
        d_collapse = router.step(
            LatentTelemetry(k_supply=2.0, q_demand=4.0, latent_innovation=5.0 * p95),
            sample_id="p2_obs_01",
        )
        assert d_collapse.execution_mode == "guarded"
        assert d_collapse.harness_ticket is not None
        assert d_collapse.escalation_ticket is None
        assert d_collapse.harness_ticket.affected_sample_ids == ["p2_obs_01"]

        # Nominal healthy step -> direct mode, zero tickets.
        d_nom = router.step(
            LatentTelemetry(k_supply=6.0, q_demand=4.0, latent_innovation=0.8 * p95),
            sample_id="p2_nom_01",
        )
        assert d_nom.execution_mode == "direct"
        assert d_nom.harness_ticket is None
        assert d_nom.escalation_ticket is None

        # Level 2 & 3: Healthy k/q + persistent high innovation -> guarded immediately,
        # EscalationTicket issued strictly on step 3.
        d1 = router.step(
            LatentTelemetry(k_supply=6.0, q_demand=4.0, latent_innovation=2.5 * p95),
            sample_id="p2_dyn_01",
        )
        assert d1.execution_mode == "guarded"
        assert d1.escalation_ticket is None

        d2 = router.step(
            LatentTelemetry(k_supply=6.0, q_demand=4.0, latent_innovation=2.6 * p95),
            sample_id="p2_dyn_02",
        )
        assert d2.execution_mode == "guarded"
        assert d2.escalation_ticket is None

        d3 = router.step(
            LatentTelemetry(k_supply=6.0, q_demand=4.0, latent_innovation=2.7 * p95),
            sample_id="p2_dyn_03",
        )
        assert d3.execution_mode == "guarded"
        assert d3.harness_ticket is None
        assert d3.escalation_ticket is not None
        assert d3.escalation_ticket.cleaned_ood_sample_ids == [
            "p2_dyn_01",
            "p2_dyn_02",
            "p2_dyn_03",
        ]

    # 2. Blind multi-branch Bayesian hypothesis convergence (zero explicit regime labels).
    bayes_profile = RouterCalibrationProfile(
        id_innovation_p95=1.0,
        bayes_sigma=0.8,
        bayes_weight_floor=1e-3,
    )
    bayes_router = BlindDualRSIRouter(
        track_name="blind_regime_track",
        calibration=bayes_profile,
        branch_names=("nominal", "slippery", "wind_gust"),
    )
    healthy_tel = LatentTelemetry(k_supply=5.0, q_demand=4.0, latent_innovation=0.5)

    for _ in range(3):
        dec = bayes_router.step(
            healthy_tel,
            branch_innovations={"nominal": 4.2, "slippery": 0.25, "wind_gust": 3.8},
        )
    assert dec.active_branch_weights["slippery"] > 0.90
    assert abs(sum(dec.active_branch_weights.values()) - 1.0) < 1e-9

    # Blind online regime switch from 'slippery' -> 'wind_gust' without external labels.
    for _ in range(4):
        dec_sw = bayes_router.step(
            healthy_tel,
            branch_innovations={"nominal": 4.5, "slippery": 4.8, "wind_gust": 0.20},
        )
    assert dec_sw.active_branch_weights["wind_gust"] > 0.90


class _ToyEvolvableAdapter(FrozenModelAdapter):
    """Minimal stateful adapter for testing EvolvableSlowLoopExecutor JEPA RSI loops."""

    def __init__(self) -> None:
        self.id_param = np.array([1.0, 1.0], dtype=np.float64)
        self.ood_branch = np.array([0.0, 0.0], dtype=np.float64)
        self.frozen = True

    @property
    def model_id(self) -> str:
        return "toy-evolvable-v1"

    def predict(self, inputs: Any, **kwargs: Any) -> np.ndarray:
        del kwargs
        return np.asarray(inputs, dtype=np.float64) * self.id_param + self.ood_branch

    def weight_fingerprint(self) -> str:
        return self.sha256_from_chunks([self.id_param.tobytes(), self.ood_branch.tobytes()])


class _ToyEvolvableExecutor(EvolvableSlowLoopExecutor):
    def snapshot_adapter(self, adapter: FrozenModelAdapter) -> dict[str, Any]:
        assert isinstance(adapter, _ToyEvolvableAdapter)
        return {
            "id_param": adapter.id_param.copy(),
            "ood_branch": adapter.ood_branch.copy(),
            "frozen": adapter.frozen,
        }

    def restore_adapter(self, adapter: FrozenModelAdapter, snapshot: Any) -> None:
        assert isinstance(adapter, _ToyEvolvableAdapter)
        adapter.id_param = snapshot["id_param"].copy()
        adapter.ood_branch = snapshot["ood_branch"].copy()
        adapter.frozen = bool(snapshot["frozen"])

    def freeze_adapter(self, adapter: FrozenModelAdapter) -> str:
        assert isinstance(adapter, _ToyEvolvableAdapter)
        adapter.frozen = True
        return adapter.weight_fingerprint()

    def measure_baseline_metrics(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        context: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del ticket, strategy_name, context
        assert isinstance(adapter, _ToyEvolvableAdapter)
        id_err = float(np.mean((adapter.id_param - 1.0) ** 2))
        ood_err = float(np.mean((adapter.ood_branch - 0.5) ** 2))
        return {"id_mse": id_err}, {"ood_mse": ood_err}

    def apply_weight_update(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        validated_ood_ids: list[str],
        context: dict[str, Any],
    ) -> dict[str, int]:
        del ticket
        assert isinstance(adapter, _ToyEvolvableAdapter)
        adapter.frozen = False
        hp = context.get("hyperparams", {})
        if strategy_name == "aggressive_uncontrolled":
            # Corrupts ID parameters -> must be caught by WeightGate and rolled back.
            adapter.id_param = np.array([0.2, 0.2], dtype=np.float64)
            adapter.ood_branch = np.array([0.45, 0.45], dtype=np.float64)
            return {
                "pool2_sample_count": len(validated_ood_ids),
                "pool0_replay_count": 0,
                "train_steps": 50,
            }
        if strategy_name == "controlled_modular":
            # Preserves ID parameters bit-exact while updating modular OOD branch.
            step_val = float(hp.get("target_shift", 0.5))
            adapter.ood_branch = np.array([step_val, step_val], dtype=np.float64)
            return {
                "pool2_sample_count": len(validated_ood_ids),
                "pool0_replay_count": 64,
                "train_steps": 80,
            }
        raise ValueError(f"Unknown strategy {strategy_name}")

    def evaluate_weight_gate(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        baseline_id_metrics: dict[str, Any],
        baseline_ood_metrics: dict[str, Any],
        context: dict[str, Any],
    ) -> WeightGateDecision:
        del ticket, strategy_name, baseline_ood_metrics, context
        assert isinstance(adapter, _ToyEvolvableAdapter)
        id_err = float(np.mean((adapter.id_param - 1.0) ** 2))
        ood_err = float(np.mean((adapter.ood_branch - 0.5) ** 2))
        if id_err > float(baseline_id_metrics["id_mse"]) + 1e-6:
            return WeightGateDecision(
                accepted=False,
                reason=f"G3_id_zero_regression failed: id_mse={id_err:.4f}",
                id_metrics={"id_mse": id_err},
                ood_metrics={"ood_mse": ood_err},
            )
        if ood_err > 0.01:
            return WeightGateDecision(
                accepted=False,
                reason=f"OOD error still high: {ood_err:.4f}",
                id_metrics={"id_mse": id_err},
                ood_metrics={"ood_mse": ood_err},
            )
        return WeightGateDecision(
            accepted=True,
            reason="WeightGate passed with zero ID regression.",
            id_metrics={"id_mse": id_err},
            ood_metrics={"ood_mse": ood_err},
        )


def test_evolvable_slow_loop_executor_recipe_evolution_and_ast_guard(tmp_path: Path) -> None:
    adapter = _ToyEvolvableAdapter()
    sha_v1 = adapter.weight_fingerprint()

    bad_mod = tmp_path / "evil_adapter.py"
    bad_mod.write_text("import os\ndef adapt(x): return x\n", encoding="utf-8")

    safe_mod = tmp_path / "safe_adapter.py"
    safe_mod.write_text(
        "import numpy as np\ndef adapt(x): return np.asarray(x)\n",
        encoding="utf-8",
    )

    executor = _ToyEvolvableExecutor(auditor=HarnessAuditor())
    ticket = EscalationTicket(
        track_name="toy_track",
        cycle=3,
        reason="Persistent innovation",
        saturation_rounds=3,
        diagnostics_summary={"normalized_innovation": 2.8},
        cleaned_ood_sample_ids=["p2_001", "p2_002", "p2_003"],
        recommended_action="Run JEPA RSI recipe search",
    )

    recipes = [
        SlowLoopRecipe(
            recipe_id="r1_aggressive",
            strategy_name="aggressive_uncontrolled",
            description="No replay; provokes ID forgetting.",
        ),
        SlowLoopRecipe(
            recipe_id="r2_unsafe_ast",
            strategy_name="controlled_modular",
            adapter_module_path=bad_mod,
            description="Contains forbidden import os.",
        ),
        SlowLoopRecipe(
            recipe_id="r3_controlled",
            strategy_name="controlled_modular",
            hyperparams={"target_shift": 0.5},
            adapter_module_path=safe_mod,
            description="Controlled modular update with Pool-0 replay.",
        ),
    ]

    records = executor.evolve_until_accepted(
        adapter,
        ticket,
        recipes=recipes,
        forbidden_holdout_ids=["sealed_ho_01"],
    )
    assert len(records) == 3

    # Recipe 1 rejected by WeightGate and atomically rolled back to sha_v1.
    assert records[0].accepted is False
    assert "G3_id_zero_regression" in records[0].rejection_reason
    assert records[0].final_active_sha256 == sha_v1

    # Recipe 2 rejected at AST audit before touching any weights.
    assert records[1].accepted is False
    assert "Recipe AST audit failed" in records[1].rejection_reason
    assert records[1].final_active_sha256 == sha_v1

    # Recipe 3 promoted & refrozen into sha_v2 != sha_v1.
    assert records[2].accepted is True
    sha_v2 = records[2].final_active_sha256
    assert sha_v2 != sha_v1
    assert adapter.weight_fingerprint() == sha_v2
    assert adapter.frozen is True


def test_production_latency_and_fuzz_safety_gates() -> None:
    # 1. LatencyGate: fast function passes, slow function rejected.
    def fast_fn(arr: np.ndarray) -> np.ndarray:
        return arr * 2.0

    def slow_fn(arr: np.ndarray) -> np.ndarray:
        time.sleep(0.012)
        return arr

    lat_gate = LatencyGate(budget_ms=5.0, warmup_runs=1, timed_runs=5)
    sample = np.ones((4, 8), dtype=np.float32)

    fast_res, fast_stats = lat_gate.measure(fast_fn, sample)
    assert fast_res.passed is True
    assert fast_res.name == "G_latency"
    assert fast_stats["p95_ms"] <= 5.0

    slow_res, slow_stats = lat_gate.measure(slow_fn, sample)
    assert slow_res.passed is False
    assert slow_stats["p95_ms"] > 5.0

    # 2. FuzzSafetyGate: fragile functions rejected with minimal repro, sanitized passes.
    fuzz_gate = FuzzSafetyGate(default_shape=(4, 8))

    def fragile_div_by_zero(x: np.ndarray) -> np.ndarray:
        # Crashes on empty batch or returns NaN on all-zeros / NaN flood.
        denom = float(np.max(np.abs(x)))
        with np.errstate(divide="ignore", invalid="ignore"):
            return x / denom

    fragile_res = fuzz_gate.evaluate(fragile_div_by_zero)
    assert fragile_res.passed is False
    assert fragile_res.name == "G_fuzz_safety"
    assert "[all_zeros]" in fragile_res.detail
    assert "[degenerate_empty]" in fragile_res.detail

    def safe_sanitized_fn(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.size == 0:
            return arr.copy()
        cleaned = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(cleaned, -1.0, 1.0)

    safe_res = fuzz_gate.evaluate(safe_sanitized_fn)
    assert safe_res.passed is True
    assert safe_res.value == safe_res.threshold


def test_phys_harness_kernel_domain_agnostic_dependency_purity() -> None:
    """AST audit guaranteeing phys_harness/ imports zero domain- or track-specific libraries."""
    repo_root = Path(__file__).resolve().parents[1]
    kernel_dir = repo_root / "phys_harness"
    forbidden_domain_roots = {
        "cv2",
        "nuscenes",
        "gym",
        "gymnasium",
        "mujoco",
        "carla",
        "isaac",
        "rospy",
        "rclpy",
        "torch",
        "torchvision",
        "scipy",
        "matplotlib",
        "PIL",
    }

    py_files = sorted(kernel_dir.rglob("*.py"))
    assert len(py_files) >= 10
    violations: list[str] = []

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in forbidden_domain_roots:
                        violations.append(f"{py_file.name}:{node.lineno} imports '{alias.name}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in forbidden_domain_roots:
                    violations.append(f"{py_file.name}:{node.lineno} imports from '{node.module}'")

    assert violations == [], f"Domain-coupling imports found in phys_harness/: {violations}"
