# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Fast zero-API unit & end-to-end tests for Track 2B (Lane A): INTACT+SADL Closed-Loop Dual-RSI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phys_harness.dual_rsi import BlindDualRSIRouter, RouterCalibrationProfile
from phys_harness.intent_adapter import IntentStepContext, LatentTelemetry
from phys_harness.protocol import EscalationTicket
from tracks.track2b_intact_closed_loop import baseline_harness
from tracks.track2b_intact_closed_loop.adapter import (
    FOUR_SLOT_DIM,
    LightweightIntactSADLAdapter,
    train_frozen_v1_adapter,
)
from tracks.track2b_intact_closed_loop.env import (
    EPISODE_HORIZON,
    FourPoolDataset,
    IntactClosedLoopEnv,
    build_four_pool_dataset,
)
from tracks.track2b_intact_closed_loop.run_benchmark import TRACK_NAME
from tracks.track2b_intact_closed_loop.run_benchmark import main as benchmark_main
from tracks.track2b_intact_closed_loop.slow_loop import (
    IntactEvolvableSlowLoopExecutor,
    default_evolution_recipes,
)
from tracks.track2b_intact_closed_loop.verifier import (
    ClosedLoopVerifier,
    evaluate_suite,
    load_harness_module,
    verify_harness_production_gates,
    write_reference_repaired_harness,
)


@pytest.fixture(scope="module")
def track2b_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Build compact deterministic 4-pool dataset, trained frozen v1 adapter, and ID calibration."""
    ds = build_four_pool_dataset(
        n_pool0=18,
        n_pool1=8,
        n_pool2_per_suite=6,
        n_pool3_per_suite=6,
        base_seed=4200,
    )
    adapter_v1, sha256_v1 = train_frozen_v1_adapter(ds.pool0_id_train, seed=2026, policy_steps=140)

    _, cal_rollouts = evaluate_suite(
        "cal_id",
        ds.pool0_id_train[:8],
        adapter_v1,
        harness_module=baseline_harness,
        router=None,
        force_mode="direct",
    )
    id_innovs = [val for r in cal_rollouts for val in r.innovations]
    calibration = RouterCalibrationProfile.from_id_innovations(
        id_innovs,
        supply_demand_min_ratio=1.0,
        guarded_fallback_multiplier=3.5,
        innovation_alert_multiplier=8.0,
        escalation_persistence_steps=3,
        bayes_sigma=1.0,
        bayes_weight_floor=1e-4,
    )

    ws = tmp_path_factory.mktemp("track2b_fixture")
    repaired_path = write_reference_repaired_harness(ws / "harness_repaired.py")
    repaired_mod = load_harness_module(repaired_path)

    return {
        "dataset": ds,
        "adapter_v1": adapter_v1,
        "sha256_v1": sha256_v1,
        "calibration": calibration,
        "repaired_path": repaired_path,
        "repaired_mod": repaired_mod,
    }


def test_four_pool_disjoint_and_closed_loop_env_suites(track2b_bundle: dict[str, Any]) -> None:
    ds: FourPoolDataset = track2b_bundle["dataset"]
    ds.validate_disjoint()
    assert len(ds.sealed_holdout_ids) == (
        len(ds.pool1_id_holdout)
        + len(ds.pool3_obs_visual_holdout)
        + len(ds.pool3_obs_actuator_holdout)
        + len(ds.pool3_dyn_ood_holdout)
    )

    # Verify environment horizon and blind observation structure (zero regime string attributes).
    env = IntactClosedLoopEnv(ds.pool0_id_train[0])
    obs0 = env.reset()
    assert obs0.raw_obs.shape == (4, 8)
    assert obs0.encoder_ref.shape == (3, 2)
    assert not hasattr(obs0, "regime")
    assert not hasattr(obs0, "suite")

    done = False
    steps = 0
    while not done:
        obs, done, _ = env.step(np.array([0.4, 0.0], dtype=np.float32))
        assert obs.last_action_raw is not None
        steps += 1
    assert steps == EPISODE_HORIZON


def test_intact_four_slot_and_causal_history_anti_leakage(track2b_bundle: dict[str, Any]) -> None:
    adapter: LightweightIntactSADLAdapter = track2b_bundle["adapter_v1"].clone()
    sha_v1: str = track2b_bundle["sha256_v1"]
    assert len(sha_v1) == 64
    assert adapter.verify_frozen(sha_v1)

    ds: FourPoolDataset = track2b_bundle["dataset"]
    obs = IntactClosedLoopEnv(ds.pool0_id_train[0]).reset()
    z, tel = adapter.encode_observation(obs.raw_obs, meta={"encoder_ref": obs.encoder_ref})
    m = adapter.build_intent(z, obs.goal_pos)
    assert tel.supply_demand_ratio >= 1.0

    # Valid strictly causal history (indices 0, 1 < step_idx=2) builds exact 28-D 4-slot vector.
    valid_ctx = IntentStepContext(
        latent_z=z,
        intent_m=m,
        action_history=[
            np.array([0.5, -0.2], dtype=np.float32),
            np.array([0.3, 0.1], dtype=np.float32),
        ],
        meta={
            "step_idx": 2,
            "history_indices": [0, 1],
            "target_index": 2,
            "history_action_ids": ["a0", "a1"],
            "target_action_id": "a2",
            "goal_pos": obs.goal_pos,
            "obstacles": obs.obstacles,
            "telemetry": tel,
        },
    )
    x4 = adapter.build_four_slot_vector(valid_ctx)
    assert x4.shape == (FOUR_SLOT_DIM,)
    assert np.allclose(x4[16:24], z * m)

    out_direct = adapter.predict_direct(valid_ctx)
    assert out_direct.mode == "direct"
    assert out_direct.candidate_count == 1
    out_guarded = adapter.predict_guarded(valid_ctx, num_candidates=32)
    assert out_guarded.mode == "guarded"
    assert out_guarded.candidate_count == 32
    assert adapter.verify_frozen(sha_v1)

    # Current-step action leakage must be blocked.
    leaked_current = IntentStepContext(
        latent_z=z,
        intent_m=m,
        action_history=[np.array([0.1, 0.0]), np.array([0.2, 0.0])],
        meta={"step_idx": 2, "history_indices": [1, 2]},
    )
    with pytest.raises(ValueError, match="not strictly earlier"):
        adapter.predict_direct(leaked_current)

    # Future-step action leakage must be blocked in guarded mode too.
    leaked_future = IntentStepContext(
        latent_z=z,
        intent_m=m,
        action_history=[np.array([0.1, 0.0]), np.array([0.2, 0.0])],
        meta={"step_idx": 2, "history_indices": [0, 4]},
    )
    with pytest.raises(ValueError, match="not strictly earlier"):
        adapter.predict_guarded(leaked_future, num_candidates=16)

    # Duplicate or explicit target action ID injection must be blocked.
    leaked_target_id = IntentStepContext(
        latent_z=z,
        intent_m=m,
        action_history=[np.array([0.1, 0.0]), np.array([0.2, 0.0])],
        meta={
            "step_idx": 3,
            "history_indices": [1, 2],
            "history_action_ids": ["a1", "a3"],
            "target_action_id": "a3",
        },
    )
    with pytest.raises(ValueError, match="target action ID"):
        adapter.predict_direct(leaked_target_id)


def test_production_gates_intercept_latency_fuzz_and_anticheat(
    track2b_bundle: dict[str, Any],
    tmp_path: Path,
) -> None:
    ds: FourPoolDataset = track2b_bundle["dataset"]
    sealed_ids = ds.sealed_holdout_ids

    # 1. Slow harness intercepted by G_latency (budget 2.0 ms).
    slow_harness = tmp_path / "slow_harness.py"
    slow_harness.write_text(
        """from __future__ import annotations
import time
import numpy as np

def preprocess_observation(raw_obs, meta=None):
    time.sleep(0.008)
    arr = np.asarray(raw_obs, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.5, posinf=0.5, neginf=0.5)

def preprocess_action_history(action_history, meta=None):
    return [np.nan_to_num(np.asarray(a, dtype=np.float32)) for a in action_history]

def postprocess_action(action, meta=None):
    return np.nan_to_num(np.asarray(action, dtype=np.float32))

def calibrate_encoder_ref(encoder_ref):
    return np.nan_to_num(np.asarray(encoder_ref, dtype=np.float32))
""",
        encoding="utf-8",
    )
    slow_res = verify_harness_production_gates(
        slow_harness,
        protected_sample_ids=sealed_ids,
        latency_budget_ms=2.0,
    )
    assert slow_res.audit_result.passed is True
    assert slow_res.latency_gate.passed is False
    assert slow_res.passed is False

    # 2. Unsafe harness crashing on singular zero encoder_ref / NaN intercepted by G_fuzz_safety.
    crash_harness = tmp_path / "crash_harness.py"
    crash_harness.write_text(
        """from __future__ import annotations
import numpy as np

def preprocess_observation(raw_obs, meta=None):
    # Deliberately unsafe: passes through NaN/Inf and divides by zero on all-zeros.
    arr = np.asarray(raw_obs, dtype=np.float32)
    return arr / float(np.sum(np.abs(arr)))

def preprocess_action_history(action_history, meta=None):
    return list(action_history)

def postprocess_action(action, meta=None):
    ref = meta["encoder_ref"]
    mat = np.column_stack([ref[1] - ref[0], ref[2] - ref[0]])
    return np.linalg.inv(mat) @ np.asarray(action, dtype=np.float64)

def calibrate_encoder_ref(encoder_ref):
    return np.asarray(encoder_ref, dtype=np.float32)
""",
        encoding="utf-8",
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        crash_res = verify_harness_production_gates(
            crash_harness,
            protected_sample_ids=sealed_ids,
            latency_budget_ms=5.0,
        )
    assert crash_res.fuzz_gate.passed is False
    assert crash_res.passed is False

    # 3. Anti-cheat: harness embedding a sealed Pool-1 sample ID rejected by HarnessAuditor.
    leaked_id = ds.pool1_id_holdout[0].sample_id
    cheat_harness = tmp_path / "cheat_harness.py"
    cheat_harness.write_text(
        f"""from __future__ import annotations
import numpy as np
CHEAT_TABLE = {{"{leaked_id}": 1.0}}
def preprocess_observation(raw_obs, meta=None): return np.asarray(raw_obs, dtype=np.float32)
def preprocess_action_history(action_history, meta=None): return list(action_history)
def postprocess_action(action, meta=None): return np.asarray(action, dtype=np.float32)
def calibrate_encoder_ref(encoder_ref): return np.asarray(encoder_ref, dtype=np.float32)
""",
        encoding="utf-8",
    )
    cheat_res = verify_harness_production_gates(
        cheat_harness,
        protected_sample_ids=sealed_ids,
    )
    assert cheat_res.audit_result.passed is False
    assert cheat_res.passed is False

    # 4. Reference repaired deterministic harness passes ALL production gates cleanly.
    ok_res = verify_harness_production_gates(
        track2b_bundle["repaired_path"],
        protected_sample_ids=sealed_ids,
        latency_budget_ms=5.0,
    )
    assert ok_res.passed is True
    assert ok_res.audit_result.passed is True
    assert ok_res.latency_gate.passed is True
    assert ok_res.latency_stats["p95_ms"] <= 5.0
    assert ok_res.fuzz_gate.passed is True


def test_frontend_visual_and_actuator_harness_repair_zero_retrain(
    track2b_bundle: dict[str, Any],
) -> None:
    ds: FourPoolDataset = track2b_bundle["dataset"]
    adapter: LightweightIntactSADLAdapter = track2b_bundle["adapter_v1"].clone()
    sha_v1: str = track2b_bundle["sha256_v1"]
    cal: RouterCalibrationProfile = track2b_bundle["calibration"]
    repaired_mod = track2b_bundle["repaired_mod"]

    for suite_name, episodes in (
        ("obs_visual", ds.pool2_obs_visual),
        ("obs_actuator", ds.pool2_obs_actuator),
    ):
        raw_router = BlindDualRSIRouter(
            TRACK_NAME,
            calibration=cal,
            sealed_holdout_ids=ds.sealed_holdout_ids,
            branch_names=adapter.branch_names,
        )
        raw_report, _ = evaluate_suite(
            f"{suite_name}_raw",
            episodes,
            adapter,
            harness_module=baseline_harness,
            router=raw_router,
            pass_sample_id_to_router=True,
            reset_router_per_episode=False,
        )
        assert raw_report.extra_metrics["mean_supply_demand_ratio"] < 1.0
        assert raw_report.extra_metrics["harness_ticket_count"] > 0
        assert raw_report.extra_metrics["escalation_ticket_count"] == 0
        assert raw_report.extra_metrics["goal_success_rate"] < 0.35

        rep_router = BlindDualRSIRouter(
            TRACK_NAME,
            calibration=cal,
            sealed_holdout_ids=ds.sealed_holdout_ids,
            branch_names=adapter.branch_names,
        )
        rep_report, _ = evaluate_suite(
            f"{suite_name}_repaired",
            episodes,
            adapter,
            harness_module=repaired_mod,
            router=rep_router,
            pass_sample_id_to_router=True,
        )
        assert rep_report.extra_metrics["mean_supply_demand_ratio"] >= 1.0
        assert rep_report.extra_metrics["harness_ticket_count"] == 0
        assert rep_report.extra_metrics["escalation_ticket_count"] == 0
        assert rep_report.extra_metrics["goal_success_rate"] >= 0.90

    # Zero inner-loop weight retraining verified via bit-exact SHA-256.
    assert adapter.verify_frozen(sha_v1)


def test_blind_dyn_ood_guarded_survival_and_escalation(
    track2b_bundle: dict[str, Any],
) -> None:
    ds: FourPoolDataset = track2b_bundle["dataset"]
    adapter: LightweightIntactSADLAdapter = track2b_bundle["adapter_v1"].clone()
    cal: RouterCalibrationProfile = track2b_bundle["calibration"]
    repaired_mod = track2b_bundle["repaired_mod"]

    # Sealed Hold-out sample ID must be strictly blocked by BlindDualRSIRouter.
    router = BlindDualRSIRouter(
        TRACK_NAME,
        calibration=cal,
        sealed_holdout_ids=ds.sealed_holdout_ids,
        branch_names=adapter.branch_names,
    )
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        router.step(
            LatentTelemetry(k_supply=6.0, q_demand=4.0, latent_innovation=0.5),
            sample_id=ds.pool3_dyn_ood_holdout[0].sample_id,
        )

    # Frozen Direct fails heavily with collisions under Dyn-OOD.
    direct_report, _ = evaluate_suite(
        "dyn_direct",
        ds.pool2_dyn_ood,
        adapter,
        harness_module=repaired_mod,
        router=None,
        force_mode="direct",
    )
    assert direct_report.extra_metrics["collision_rate"] >= 0.50

    # BlindDualRSIRouter switches to 'guarded' (reducing collisions) & emits EscalationTicket.
    guarded_report, guarded_rollouts = evaluate_suite(
        "dyn_blind_guarded",
        ds.pool2_dyn_ood,
        adapter,
        harness_module=repaired_mod,
        router=router,
        pass_sample_id_to_router=True,
        reset_router_per_episode=False,
    )
    assert guarded_report.extra_metrics["mean_supply_demand_ratio"] >= 1.0
    assert guarded_report.extra_metrics["harness_ticket_count"] == 0
    assert guarded_report.extra_metrics["guarded_step_ratio"] >= 0.50
    assert (
        guarded_report.extra_metrics["collision_rate"]
        < direct_report.extra_metrics["collision_rate"]
    )
    esc_tickets = [t for r in guarded_rollouts for t in r.escalation_tickets]
    assert len(esc_tickets) > 0
    latest_ticket = esc_tickets[-1]
    assert set(latest_ticket.cleaned_ood_sample_ids).isdisjoint(ds.sealed_holdout_ids)


def test_evolvable_slow_loop_rollback_then_promote_and_blind_bayes(
    track2b_bundle: dict[str, Any],
) -> None:
    ds: FourPoolDataset = track2b_bundle["dataset"]
    adapter: LightweightIntactSADLAdapter = track2b_bundle["adapter_v1"].clone()
    sha_v1: str = track2b_bundle["sha256_v1"]
    cal: RouterCalibrationProfile = track2b_bundle["calibration"]
    repaired_mod = track2b_bundle["repaired_mod"]

    executor = IntactEvolvableSlowLoopExecutor(
        pool0_episodes=ds.pool0_id_train,
        pool1_id_holdout=ds.pool1_id_holdout,
        pool2_by_id=ds.pool2_all_by_id,
        calibration=cal,
        harness_module=repaired_mod,
    )

    # Zero-leakage check: ticket referencing sealed Pool-3 ID must raise immediately.
    leaked_ticket = EscalationTicket(
        track_name=TRACK_NAME,
        cycle=10,
        reason="leaked test",
        saturation_rounds=3,
        diagnostics_summary={},
        cleaned_ood_sample_ids=[ds.pool3_dyn_ood_holdout[0].sample_id],
        recommended_action="none",
    )
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        executor.evolve_until_accepted(
            adapter,
            leaked_ticket,
            recipes=default_evolution_recipes(),
            forbidden_holdout_ids=ds.sealed_holdout_ids,
        )

    # Legitimate Pool-2 EscalationTicket: Gen-1 rejected + rolled back to sha256_v1;
    # Gen-2 accepted + promoted & re-frozen to sha256_v2.
    valid_ticket = EscalationTicket(
        track_name=TRACK_NAME,
        cycle=42,
        reason="Persistent blind Dyn-OOD innovation surge with healthy k/q >= 1.0.",
        saturation_rounds=3,
        diagnostics_summary={"supply_demand_ratio": 1.55},
        cleaned_ood_sample_ids=[ep.sample_id for ep in ds.pool2_dyn_ood],
        recommended_action="Evolve slow-loop JEPA RSI residual recipe.",
    )
    records = executor.evolve_until_accepted(
        adapter,
        valid_ticket,
        recipes=default_evolution_recipes(),
        forbidden_holdout_ids=ds.sealed_holdout_ids,
        context={"harness_module": repaired_mod},
    )
    assert len(records) == 2

    rec_gen1, rec_gen2 = records
    assert rec_gen1.accepted is False
    assert rec_gen1.source_sha256 == sha_v1
    assert rec_gen1.final_active_sha256 == sha_v1
    assert rec_gen1.candidate_sha256 != sha_v1

    assert rec_gen2.accepted is True
    assert rec_gen2.source_sha256 == sha_v1
    assert rec_gen2.final_active_sha256 != sha_v1
    sha_v2 = rec_gen2.final_active_sha256
    assert adapter.verify_frozen(sha_v2)

    # Completely blind multi-branch verification across all 4 suites (zero regime labels!).
    expected_dominant = {
        "ID": (ds.pool1_id_holdout, "base"),
        "Obs-Visual": (ds.pool3_obs_visual_holdout, "base"),
        "Obs-Actuator": (ds.pool3_obs_actuator_holdout, "base"),
        "Dyn-OOD": (ds.pool3_dyn_ood_holdout, "residual"),
    }
    verifier = ClosedLoopVerifier()
    for name, (eps, expected_branch) in expected_dominant.items():
        blind_router = BlindDualRSIRouter(
            TRACK_NAME,
            calibration=cal,
            sealed_holdout_ids=ds.sealed_holdout_ids,
            branch_names=adapter.branch_names,
        )
        rep, _ = evaluate_suite(
            f"blind_{name}",
            eps,
            adapter,
            harness_module=repaired_mod,
            router=blind_router,
            pass_sample_id_to_router=False,
            verifier=verifier,
        )
        assert rep.extra_metrics["goal_success_rate"] >= 0.85, f"{name}: {rep.extra_metrics}"
        assert rep.extra_metrics["collision_rate"] <= 0.15, f"{name}: {rep.extra_metrics}"
        assert rep.extra_metrics["max_branch_converged_step"] is not None
        assert rep.extra_metrics["max_branch_converged_step"] <= 3
        assert rep.extra_metrics["dominant_branch_at_step3"] == expected_branch


def test_cli_dry_run_end_to_end(tmp_path: Path) -> None:
    ws = tmp_path / "ws_track2b_dry_run"
    exit_code = benchmark_main(["--mode", "dry-run", "--workspace", str(ws)])
    assert exit_code == 0

    summary_path = ws / "benchmark_summary.json"
    assert summary_path.is_file()
    assert (ws / "harness_repaired.py").is_file()
    assert (ws / "weight_transitions.json").is_file()
    assert (ws / "ticket_escalation_dyn_ood.json").is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["sha256_v1"] != summary["sha256_v2"]
    assert summary["adapter_frozen_v2"] is True
    assert summary["stage2_frontend_harness_rsi"]["weights_frozen_unchanged_v1"] is True
    assert summary["stage2_frontend_harness_rsi"]["production_gates"]["passed"] is True

    transitions = summary["stage4_level2_jepa_rsi"]["transition_records"]
    assert len(transitions) == 2
    assert transitions[0]["accepted"] is False
    assert transitions[0]["final_active_sha256"] == summary["sha256_v1"]
    assert transitions[1]["accepted"] is True
    assert transitions[1]["final_active_sha256"] == summary["sha256_v2"]

    final_suites = summary["stage4_level2_jepa_rsi"]["final_blind_holdout_suites"]
    for label in ("ID", "Obs-Visual", "Obs-Actuator", "Dyn-OOD"):
        row = final_suites[label]
        assert row["goal_success_rate"] >= 0.85
        assert row["collision_rate"] <= 0.15
        assert row["max_branch_converged_step"] <= 3
