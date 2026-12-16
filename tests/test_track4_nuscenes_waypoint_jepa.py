# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Fast unit tests (< 15 s) for Track 4 (Lane C): nuScenes-mini geometric exoskeleton x JEPA."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from phys_harness.audit import HarnessAuditor, HookCall
from phys_harness.dual_rsi import BlindDualRSIRouter, RouterCalibrationProfile
from phys_harness.intent_adapter import IntentStepContext
from tracks.track4_nuscenes_waypoint_jepa.adapter import NuScenesWaypointJEPAAdapter
from tracks.track4_nuscenes_waypoint_jepa.baseline_harness import (
    preprocess_observation_baseline,
    preprocess_observation_exoskeleton,
)
from tracks.track4_nuscenes_waypoint_jepa.data_pipeline import (
    Track4SplitBundle,
    apply_geo_extrinsic_yaw_drift,
    apply_geo_frd_flip,
    apply_veh_dyn_understeer,
    build_waypoint_schema_fixture,
    load_fixture_waypoint_bundle,
    load_nuscenes_waypoint_dataset,
)
from tracks.track4_nuscenes_waypoint_jepa.run_benchmark import main as run_cli_main
from tracks.track4_nuscenes_waypoint_jepa.slow_loop import (
    STRATEGY_CONTROLLED_RESIDUAL,
    STRATEGY_NAIVE_NO_REPLAY,
    WET_BRANCH_NAME,
    Track4WaypointSlowLoopExecutor,
    build_default_track4_recipes,
)
from tracks.track4_nuscenes_waypoint_jepa.verifier import Track4WaypointVerifier


@pytest.fixture(scope="module")
def shared_fixture_bundle(tmp_path_factory: pytest.TempPathFactory) -> Track4SplitBundle:
    """Build one lightweight nuScenes-schema fixture shared across fast tests."""
    root = tmp_path_factory.mktemp("track4_fixture")
    return load_fixture_waypoint_bundle(
        root,
        num_scenes=8,
        samples_per_scene=12,
        num_points=128,
        seed=123,
    )


@pytest.fixture(scope="module")
def fitted_base_adapter(shared_fixture_bundle: Track4SplitBundle) -> NuScenesWaypointJEPAAdapter:
    adapter = NuScenesWaypointJEPAAdapter(seed=42)
    adapter.fit_base(shared_fixture_bundle.pool0_train)
    return adapter


def test_four_way_scene_token_zero_leakage(shared_fixture_bundle: Track4SplitBundle) -> None:
    """All four pools must be non-empty and pairwise disjoint by scene_token."""
    shared_fixture_bundle.assert_zero_leakage()

    pools = [
        shared_fixture_bundle.pool0_train,
        shared_fixture_bundle.pool1_id_holdout,
        shared_fixture_bundle.pool2_ood_backflow,
        shared_fixture_bundle.pool3_ood_holdout,
    ]
    token_sets = [{s.scene_token for s in pool} for pool in pools]
    assert all(len(ts) >= 2 for ts in token_sets)
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            assert token_sets[i].isdisjoint(token_sets[j])

    # Verify leakage detector catches deliberate cross-pool scene overlap.
    corrupted = Track4SplitBundle(
        pool0_train=shared_fixture_bundle.pool0_train,
        pool1_id_holdout=[shared_fixture_bundle.pool0_train[0]],
        pool2_ood_backflow=shared_fixture_bundle.pool2_ood_backflow,
        pool3_ood_holdout=shared_fixture_bundle.pool3_ood_holdout,
        pool_scene_tokens=shared_fixture_bundle.pool_scene_tokens,
        data_source="corrupted",
        real_pcd_files_loaded=0,
        total_scenes=8,
    )
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        corrupted.assert_zero_leakage()


def test_real_data_missing_raises_without_silent_fallback(tmp_path: Path) -> None:
    """Missing metadata tables or .pcd.bin files must fail loudly with zero fallback."""
    # 1. Completely missing directory.
    with pytest.raises(FileNotFoundError):
        load_nuscenes_waypoint_dataset(tmp_path / "nonexistent_nuscenes")

    # 2. Missing ego_pose.json table.
    partial = build_waypoint_schema_fixture(
        tmp_path / "missing_ego_pose",
        num_scenes=4,
        samples_per_scene=10,
        num_points=64,
        seed=7,
    )
    (partial / "v1.0-mini" / "ego_pose.json").unlink()
    with pytest.raises(FileNotFoundError, match="ego_pose.json"):
        load_nuscenes_waypoint_dataset(partial)

    # 3. Missing real LIDAR_TOP .pcd.bin file.
    missing_pcd = build_waypoint_schema_fixture(
        tmp_path / "missing_pcd",
        num_scenes=4,
        samples_per_scene=10,
        num_points=64,
        seed=9,
    )
    first_pcd = next((missing_pcd / "samples" / "LIDAR_TOP").glob("*.pcd.bin"))
    first_pcd.unlink()
    with pytest.raises(FileNotFoundError, match="LIDAR_TOP"):
        load_nuscenes_waypoint_dataset(missing_pcd)


def test_causal_history_anti_leakage_enforcement(
    shared_fixture_bundle: Track4SplitBundle,
    fitted_base_adapter: NuScenesWaypointJEPAAdapter,
) -> None:
    """Adapter must reject future/current indices, duplicates, and target ID leakage."""
    sample = shared_fixture_bundle.pool1_id_holdout[0]
    pre_obs = preprocess_observation_exoskeleton(sample.to_raw_observation())
    valid_ctx, _ = fitted_base_adapter.build_step_context(sample, pre_obs)

    out_direct = fitted_base_adapter.predict_direct(valid_ctx)
    out_guarded = fitted_base_adapter.predict_guarded(valid_ctx, num_candidates=16)
    assert out_direct.mode == "direct"
    assert out_guarded.mode == "guarded"
    assert out_guarded.candidate_count == 16

    # Future/current index leakage (idx == step_idx).
    bad_future = IntentStepContext(
        latent_z=valid_ctx.latent_z,
        intent_m=valid_ctx.intent_m,
        action_history=valid_ctx.action_history,
        meta={
            **valid_ctx.meta,
            "history_indices": [sample.step_idx - 2, sample.step_idx - 1, sample.step_idx],
        },
    )
    with pytest.raises(ValueError, match="Causal leakage"):
        fitted_base_adapter.predict_direct(bad_future)

    # Target action ID injected into history.
    bad_target_id = IntentStepContext(
        latent_z=valid_ctx.latent_z,
        intent_m=valid_ctx.intent_m,
        action_history=valid_ctx.action_history,
        meta={
            **valid_ctx.meta,
            "history_action_ids": [
                sample.history_action_ids[0],
                sample.history_action_ids[1],
                sample.target_action_id,
            ],
        },
    )
    with pytest.raises(ValueError, match="Causal leakage"):
        fitted_base_adapter.predict_guarded(bad_target_id, num_candidates=8)

    # Missing causal metadata entirely.
    missing_meta = IntentStepContext(
        latent_z=valid_ctx.latent_z,
        intent_m=valid_ctx.intent_m,
        action_history=valid_ctx.action_history,
        meta={},
    )
    with pytest.raises(ValueError, match="Causal audit metadata"):
        fitted_base_adapter.predict_direct(missing_meta)


def test_production_latency_and_fuzz_safety_gates(
    shared_fixture_bundle: Track4SplitBundle,
) -> None:
    """Production G_latency and G_fuzz_safety pass on exoskeleton and block defective hooks."""
    verifier = Track4WaypointVerifier(latency_budget_ms=5.0)
    sample_obs = shared_fixture_bundle.pool0_train[0].to_raw_observation()

    # Exoskeleton must pass AST audit, G_latency (<= 5ms), and G_fuzz_safety (5/5).
    auditor = HarnessAuditor()
    harness_file = (
        Path(__file__).resolve().parents[1]
        / "tracks"
        / "track4_nuscenes_waypoint_jepa"
        / "baseline_harness.py"
    )
    audit_res = auditor.check_contract(
        harness_file,
        required_hooks=("preprocess_observation",),
        synthetic_inputs={"preprocess_observation": HookCall(args=(sample_obs,))},
        protected_sample_ids=shared_fixture_bundle.sealed_holdout_sample_ids(),
    )
    assert audit_res.passed, audit_res.violations

    lat_gate, lat_stats = verifier.evaluate_latency_gate(
        preprocess_observation_exoskeleton,
        sample_obs,
        budget_ms=5.0,
        warmup_runs=2,
        timed_runs=10,
    )
    assert lat_gate.passed, lat_gate.detail
    assert lat_stats["p95_ms"] <= 5.0

    fuzz_gate = verifier.evaluate_fuzz_safety_gate(preprocess_observation_exoskeleton)
    assert fuzz_gate.passed, fuzz_gate.detail

    # Deliberately slow preprocessor must be rejected by G_latency.
    def slow_preprocess(obs: dict) -> dict:
        time.sleep(0.008)
        return preprocess_observation_exoskeleton(obs)

    slow_gate, _ = verifier.evaluate_latency_gate(
        slow_preprocess,
        sample_obs,
        budget_ms=5.0,
        warmup_runs=0,
        timed_runs=3,
    )
    assert not slow_gate.passed

    # Unprotected baseline fails G_fuzz_safety (passes NaN/empty/FRD unsanitized).
    bad_fuzz_gate = verifier.evaluate_fuzz_safety_gate(preprocess_observation_baseline)
    assert not bad_fuzz_gate.passed


def test_geometric_exoskeleton_repairs_frd_and_yaw_with_zero_retraining(
    shared_fixture_bundle: Track4SplitBundle,
    fitted_base_adapter: NuScenesWaypointJEPAAdapter,
) -> None:
    """Stage A: Exoskeleton restores ADE/FDE/safety under FRD flip & yaw drift at fixed sha256."""
    verifier = Track4WaypointVerifier()
    sha_before = fitted_base_adapter.freeze()
    sealed_ids = shared_fixture_bundle.sealed_holdout_sample_ids()

    pool2_frd = apply_geo_frd_flip(shared_fixture_bundle.pool2_ood_backflow)
    pool2_yaw = apply_geo_extrinsic_yaw_drift(shared_fixture_bundle.pool2_ood_backflow, seed=19)

    router = BlindDualRSIRouter(
        track_name="track4_test",
        calibration=RouterCalibrationProfile(
            supply_demand_min_ratio=1.0,
            id_innovation_p95=0.10,
        ),
        sealed_holdout_ids=sealed_ids,
    )

    for perturbed in (pool2_frd, pool2_yaw):
        unprot = verifier.evaluate_split(
            "unprotected",
            fitted_base_adapter,
            perturbed,
            preprocess_fn=preprocess_observation_baseline,
        )
        repaired = verifier.evaluate_split(
            "repaired",
            fitted_base_adapter,
            perturbed,
            preprocess_fn=preprocess_observation_exoskeleton,
        )

        # Unprotected collapses k/q < 1.0 and degrades ADE/FDE badly.
        assert unprot.extra_metrics["mean_supply_demand_ratio"] < 1.0
        assert unprot.extra_metrics["ade_m"] > 0.70

        # Router dispatches HarnessRepairTicket only (zero false EscalationTickets).
        router.reset_state()
        repair_hits = 0
        false_escalations = 0
        for sample in perturbed:
            obs = preprocess_observation_baseline(sample.to_raw_observation())
            ctx, _ = fitted_base_adapter.build_step_context(sample, obs)
            out = fitted_base_adapter.predict_direct(ctx)
            dec = router.step(out.telemetry, sample_id=sample.sample_id)
            if dec.harness_ticket is not None:
                repair_hits += 1
            if dec.escalation_ticket is not None:
                false_escalations += 1
        assert repair_hits == len(perturbed)
        assert false_escalations == 0

        # Repaired exoskeleton restores k/q >= 1.0, ADE/FDE, and lane safety with ZERO retraining.
        assert repaired.extra_metrics["mean_supply_demand_ratio"] >= 1.0
        assert repaired.extra_metrics["ade_m"] < 0.30
        assert repaired.extra_metrics["fde_m"] < 0.50
        assert repaired.extra_metrics["lane_safety_rate"] >= 0.95
        assert fitted_base_adapter.verify_frozen(sha_before)


def test_wet_road_blind_guarded_and_slow_loop_v2_promotion(
    shared_fixture_bundle: Track4SplitBundle,
    fitted_base_adapter: NuScenesWaypointJEPAAdapter,
) -> None:
    """Stage B: Wet OOD triggers Guarded safety boost, rejects naive, and promotes v2 residual."""
    adapter = fitted_base_adapter.clone()
    sha_v1 = adapter.freeze()
    verifier = Track4WaypointVerifier()
    sealed_ids = shared_fixture_bundle.sealed_holdout_sample_ids()

    pool0_eval = verifier.evaluate_split(
        "pool0",
        adapter,
        shared_fixture_bundle.pool0_train,
        preprocess_fn=preprocess_observation_exoskeleton,
    )
    cal = RouterCalibrationProfile.from_id_innovations(
        [r.metrics["latent_innovation"] for r in pool0_eval.sample_results],
        supply_demand_min_ratio=1.0,
        innovation_alert_multiplier=1.8,
        guarded_fallback_multiplier=1.35,
        escalation_persistence_steps=3,
    )

    pool2_wet = apply_veh_dyn_understeer(shared_fixture_bundle.pool2_ood_backflow)
    pool3_wet = apply_veh_dyn_understeer(shared_fixture_bundle.pool3_ood_holdout)

    # Guarded local search reduces lateral risk over Direct before any weight update.
    p2_direct = verifier.evaluate_split(
        "p2_direct",
        adapter,
        pool2_wet,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
    )
    p2_guarded = verifier.evaluate_split(
        "p2_guarded",
        adapter,
        pool2_wet,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="guarded",
        num_candidates=32,
    )
    assert p2_direct.extra_metrics["mean_supply_demand_ratio"] >= 1.0
    assert (
        p2_guarded.extra_metrics["lane_safety_rate"]
        > p2_direct.extra_metrics["lane_safety_rate"]
    )

    # Blind router switches to guarded, emits EscalationTicket, zero false HarnessRepairTickets.
    router = BlindDualRSIRouter(
        track_name="track4_test",
        calibration=cal,
        sealed_holdout_ids=sealed_ids,
    )
    # Sealed holdout IDs must be strictly blocked by router.
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        router.step(p2_direct.sample_results[0] and adapter.predict_direct(  # type: ignore[arg-type]
            adapter.build_step_context(
                pool2_wet[0],
                preprocess_observation_exoskeleton(pool2_wet[0].to_raw_observation()),
            )[0]
        ).telemetry, sample_id=next(iter(sealed_ids)))

    ticket = None
    guarded_steps = 0
    for sample in pool2_wet:
        pre = preprocess_observation_exoskeleton(sample.to_raw_observation())
        ctx, _ = adapter.build_step_context(sample, pre)
        out = adapter.predict_direct(ctx)
        dec = router.step(out.telemetry, sample_id=sample.sample_id)
        assert dec.harness_ticket is None
        if dec.execution_mode == "guarded":
            guarded_steps += 1
        if dec.escalation_ticket is not None:
            ticket = dec.escalation_ticket

    assert guarded_steps >= 3
    assert ticket is not None
    assert set(ticket.cleaned_ood_sample_ids).isdisjoint(sealed_ids)

    # Slow-loop evolution: naive rejected & rolled back -> controlled residual promoted to v2.
    executor = Track4WaypointSlowLoopExecutor(
        pool0_train=shared_fixture_bundle.pool0_train,
        pool1_id_holdout=shared_fixture_bundle.pool1_id_holdout,
        pool2_ood_samples=pool2_wet,
        verifier=verifier,
        preprocess_fn=preprocess_observation_exoskeleton,
    )
    records = executor.evolve_until_accepted(
        adapter,
        ticket,
        recipes=build_default_track4_recipes(),
        forbidden_holdout_ids=sealed_ids,
    )
    assert len(records) == 2
    rec_naive, rec_ctrl = records[0], records[1]

    assert rec_naive.strategy_name == STRATEGY_NAIVE_NO_REPLAY
    assert not rec_naive.accepted
    assert rec_naive.final_active_sha256 == sha_v1

    assert rec_ctrl.strategy_name == STRATEGY_CONTROLLED_RESIDUAL
    assert rec_ctrl.accepted
    sha_v2 = rec_ctrl.final_active_sha256
    assert sha_v2 != sha_v1
    assert adapter.verify_frozen(sha_v2)
    assert adapter.model_id.endswith("-v2")
    assert adapter.has_residual_branch(WET_BRANCH_NAME)

    # Sealed Pool-3 wet generalization improves sharply with promoted residual branch.
    p3_base = verifier.evaluate_split(
        "p3_base",
        adapter,
        pool3_wet,
        preprocess_fn=preprocess_observation_exoskeleton,
        branch="base",
    )
    p3_v2 = verifier.evaluate_split(
        "p3_v2",
        adapter,
        pool3_wet,
        preprocess_fn=preprocess_observation_exoskeleton,
        branch=WET_BRANCH_NAME,
    )
    assert p3_v2.extra_metrics["ade_m"] < 0.45 * p3_base.extra_metrics["ade_m"]
    assert p3_v2.extra_metrics["lane_safety_rate"] >= 0.90


def test_cli_fixture_dry_run_end_to_end(tmp_path: Path) -> None:
    """CLI --use-fixture --mode dry-run completes cleanly and writes all JSON artifacts."""
    ws = tmp_path / "ws_track4"
    rc = run_cli_main(
        ["--use-fixture", "--mode", "dry-run", "--workspace", str(ws), "--seed", "42"]
    )
    assert rc == 0

    report_path = ws / "track4_benchmark_report.json"
    assert report_path.is_file()
    assert (ws / "harness_repair_tickets.json").is_file()
    assert (ws / "escalation_ticket.json").is_file()
    assert (ws / "weight_transition_ledger.json").is_file()

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["production_gates"]["harness_ast_audit"]["passed"] is True
    assert payload["production_gates"]["G_latency"]["passed"] is True
    assert payload["production_gates"]["G_fuzz_safety"]["passed"] is True
    assert payload["production_gates"]["G_id_zero_regression"]["passed"] is True
    assert payload["model_fingerprints"]["stage_a_zero_retrain_verified"] is True
    assert payload["model_fingerprints"]["v2_promoted"] is True
    assert payload["stage_a_geometric_exoskeleton"]["false_escalations"] == 0
    assert payload["stage_b_wet_dynamics_dual_rsi"]["pool2_false_harness_tickets"] == 0

    hold = payload["sealed_holdout_generalization"]
    assert hold["pool1_blind_routing"]["mean_final_branch_weights"]["base_dry"] > 0.90
    assert hold["pool3_blind_routing"]["mean_final_branch_weights"][WET_BRANCH_NAME] > 0.90
    assert hold["pool3_wet_v2_blind"]["ade_m"] < 0.40 * hold["pool3_wet_v1_direct"]["ade_m"]
