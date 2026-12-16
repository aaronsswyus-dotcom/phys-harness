# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 4 (Lane C) end-to-end Dual-RSI nuScenes-mini waypoint-JEPA benchmark runner."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from phys_harness.audit import HarnessAuditor, HookCall
from phys_harness.dual_rsi import BlindDualRSIRouter, RouterCalibrationProfile
from phys_harness.protocol import EscalationTicket, EvalReport
from tracks.track4_nuscenes_waypoint_jepa.adapter import NuScenesWaypointJEPAAdapter
from tracks.track4_nuscenes_waypoint_jepa.baseline_harness import (
    preprocess_observation_baseline,
    preprocess_observation_exoskeleton,
)
from tracks.track4_nuscenes_waypoint_jepa.data_pipeline import (
    Track4SplitBundle,
    WaypointSample,
    apply_geo_extrinsic_yaw_drift,
    apply_geo_frd_flip,
    apply_veh_dyn_understeer,
    load_fixture_waypoint_bundle,
    load_nuscenes_waypoint_dataset,
)
from tracks.track4_nuscenes_waypoint_jepa.slow_loop import (
    WET_BRANCH_NAME,
    Track4WaypointSlowLoopExecutor,
    build_default_track4_recipes,
)
from tracks.track4_nuscenes_waypoint_jepa.verifier import Track4WaypointVerifier


def _report_metrics(report: EvalReport) -> dict[str, Any]:
    em = report.extra_metrics
    return {
        "split": report.split_name,
        "pass": f"{report.pass_count}/{report.total_count}",
        "pass_rate": round(report.pass_rate, 4),
        "mean_score": round(report.mean_score, 4),
        "ade_m": float(em.get("ade_m", float("inf"))),
        "fde_m": float(em.get("fde_m", float("inf"))),
        "mean_max_lat_err_m": float(em.get("mean_max_lat_err_m", float("inf"))),
        "lane_safety_rate": float(em.get("lane_safety_rate", 0.0)),
        "mean_supply_demand_ratio": float(em.get("mean_supply_demand_ratio", 0.0)),
        "min_supply_demand_ratio": float(em.get("min_supply_demand_ratio", 0.0)),
        "mean_latent_innovation": float(em.get("mean_latent_innovation", 0.0)),
        "p95_latent_innovation": float(em.get("p95_latent_innovation", 0.0)),
    }


def _evaluate_blind_bayesian_stream(
    split_name: str,
    adapter: NuScenesWaypointJEPAAdapter,
    samples: Sequence[WaypointSample],
    *,
    verifier: Track4WaypointVerifier,
    calibration: RouterCalibrationProfile,
) -> tuple[EvalReport, dict[str, Any]]:
    """Strictly causal blind Bayesian hypothesis routing on sealed holdout streams.

    Never passes sealed hold-out sample IDs into any router ticket queue (``sample_id=None``).
    Uses prior weights ``w_{t-1}`` to predict step ``t``, then updates posterior ``w_t``
    from observed one-step branch innovations ``||z_{t+1} - z_hat_{t+1}^(b)||``.
    """
    branch_names = ("base_dry", WET_BRANCH_NAME)
    router = BlindDualRSIRouter(
        track_name="track4_nuscenes_waypoint_jepa",
        calibration=calibration,
        branch_names=branch_names,
    )
    preds = []
    sample_ids = []
    mode_counts = {"direct": 0, "guarded": 0}
    harness_tickets = 0
    escalation_tickets = 0
    last_weights = router.active_branch_weights

    # Reset router cleanly at scene boundaries so each scene runs as an independent drive.
    prev_scene: str | None = None
    final_weights_per_scene: dict[str, dict[str, float]] = {}

    for sample in samples:
        if prev_scene is not None and sample.scene_name != prev_scene:
            final_weights_per_scene[prev_scene] = dict(router.active_branch_weights)
            router.reset_state()
        prev_scene = sample.scene_name

        pre_obs = preprocess_observation_exoskeleton(sample.to_raw_observation())
        prior_weights = router.active_branch_weights
        ctx, _ = adapter.build_step_context(
            sample,
            pre_obs,
            include_true_next_latent=True,
            branch_weights=prior_weights,
        )
        out = adapter.predict_direct(ctx)
        mode_counts[out.mode] += 1
        preds.append(out)
        sample_ids.append(sample.sample_id)

        z_next_true = np.asarray(ctx.meta["true_next_latent"], dtype=np.float32)
        base_ctrl = adapter._predict_base_controls(ctx)  # noqa: SLF001
        branch_innovs = adapter.compute_branch_innovations(
            ctx.latent_z,
            base_ctrl,
            z_next_true,
        )
        decision = router.step(
            out.telemetry,
            sample_id=None,
            branch_innovations=branch_innovs,
        )
        last_weights = decision.active_branch_weights
        if decision.harness_ticket is not None:
            harness_tickets += 1
        if decision.escalation_ticket is not None:
            escalation_tickets += 1

    if prev_scene is not None:
        final_weights_per_scene[prev_scene] = dict(last_weights)

    report = verifier.evaluate_batch(
        split_name=split_name,
        samples=samples,
        predictions=preds,
        sample_ids=sample_ids,
    )
    ades = [r.metrics["ade_m"] for r in report.sample_results]
    fdes = [r.metrics["fde_m"] for r in report.sample_results]
    lats = [r.metrics["max_lat_err_m"] for r in report.sample_results]
    safes = [r.metrics["lane_safe"] for r in report.sample_results]
    sds = [r.metrics["supply_demand_ratio"] for r in report.sample_results]
    innovs = [r.metrics["latent_innovation"] for r in report.sample_results]

    report.extra_metrics = {
        "mode": "blind_bayesian",
        "ade_m": round(float(np.mean(ades)), 4),
        "fde_m": round(float(np.mean(fdes)), 4),
        "mean_max_lat_err_m": round(float(np.mean(lats)), 4),
        "lane_safety_rate": round(float(np.mean(safes)), 4),
        "mean_supply_demand_ratio": round(float(np.mean(sds)), 4),
        "min_supply_demand_ratio": round(float(np.min(sds)), 4),
        "mean_latent_innovation": round(float(np.mean(innovs)), 4),
        "p95_latent_innovation": round(float(np.percentile(innovs, 95.0)), 4),
    }

    mean_weights = {
        k: round(float(np.mean([w[k] for w in final_weights_per_scene.values()])), 4)
        for k in branch_names
    }
    routing_stats = {
        "mode_counts": mode_counts,
        "harness_ticket_count": harness_tickets,
        "escalation_ticket_count": escalation_tickets,
        "final_scene_branch_weights": final_weights_per_scene,
        "mean_final_branch_weights": mean_weights,
    }
    return report, routing_stats


def run_track4_benchmark(
    *,
    data_root: Path | str | None = None,
    use_fixture: bool = False,
    mode: str = "dry-run",
    workspace: Path | str = ".run_workspace_track4",
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the full Track 4 Dual-RSI nuScenes waypoint-JEPA benchmark."""
    if not use_fixture and data_root is None:
        raise ValueError("Must specify either --data-root <path> or --use-fixture.")

    t0 = time.perf_counter()
    ws_dir = Path(workspace)
    ws_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset strictly (real nuScenes-mini OR explicit isolated offline fixture).
    bundle: Track4SplitBundle
    if use_fixture:
        bundle = load_fixture_waypoint_bundle(
            ws_dir / "_fixture_nuscenes",
            num_scenes=8,
            samples_per_scene=14,
            num_points=192,
            seed=seed,
        )
    else:
        assert data_root is not None
        bundle = load_nuscenes_waypoint_dataset(data_root)
    bundle.assert_zero_leakage()
    sealed_ids = bundle.sealed_holdout_sample_ids()

    # 2. Fit & freeze base v1 Waypoint-JEPA adapter strictly on Pool 0 (train).
    adapter = NuScenesWaypointJEPAAdapter(
        model_id="track4-nuscenes-waypoint-jepa-v1",
        seed=seed,
    )
    sha256_v1 = adapter.fit_base(bundle.pool0_train)
    assert adapter.verify_frozen(sha256_v1)

    verifier = Track4WaypointVerifier()

    # 3. Audit harness module + evaluate production gates (G_latency & G_fuzz_safety).
    auditor = HarnessAuditor()
    harness_path = Path(__file__).resolve().parent / "baseline_harness.py"
    sample_obs_clean = bundle.pool0_train[0].to_raw_observation()
    audit_res = auditor.check_contract(
        harness_path,
        required_hooks=("preprocess_observation",),
        synthetic_inputs={"preprocess_observation": HookCall(args=(sample_obs_clean,))},
        protected_sample_ids=sealed_ids,
    )
    latency_gate, latency_stats = verifier.evaluate_latency_gate(
        preprocess_observation_exoskeleton,
        sample_obs_clean,
        budget_ms=5.0,
    )
    fuzz_gate = verifier.evaluate_fuzz_safety_gate(preprocess_observation_exoskeleton)

    # 4. Calibrate BlindDualRSIRouter strictly from read-only Pool-0 ID innovations.
    pool0_eval = verifier.evaluate_split(
        "pool0_train_clean",
        adapter,
        bundle.pool0_train,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
    )
    id_innovations = [
        float(r.metrics["latent_innovation"])
        for r in pool0_eval.sample_results
        if "latent_innovation" in r.metrics
    ]
    calibration = RouterCalibrationProfile.from_id_innovations(
        id_innovations,
        supply_demand_min_ratio=1.0,
        innovation_alert_multiplier=1.8,
        guarded_fallback_multiplier=1.35,
        escalation_persistence_steps=3,
        bayes_sigma=0.85,
    )

    pool1_v1_clean = verifier.evaluate_split(
        "pool1_id_holdout_v1",
        adapter,
        bundle.pool1_id_holdout,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
    )

    # 5. Stage A: Frontend geometric perturbations (Geo-FRD-Flip & Geo-Extrinsic-Yaw-Drift).
    pool2_frd = apply_geo_frd_flip(bundle.pool2_ood_backflow)
    pool2_yaw = apply_geo_extrinsic_yaw_drift(bundle.pool2_ood_backflow, seed=seed + 7)

    frd_unprotected = verifier.evaluate_split(
        "pool2_geo_frd_unprotected",
        adapter,
        pool2_frd,
        preprocess_fn=preprocess_observation_baseline,
        mode="direct",
    )
    yaw_unprotected = verifier.evaluate_split(
        "pool2_geo_yaw_unprotected",
        adapter,
        pool2_yaw,
        preprocess_fn=preprocess_observation_baseline,
        mode="direct",
    )

    # Run BlindDualRSIRouter over unprotected geometric streams -> HarnessRepairTicket only!
    geo_router = BlindDualRSIRouter(
        track_name="track4_nuscenes_waypoint_jepa",
        calibration=calibration,
        sealed_holdout_ids=sealed_ids,
    )
    harness_repair_tickets: list[dict[str, Any]] = []
    geo_false_escalations = 0
    for tag, split_samples in (("Geo-FRD-Flip", pool2_frd), ("Geo-Extrinsic-Yaw-Drift", pool2_yaw)):
        geo_router.reset_state()
        repair_count = 0
        first_ticket_dict: dict[str, Any] | None = None
        for sample in split_samples:
            obs = preprocess_observation_baseline(sample.to_raw_observation())
            ctx, _ = adapter.build_step_context(sample, obs, include_true_next_latent=True)
            out = adapter.predict_direct(ctx)
            dec = geo_router.step(out.telemetry, sample_id=sample.sample_id)
            if dec.harness_ticket is not None:
                repair_count += 1
                if first_ticket_dict is None:
                    first_ticket_dict = dec.harness_ticket.to_dict()
            if dec.escalation_ticket is not None:
                geo_false_escalations += 1
        harness_repair_tickets.append(
            {
                "perturbation": tag,
                "harness_repair_steps": repair_count,
                "total_steps": len(split_samples),
                "sample_ticket": first_ticket_dict,
            }
        )

    # Trigger outer geometric exoskeleton repair -> ZERO world-model retraining (sha256_v1).
    frd_repaired = verifier.evaluate_split(
        "pool2_geo_frd_repaired",
        adapter,
        pool2_frd,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
    )
    yaw_repaired = verifier.evaluate_split(
        "pool2_geo_yaw_repaired",
        adapter,
        pool2_yaw,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
    )
    stage_a_weights_unchanged = adapter.verify_frozen(sha256_v1)
    if not stage_a_weights_unchanged:
        raise RuntimeError("Stage A invariant violated: world-model weights changed during repair.")

    # 6. Stage B: Wet-road vehicle dynamics OOD (Veh-Dyn-Understeer).
    pool2_wet = apply_veh_dyn_understeer(bundle.pool2_ood_backflow)
    pool3_wet = apply_veh_dyn_understeer(bundle.pool3_ood_holdout)

    pool2_wet_v1_direct = verifier.evaluate_split(
        "pool2_wet_v1_direct",
        adapter,
        pool2_wet,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
    )
    pool2_wet_v1_guarded = verifier.evaluate_split(
        "pool2_wet_v1_guarded",
        adapter,
        pool2_wet,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="guarded",
        num_candidates=32,
    )

    # BlindDualRSIRouter online loop on Pool-2 wet stream (no labels):
    # clean k/q >= 1.0, switches to Guarded on innovation spike, emits EscalationTicket.
    wet_router = BlindDualRSIRouter(
        track_name="track4_nuscenes_waypoint_jepa",
        calibration=calibration,
        sealed_holdout_ids=sealed_ids,
    )
    wet_mode_counts = {"direct": 0, "guarded": 0}
    wet_false_harness_tickets = 0
    latest_escalation_ticket: EscalationTicket | None = None
    wet_online_preds = []
    wet_online_ids = []
    pending_mode = "direct"

    for sample in pool2_wet:
        pre_obs = preprocess_observation_exoskeleton(sample.to_raw_observation())
        ctx, _ = adapter.build_step_context(sample, pre_obs, include_true_next_latent=True)
        # Execute using current router mode (starts direct, switches to guarded on spike).
        step_out = (
            adapter.predict_guarded(ctx, num_candidates=32)
            if pending_mode == "guarded"
            else adapter.predict_direct(ctx)
        )
        wet_mode_counts[step_out.mode] += 1
        wet_online_preds.append(step_out)
        wet_online_ids.append(sample.sample_id)

        decision = wet_router.step(step_out.telemetry, sample_id=sample.sample_id)
        pending_mode = decision.execution_mode
        if decision.harness_ticket is not None:
            wet_false_harness_tickets += 1
        if decision.escalation_ticket is not None:
            latest_escalation_ticket = decision.escalation_ticket

    if latest_escalation_ticket is None:
        raise RuntimeError(
            "BlindDualRSIRouter did not emit an EscalationTicket on Veh-Dyn-Understeer stream."
        )

    # 7. Slow-loop JEPA RSI: naive_no_replay (reject & rollback) -> controlled_residual (v2).
    slow_executor = Track4WaypointSlowLoopExecutor(
        pool0_train=bundle.pool0_train,
        pool1_id_holdout=bundle.pool1_id_holdout,
        pool2_ood_samples=pool2_wet,
        verifier=verifier,
        preprocess_fn=preprocess_observation_exoskeleton,
    )
    recipes = build_default_track4_recipes()
    transition_records = slow_executor.evolve_until_accepted(
        adapter,
        latest_escalation_ticket,
        recipes=recipes,
        forbidden_holdout_ids=sealed_ids,
    )
    sha256_v2 = adapter.freeze()

    # 8. Sealed Hold-out verification (Pool 1 dry ID + Pool 3 wet OOD) with blind Bayesian routing.
    pool3_wet_v1_direct = None
    # Measure v1 baseline on Pool 3 by temporarily restoring snapshot from first record?
    # Better: compute v1 direct baseline before/using base branch (which is bit-exact v1!).
    pool3_wet_v1_direct = verifier.evaluate_split(
        "pool3_wet_v1_direct",
        adapter,
        pool3_wet,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
        branch="base",
    )
    pool3_wet_v1_guarded = verifier.evaluate_split(
        "pool3_wet_v1_guarded",
        adapter,
        pool3_wet,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="guarded",
        num_candidates=32,
        branch="base",
    )
    pool1_v2_base = verifier.evaluate_split(
        "pool1_id_holdout_v2_base",
        adapter,
        bundle.pool1_id_holdout,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
        branch="base",
    )
    pool1_v2_blind, pool1_blind_stats = _evaluate_blind_bayesian_stream(
        "pool1_id_holdout_v2_blind",
        adapter,
        bundle.pool1_id_holdout,
        verifier=verifier,
        calibration=calibration,
    )
    pool3_v2_blind, pool3_blind_stats = _evaluate_blind_bayesian_stream(
        "pool3_ood_holdout_v2_blind",
        adapter,
        pool3_wet,
        verifier=verifier,
        calibration=calibration,
    )

    id_zero_reg_gate = verifier.check_id_zero_regression(pool1_v1_clean, pool1_v2_base)

    # Persist artifacts cleanly inside workspace (zero absolute local paths).
    (ws_dir / "harness_repair_tickets.json").write_text(
        json.dumps(harness_repair_tickets, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (ws_dir / "escalation_ticket.json").write_text(
        latest_escalation_ticket.to_json(indent=2),
        encoding="utf-8",
    )
    (ws_dir / "weight_transition_ledger.json").write_text(
        json.dumps([rec.to_dict() for rec in transition_records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    elapsed_s = round(time.perf_counter() - t0, 3)
    report_payload: dict[str, Any] = {
        "track": "track4_nuscenes_waypoint_jepa",
        "mode": mode,
        "elapsed_seconds": elapsed_s,
        "dataset": bundle.summary(),
        "model_fingerprints": {
            "sha256_v1": sha256_v1,
            "sha256_v2": sha256_v2,
            "stage_a_zero_retrain_verified": stage_a_weights_unchanged,
            "v2_promoted": sha256_v2 != sha256_v1,
            "active_model_id": adapter.model_id,
        },
        "calibration": calibration.to_dict(),
        "production_gates": {
            "harness_ast_audit": audit_res.to_dict(),
            "G_latency": latency_gate.to_dict(),
            "G_latency_stats": latency_stats,
            "G_fuzz_safety": fuzz_gate.to_dict(),
            "G_id_zero_regression": id_zero_reg_gate.to_dict(),
        },
        "stage_a_geometric_exoskeleton": {
            "geo_frd_unprotected": _report_metrics(frd_unprotected),
            "geo_frd_repaired": _report_metrics(frd_repaired),
            "geo_yaw_unprotected": _report_metrics(yaw_unprotected),
            "geo_yaw_repaired": _report_metrics(yaw_repaired),
            "harness_repair_tickets": harness_repair_tickets,
            "false_escalations": geo_false_escalations,
        },
        "stage_b_wet_dynamics_dual_rsi": {
            "pool2_wet_v1_direct": _report_metrics(pool2_wet_v1_direct),
            "pool2_wet_v1_guarded": _report_metrics(pool2_wet_v1_guarded),
            "pool2_online_mode_counts": wet_mode_counts,
            "pool2_false_harness_tickets": wet_false_harness_tickets,
            "escalation_ticket_sample_count": len(latest_escalation_ticket.cleaned_ood_sample_ids),
            "slow_loop_transitions": [rec.to_dict() for rec in transition_records],
        },
        "sealed_holdout_generalization": {
            "pool1_id_v1_clean": _report_metrics(pool1_v1_clean),
            "pool1_id_v2_base": _report_metrics(pool1_v2_base),
            "pool1_id_v2_blind": _report_metrics(pool1_v2_blind),
            "pool1_blind_routing": pool1_blind_stats,
            "pool3_wet_v1_direct": _report_metrics(pool3_wet_v1_direct),
            "pool3_wet_v1_guarded": _report_metrics(pool3_wet_v1_guarded),
            "pool3_wet_v2_blind": _report_metrics(pool3_v2_blind),
            "pool3_blind_routing": pool3_blind_stats,
        },
    }

    (ws_dir / "track4_benchmark_report.json").write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report_payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track 4 (Lane C): nuScenes-mini Geometric Exoskeleton x Waypoint-JEPA Runner"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Path to real nuScenes-mini root directory (strictly validated; no silent fallback).",
    )
    parser.add_argument(
        "--use-fixture",
        action="store_true",
        help="Use lightweight offline nuScenes-schema fixture for fast dry-run verification.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="dry-run",
        choices=("dry-run",),
        help="Execution mode (default: dry-run, zero LLM API calls).",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=".run_workspace_track4",
        help="Output workspace directory for benchmark reports and tickets.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    report = run_track4_benchmark(
        data_root=args.data_root,
        use_fixture=args.use_fixture,
        mode=args.mode,
        workspace=args.workspace,
        seed=args.seed,
    )

    ds = report["dataset"]
    st_a = report["stage_a_geometric_exoskeleton"]
    st_b = report["stage_b_wet_dynamics_dual_rsi"]
    hold = report["sealed_holdout_generalization"]
    gates = report["production_gates"]
    fps = report["model_fingerprints"]

    print(
        f"[Track 4] source={ds['data_source']} scenes={ds['total_scenes']} "
        f"pcd_files={ds['real_pcd_files_loaded']} elapsed={report['elapsed_seconds']:.2f}s"
    )
    print(
        f"  Production Gates: AST={gates['harness_ast_audit']['passed']} "
        f"G_latency={gates['G_latency']['passed']} ({gates['G_latency_stats']['p95_ms']}ms) "
        f"G_fuzz={gates['G_fuzz_safety']['passed']} "
        f"G_id_zero_reg={gates['G_id_zero_regression']['passed']}"
    )
    frd_u, frd_r = st_a["geo_frd_unprotected"], st_a["geo_frd_repaired"]
    yaw_u, yaw_r = st_a["geo_yaw_unprotected"], st_a["geo_yaw_repaired"]
    p2_d, p2_g = st_b["pool2_wet_v1_direct"], st_b["pool2_wet_v1_guarded"]
    p3_d = hold["pool3_wet_v1_direct"]
    p3_g = hold["pool3_wet_v1_guarded"]
    p3_v2 = hold["pool3_wet_v2_blind"]

    print(
        f"  Stage A (Geo-FRD-Flip): ADE {frd_u['ade_m']:.3f} -> {frd_r['ade_m']:.3f}m, "
        f"FDE {frd_u['fde_m']:.3f} -> {frd_r['fde_m']:.3f}m, "
        f"safety {frd_u['lane_safety_rate']:.3f} -> {frd_r['lane_safety_rate']:.3f} "
        f"(zero-retrain={fps['stage_a_zero_retrain_verified']})"
    )
    print(
        f"  Stage A (Geo-Yaw-Drift): ADE {yaw_u['ade_m']:.3f} -> {yaw_r['ade_m']:.3f}m, "
        f"FDE {yaw_u['fde_m']:.3f} -> {yaw_r['fde_m']:.3f}m, "
        f"safety {yaw_u['lane_safety_rate']:.3f} -> {yaw_r['lane_safety_rate']:.3f}, "
        f"false_escalations={st_a['false_escalations']}"
    )
    print(
        f"  Stage B (Pool-2 Wet Guarded): Direct safety={p2_d['lane_safety_rate']:.3f} "
        f"-> Guarded safety={p2_g['lane_safety_rate']:.3f}, "
        f"online_modes={st_b['pool2_online_mode_counts']}, "
        f"false_harness_tickets={st_b['pool2_false_harness_tickets']}"
    )
    for rec in st_b["slow_loop_transitions"]:
        print(
            f"  Slow-Loop [{rec['strategy_name']}]: accepted={rec['accepted']} "
            f"sha={rec['source_sha256'][:10]}->{rec['final_active_sha256'][:10]} "
            f"reason={rec['rejection_reason'] or 'PROMOTED'}"
        )
    print(
        f"  Sealed Pool-1 ID: v1 ADE={hold['pool1_id_v1_clean']['ade_m']:.3f}m "
        f"-> v2(base) ADE={hold['pool1_id_v2_base']['ade_m']:.3f}m, "
        f"v2(blind) ADE={hold['pool1_id_v2_blind']['ade_m']:.3f}m "
        f"weights={hold['pool1_blind_routing']['mean_final_branch_weights']}"
    )
    print(
        f"  Sealed Pool-3 Wet OOD: v1(direct) ADE={p3_d['ade_m']:.3f}m "
        f"FDE={p3_d['fde_m']:.3f}m safety={p3_d['lane_safety_rate']:.3f} "
        f"-> v1(guarded) safety={p3_g['lane_safety_rate']:.3f} "
        f"-> v2(blind) ADE={p3_v2['ade_m']:.3f}m "
        f"FDE={p3_v2['fde_m']:.3f}m safety={p3_v2['lane_safety_rate']:.3f} "
        f"weights={hold['pool3_blind_routing']['mean_final_branch_weights']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
