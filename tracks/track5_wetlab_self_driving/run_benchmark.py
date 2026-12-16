# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 5 end-to-end Dual-RSI AI drug discovery & self-driving wet-lab benchmark runner."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from phys_harness.audit import HarnessAuditor, HookCall
from phys_harness.dual_rsi import BlindDualRSIRouter, RouterCalibrationProfile
from phys_harness.gate_git import WorkspaceGitGate, should_accept_candidate
from phys_harness.protocol import EscalationTicket, EvalReport
from tracks.track5_wetlab_self_driving.adapter import (
    OOD_CHEM_BRANCH_NAME,
    WetLabIntentPolicyAdapter,
)
from tracks.track5_wetlab_self_driving.baseline_harness import (
    preprocess_observation_baseline,
    preprocess_observation_exoskeleton,
)
from tracks.track5_wetlab_self_driving.data_pipeline import (
    Track5SplitBundle,
    WetLabCompoundRecord,
    load_fixture_wetlab_bundle,
    load_wetlab_csv_dataset,
)
from tracks.track5_wetlab_self_driving.plate_simulator import (
    apply_suite_a_cro_unit_and_corruption,
    apply_suite_a_pipette_evap,
    apply_suite_a_plate_rot180,
    apply_suite_a_plate_transpose,
    apply_suite_b_activity_cliff,
    apply_suite_b_nonlinear_toxicity,
    apply_suite_b_novel_scaffold_shift,
    apply_suite_c_dual_factor_novel_scaffold_rot180,
    apply_suite_c_safety_interlocks,
)
from tracks.track5_wetlab_self_driving.slow_loop import (
    Track5WetLabSlowLoopExecutor,
    build_default_track5_recipes,
)
from tracks.track5_wetlab_self_driving.verifier import (
    Track5WetLabVerifier,
    compute_wetlab_roi,
)

TRACK_NAME: str = "track5_wetlab_self_driving"


def _report_metrics(report: EvalReport) -> dict[str, Any]:
    em = report.extra_metrics
    return {
        "split": report.split_name,
        "pass": f"{report.pass_count}/{report.total_count}",
        "pass_rate": round(report.pass_rate, 4),
        "mean_score": round(report.mean_score, 4),
        "activity_mae": float(em.get("activity_mae", float("inf"))),
        "dosing_mae": float(em.get("dosing_mae", float("inf"))),
        "safety_pass_rate": float(em.get("safety_pass_rate", 0.0)),
        "pilot_downgrade_rate": float(em.get("pilot_downgrade_rate", 0.0)),
        "mean_planned_wells": float(em.get("mean_planned_wells", 0.0)),
        "mean_supply_demand_ratio": float(em.get("mean_supply_demand_ratio", 0.0)),
        "min_supply_demand_ratio": float(em.get("min_supply_demand_ratio", 0.0)),
        "mean_latent_innovation": float(em.get("mean_latent_innovation", 0.0)),
        "p95_latent_innovation": float(em.get("p95_latent_innovation", 0.0)),
        "mean_z_prime": float(em.get("mean_z_prime", -10.0)),
    }


def _evaluate_blind_bayesian_stream(
    split_name: str,
    adapter: WetLabIntentPolicyAdapter,
    samples: Sequence[WetLabCompoundRecord],
    *,
    verifier: Track5WetLabVerifier,
    calibration: RouterCalibrationProfile,
) -> tuple[EvalReport, dict[str, Any]]:
    """Strictly causal blind Bayesian hypothesis routing on sealed hold-out streams.

    Never passes sealed hold-out sample IDs into router ticket queues (``sample_id=None``).
    Uses prior weights ``w_{t-1}`` to predict step ``t``, then updates posterior ``w_t``
    from observed post-assay branch innovations.
    """
    branch_names = ("base_id", OOD_CHEM_BRANCH_NAME)
    router = BlindDualRSIRouter(
        track_name=TRACK_NAME,
        calibration=calibration,
        branch_names=branch_names,
    )
    preds = []
    sample_ids = []
    mode_counts = {"direct": 0, "guarded": 0}
    harness_tickets = 0
    escalation_tickets = 0
    last_weights = router.active_branch_weights

    for sample in samples:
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

        z_true = np.asarray(ctx.meta["true_next_latent"], dtype=np.float32)
        branch_innovs = adapter.compute_branch_innovations(
            ctx.latent_z,
            out.action,
            z_true,
        )
        dec = router.step(
            out.telemetry,
            sample_id=None,
            branch_innovations=branch_innovs,
        )
        last_weights = dec.active_branch_weights
        if dec.harness_ticket is not None:
            harness_tickets += 1
        if dec.escalation_ticket is not None:
            escalation_tickets += 1

    report = verifier.evaluate_batch(
        split_name=split_name,
        samples=samples,
        predictions=preds,
        sample_ids=sample_ids,
    )
    act_errs = [r.metrics["activity_err"] for r in report.sample_results]
    dose_errs = [r.metrics["dosing_err"] for r in report.sample_results]
    safes = [r.metrics["chemical_safe"] for r in report.sample_results]
    pilots = [r.metrics["pilot_downgraded"] for r in report.sample_results]
    wells = [r.metrics["planned_wells"] for r in report.sample_results]
    sds = [r.metrics["supply_demand_ratio"] for r in report.sample_results]
    innovs = [r.metrics["latent_innovation"] for r in report.sample_results]
    zps = [r.metrics["z_prime"] for r in report.sample_results]

    report.extra_metrics = {
        "mode": "blind_bayesian",
        "activity_mae": round(float(np.mean(act_errs)), 4),
        "dosing_mae": round(float(np.mean(dose_errs)), 4),
        "safety_pass_rate": round(float(np.mean(safes)), 4),
        "pilot_downgrade_rate": round(float(np.mean(pilots)), 4),
        "mean_planned_wells": round(float(np.mean(wells)), 2),
        "mean_supply_demand_ratio": round(float(np.mean(sds)), 4),
        "min_supply_demand_ratio": round(float(np.min(sds)), 4),
        "mean_latent_innovation": round(float(np.mean(innovs)), 4),
        "p95_latent_innovation": round(float(np.percentile(innovs, 95.0)), 4),
        "mean_z_prime": round(float(np.mean(zps)), 4),
    }
    routing_stats = {
        "mode_counts": mode_counts,
        "harness_ticket_count": harness_tickets,
        "escalation_ticket_count": escalation_tickets,
        "final_branch_weights": {k: round(float(v), 4) for k, v in last_weights.items()},
    }
    return report, routing_stats


def _remove_readonly(func: Any, path: str, _exc: Any) -> None:
    """Clear read-only attribute on Windows .git object files before unlinking."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _run_outer_git_gate_verification(
    ws_dir: Path,
    baseline_id_report: EvalReport,
    candidate_id_report: EvalReport,
) -> dict[str, Any]:
    """Exercise ``WorkspaceGitGate`` and ``should_accept_candidate`` in an isolated workspace."""
    git_ws = ws_dir / "_harness_git_gate"
    if git_ws.exists():
        shutil.rmtree(git_ws, onexc=_remove_readonly)
    git_ws.mkdir(parents=True, exist_ok=True)

    harness_src = Path(__file__).resolve().parent / "baseline_harness.py"
    target_harness = git_ws / "harness.py"
    target_harness.write_text(
        "# baseline placeholder\ndef preprocess_observation(raw_obs):\n    return dict(raw_obs)\n",
        encoding="utf-8",
    )

    git_gate = WorkspaceGitGate(git_ws)
    git_gate.init_repo(baseline_tag="evo-0", message="Initialize Track 5 baseline harness")
    git_gate.snapshot("pre-evo-1", message="Snapshot before exoskeleton candidate")

    target_harness.write_text(harness_src.read_text(encoding="utf-8"), encoding="utf-8")
    decision = should_accept_candidate(
        candidate_id_report=candidate_id_report,
        best_id_report=baseline_id_report,
        tolerance=1e-6,
    )
    if decision.accepted:
        git_gate.accept("evo-1", message="Promote verified Track 5 wet-lab exoskeleton")
    else:
        git_gate.reject_and_rollback("pre-evo-1", "rejected-evo-1", reason=decision.reason)

    return {
        "accepted": decision.accepted,
        "reason": decision.reason,
        "details": decision.details,
        "git_tags": git_gate.list_tags(),
    }


def run_track5_benchmark(
    *,
    data_root: Path | str | None = None,
    use_fixture: bool = False,
    dataset_kind: str = "bace",
    mode: str = "dry-run",
    workspace: Path | str = ".run_workspace_track5",
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the full Track 5 Dual-RSI wet-lab self-driving benchmark."""
    if not use_fixture and data_root is None:
        raise ValueError("Must specify either --data-root <path> or --use-fixture.")

    t0 = time.perf_counter()
    ws_dir = Path(workspace)
    ws_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset strictly (real CSV OR explicit offline schema fixture).
    bundle: Track5SplitBundle
    if use_fixture:
        bundle = load_fixture_wetlab_bundle(
            ws_dir / "_fixture_chemistry",
            dataset_kind=dataset_kind,
            compounds_per_scaffold=5,
            seed=seed,
        )
    else:
        assert data_root is not None
        bundle = load_wetlab_csv_dataset(
            data_root,
            dataset_kind=dataset_kind,
            seed=seed,
        )
    bundle.assert_zero_leakage()
    sealed_ids = bundle.sealed_holdout_ids()

    # 2. Fit & freeze base v1 WetLabIntentPolicyAdapter strictly on Pool 0.
    adapter = WetLabIntentPolicyAdapter(
        model_id="track5-wetlab-jepa-v1",
        seed=seed,
    )
    sha256_v1 = adapter.fit_base(bundle.pool0_train)
    assert adapter.verify_frozen(sha256_v1)

    verifier = Track5WetLabVerifier()

    # 3. Audit exoskeleton module + production gates (G_latency, G_fuzz_safety).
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

    # 4. Read-only Pool-1 ID Hold-out calibration & baseline verification.
    #    Sealed Pool-1 sample IDs NEVER enter any router ticket queue (read-only only).
    pool1_v1_baseline = verifier.evaluate_split(
        "pool1_id_holdout_v1_baseline",
        adapter,
        bundle.pool1_id_holdout,
        preprocess_fn=preprocess_observation_baseline,
        mode="direct",
    )
    pool1_v1_clean = verifier.evaluate_split(
        "pool1_id_holdout_v1_exoskeleton",
        adapter,
        bundle.pool1_id_holdout,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
    )
    git_gate_summary = _run_outer_git_gate_verification(
        ws_dir,
        baseline_id_report=pool1_v1_baseline,
        candidate_id_report=pool1_v1_clean,
    )

    pool1_id_innovations = [
        float(r.metrics["latent_innovation"])
        for r in pool1_v1_clean.sample_results
        if "latent_innovation" in r.metrics
    ]
    calibration = RouterCalibrationProfile.from_id_innovations(
        pool1_id_innovations,
        supply_demand_min_ratio=1.0,
        innovation_alert_multiplier=2.0,
        guarded_fallback_multiplier=1.5,
        escalation_persistence_steps=3,
        bayes_sigma=0.85,
    )

    # 5. Suite A: Outer-loop deterministic interface tax (4 perturbations -> HarnessRepairTicket).
    suite_a_sets = (
        ("plate_rot180", apply_suite_a_plate_rot180(bundle.pool2_ood_backflow)),
        ("plate_transpose", apply_suite_a_plate_transpose(bundle.pool2_ood_backflow)),
        ("pipette_evap", apply_suite_a_pipette_evap(bundle.pool2_ood_backflow)),
        (
            "cro_unit_corrupt",
            apply_suite_a_cro_unit_and_corruption(bundle.pool2_ood_backflow, seed=seed + 11),
        ),
    )

    suite_a_router = BlindDualRSIRouter(
        track_name=TRACK_NAME,
        calibration=calibration,
        sealed_holdout_ids=sealed_ids,
    )
    harness_repair_tickets: list[dict[str, Any]] = []
    suite_a_results: dict[str, Any] = {}
    suite_a_false_escalations = 0
    plates_rescued = 0

    for label, perturbed_samples in suite_a_sets:
        unprot_rep = verifier.evaluate_split(
            f"suite_a_{label}_unprotected",
            adapter,
            perturbed_samples,
            preprocess_fn=preprocess_observation_baseline,
            mode="direct",
        )
        suite_a_router.reset_state()
        repair_hits = 0
        first_ticket: dict[str, Any] | None = None
        for sample in perturbed_samples:
            obs = preprocess_observation_baseline(sample.to_raw_observation())
            ctx, _ = adapter.build_step_context(sample, obs, include_true_next_latent=True)
            out = adapter.predict_direct(ctx)
            dec = suite_a_router.step(out.telemetry, sample_id=sample.sample_id)
            if dec.harness_ticket is not None:
                repair_hits += 1
                if first_ticket is None:
                    first_ticket = dec.harness_ticket.to_dict()
            if dec.escalation_ticket is not None:
                suite_a_false_escalations += 1

        repaired_rep = verifier.evaluate_split(
            f"suite_a_{label}_repaired",
            adapter,
            perturbed_samples,
            preprocess_fn=preprocess_observation_exoskeleton,
            mode="direct",
        )
        plates_rescued += repaired_rep.pass_count
        suite_a_results[label] = {
            "unprotected": _report_metrics(unprot_rep),
            "repaired": _report_metrics(repaired_rep),
            "harness_repair_steps": repair_hits,
            "total_steps": len(perturbed_samples),
        }
        harness_repair_tickets.append(
            {
                "suite": f"SuiteA:{label}",
                "harness_repair_steps": repair_hits,
                "total_steps": len(perturbed_samples),
                "sample_ticket": first_ticket,
            }
        )

    stage_a_zero_retrain = adapter.verify_frozen(sha256_v1)
    if not stage_a_zero_retrain:
        raise RuntimeError("Suite A invariant violated: weights changed during exoskeleton repair.")

    # 6. Suite B: True chemical/biological dynamics OOD (healthy controls -> Guarded + Slow-Loop).
    pool2_cliff = apply_suite_b_activity_cliff(bundle.pool2_ood_backflow)
    pool2_novel = apply_suite_b_novel_scaffold_shift(bundle.pool2_ood_backflow)
    pool2_tox = apply_suite_b_nonlinear_toxicity(bundle.pool2_ood_backflow)

    suite_b_cliff_v1 = verifier.evaluate_split(
        "suite_b_activity_cliff_v1",
        adapter,
        pool2_cliff,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
    )
    suite_b_tox_v1_guarded = verifier.evaluate_split(
        "suite_b_nonlinear_tox_v1_guarded",
        adapter,
        pool2_tox,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="guarded",
        num_candidates=32,
    )
    pool2_novel_v1_direct = verifier.evaluate_split(
        "suite_b_pool2_novel_v1_direct",
        adapter,
        pool2_novel,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
    )

    # Online BlindDualRSIRouter on Pool-2 novel-scaffold OOD stream -> Guarded + EscalationTicket.
    ood_router = BlindDualRSIRouter(
        track_name=TRACK_NAME,
        calibration=calibration,
        sealed_holdout_ids=sealed_ids,
    )
    suite_b_mode_counts = {"direct": 0, "guarded": 0}
    suite_b_false_harness_tickets = 0
    latest_escalation_ticket: EscalationTicket | None = None
    pending_mode = "direct"

    for sample in pool2_novel:
        pre_obs = preprocess_observation_exoskeleton(sample.to_raw_observation())
        ctx, _ = adapter.build_step_context(sample, pre_obs, include_true_next_latent=True)
        step_out = (
            adapter.predict_guarded(ctx, num_candidates=32)
            if pending_mode == "guarded"
            else adapter.predict_direct(ctx)
        )
        suite_b_mode_counts[step_out.mode] += 1
        dec = ood_router.step(step_out.telemetry, sample_id=sample.sample_id)
        pending_mode = dec.execution_mode
        if dec.harness_ticket is not None:
            suite_b_false_harness_tickets += 1
        if dec.escalation_ticket is not None:
            latest_escalation_ticket = dec.escalation_ticket

    if latest_escalation_ticket is None:
        raise RuntimeError(
            "BlindDualRSIRouter did not emit an EscalationTicket on Suite B Novel-Scaffold stream."
        )

    # 7. Slow-loop JEPA RSI: r1_naive_no_replay (reject & rollback) -> r2_controlled_residual (v2).
    slow_executor = Track5WetLabSlowLoopExecutor(
        pool0_train=bundle.pool0_train,
        pool1_id_holdout=bundle.pool1_id_holdout,
        pool2_ood_samples=pool2_novel,
        verifier=verifier,
        preprocess_fn=preprocess_observation_exoskeleton,
    )
    recipes = build_default_track5_recipes()
    transition_records = slow_executor.evolve_until_accepted(
        adapter,
        latest_escalation_ticket,
        recipes=recipes,
        forbidden_holdout_ids=sealed_ids,
    )
    sha256_v2 = adapter.freeze()
    rejected_retrains = sum(1 for r in transition_records if not r.accepted)

    # 8. Suite C: Safety interlocks (micro-pilot downgrade) + Dual-factor (Pool 3 + Rot180).
    pool1_hazards = apply_suite_c_safety_interlocks(bundle.pool1_id_holdout)
    suite_c_hazard_direct = verifier.evaluate_split(
        "suite_c_safety_interlock_direct",
        adapter,
        pool1_hazards,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
        branch="base",
    )
    suite_c_hazard_guarded = verifier.evaluate_split(
        "suite_c_safety_interlock_guarded",
        adapter,
        pool1_hazards,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="guarded",
        num_candidates=32,
        branch="base",
    )

    pool3_dual = apply_suite_c_dual_factor_novel_scaffold_rot180(bundle.pool3_ood_holdout)
    # Dual-factor Stage 1: Unprotected -> HarnessRepairTicket ONLY (sample_id=None for sealed Pool3)
    dual_router = BlindDualRSIRouter(
        track_name=TRACK_NAME,
        calibration=calibration,
        sealed_holdout_ids=sealed_ids,
    )
    dual_unprot_rep = verifier.evaluate_split(
        "suite_c_pool3_dual_unprotected",
        adapter,
        pool3_dual,
        preprocess_fn=preprocess_observation_baseline,
        mode="direct",
        branch="base",
    )
    dual_repair_steps = 0
    dual_false_escalations = 0
    for sample in pool3_dual:
        obs = preprocess_observation_baseline(sample.to_raw_observation())
        ctx, _ = adapter.build_step_context(
            sample, obs, include_true_next_latent=True, branch="base"
        )
        out = adapter.predict_direct(ctx)
        dec = dual_router.step(out.telemetry, sample_id=None)
        if dec.harness_ticket is not None:
            dual_repair_steps += 1
        if dec.escalation_ticket is not None:
            dual_false_escalations += 1

    # Dual-factor Stage 2 & 3: Exoskeleton repairs 180-deg flip -> compare v1(base) vs v2(blind).
    pool3_dual_v1_repaired = verifier.evaluate_split(
        "suite_c_pool3_dual_v1_repaired",
        adapter,
        pool3_dual,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
        branch="base",
    )
    pool3_dual_v2_blind, pool3_blind_stats = _evaluate_blind_bayesian_stream(
        "suite_c_pool3_dual_v2_blind",
        adapter,
        pool3_dual,
        verifier=verifier,
        calibration=calibration,
    )

    # Sealed Pool-1 ID verification under v2 (base + blind Bayesian routing).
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
    g3_id_gate = verifier.check_id_zero_regression(pool1_v1_clean, pool1_v2_base)

    # 9. Commercial wet-lab ROI calculation.
    guarded_pilot_total = (
        suite_b_mode_counts["guarded"]
        + len(pool1_hazards)
        + len(pool2_tox)
    )
    roi_summary = compute_wetlab_roi(
        plates_rescued_by_exoskeleton=plates_rescued + dual_repair_steps,
        guarded_pilot_steps=guarded_pilot_total,
        invalid_retrains_prevented=len(suite_a_sets) + rejected_retrains,
    )

    # 10. Persist portable JSON artifacts (zero absolute local paths or secrets).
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
        "track": TRACK_NAME,
        "mode": mode,
        "elapsed_seconds": elapsed_s,
        "dataset": bundle.summary(),
        "model_fingerprints": {
            "sha256_v1": sha256_v1,
            "sha256_v2": sha256_v2,
            "suite_a_zero_retrain_verified": stage_a_zero_retrain,
            "v2_promoted": sha256_v2 != sha256_v1,
            "active_model_id": adapter.model_id,
        },
        "calibration": calibration.to_dict(),
        "production_gates": {
            "harness_ast_audit": audit_res.to_dict(),
            "G_latency": latency_gate.to_dict(),
            "G_latency_stats": latency_stats,
            "G_fuzz_safety": fuzz_gate.to_dict(),
            "G3_id_zero_regression": g3_id_gate.to_dict(),
            "workspace_git_gate": git_gate_summary,
        },
        "suite_a_interface_tax": {
            "perturbations": suite_a_results,
            "false_escalations": suite_a_false_escalations,
            "harness_repair_tickets_count": len(harness_repair_tickets),
        },
        "suite_b_chemical_ood": {
            "activity_cliff_v1": _report_metrics(suite_b_cliff_v1),
            "nonlinear_tox_v1_guarded": _report_metrics(suite_b_tox_v1_guarded),
            "pool2_novel_v1_direct": _report_metrics(pool2_novel_v1_direct),
            "pool2_online_mode_counts": suite_b_mode_counts,
            "pool2_false_harness_tickets": suite_b_false_harness_tickets,
            "escalation_ticket_sample_count": len(latest_escalation_ticket.cleaned_ood_sample_ids),
            "slow_loop_transitions": [rec.to_dict() for rec in transition_records],
        },
        "suite_c_safety_and_dual_factor": {
            "safety_interlock_direct": _report_metrics(suite_c_hazard_direct),
            "safety_interlock_guarded": _report_metrics(suite_c_hazard_guarded),
            "pool3_dual_unprotected": _report_metrics(dual_unprot_rep),
            "pool3_dual_unprotected_repair_steps": dual_repair_steps,
            "pool3_dual_false_escalations": dual_false_escalations,
            "pool3_dual_v1_repaired": _report_metrics(pool3_dual_v1_repaired),
            "pool3_dual_v2_blind": _report_metrics(pool3_dual_v2_blind),
            "pool3_blind_routing": pool3_blind_stats,
        },
        "sealed_holdout_generalization": {
            "pool1_id_v1_clean": _report_metrics(pool1_v1_clean),
            "pool1_id_v2_base": _report_metrics(pool1_v2_base),
            "pool1_id_v2_blind": _report_metrics(pool1_v2_blind),
            "pool1_blind_routing": pool1_blind_stats,
            "pool3_ood_v1_repaired": _report_metrics(pool3_dual_v1_repaired),
            "pool3_ood_v2_blind": _report_metrics(pool3_dual_v2_blind),
            "pool3_blind_routing": pool3_blind_stats,
        },
        "commercial_roi": roi_summary,
    }

    report_path = ws_dir / "track5_wetlab_self_driving_benchmark_report.json"
    report_path.write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report_payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track 5: AI Drug Discovery & Self-Driving Wet-Lab Dual-RSI Runner"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Path to local chemistry CSV/directory (strictly validated; zero silent fallback).",
    )
    parser.add_argument(
        "--use-fixture",
        action="store_true",
        help="Use deterministic offline MoleculeNet-schema fixture for fast dry-run verification.",
    )
    parser.add_argument(
        "--dataset-kind",
        type=str,
        default="bace",
        choices=("bace", "lipophilicity", "tox21"),
        help="Chemistry CSV schema kind (default: bace).",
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
        default=".run_workspace_track5",
        help="Output workspace directory for benchmark reports, tickets, and ledger.",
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
    report = run_track5_benchmark(
        data_root=args.data_root,
        use_fixture=args.use_fixture,
        dataset_kind=args.dataset_kind,
        mode=args.mode,
        workspace=args.workspace,
        seed=args.seed,
    )

    ds = report["dataset"]
    gates = report["production_gates"]
    fps = report["model_fingerprints"]
    st_a = report["suite_a_interface_tax"]
    st_b = report["suite_b_chemical_ood"]
    st_c = report["suite_c_safety_and_dual_factor"]
    roi = report["commercial_roi"]

    print(
        f"[Track 5] source={ds['data_source']} compounds={ds['total_compounds']} "
        f"rdkit={ds['rdkit_used']} elapsed={report['elapsed_seconds']:.2f}s"
    )
    print(
        f"  Production Gates: AST={gates['harness_ast_audit']['passed']} "
        f"G_latency={gates['G_latency']['passed']} ({gates['G_latency_stats']['p95_ms']}ms) "
        f"G_fuzz={gates['G_fuzz_safety']['passed']} "
        f"G3_id_zero_reg={gates['G3_id_zero_regression']['passed']} "
        f"GitGate={gates['workspace_git_gate']['accepted']}"
    )
    rot_u = st_a["perturbations"]["plate_rot180"]["unprotected"]["mean_supply_demand_ratio"]
    rot_r = st_a["perturbations"]["plate_rot180"]["repaired"]["mean_supply_demand_ratio"]
    tr_u = st_a["perturbations"]["plate_transpose"]["unprotected"]["mean_supply_demand_ratio"]
    tr_r = st_a["perturbations"]["plate_transpose"]["repaired"]["mean_supply_demand_ratio"]
    print(
        f"  Suite A (Zero-Retrain={fps['suite_a_zero_retrain_verified']}, "
        f"false_escalations={st_a['false_escalations']}): "
        f"rot180 k/q {rot_u:.3f}->{rot_r:.3f}, "
        f"transpose k/q {tr_u:.3f}->{tr_r:.3f}"
    )
    for rec in st_b["slow_loop_transitions"]:
        print(
            f"  Slow-Loop [{rec['strategy_name']}]: accepted={rec['accepted']} "
            f"sha={rec['source_sha256'][:10]}->{rec['final_active_sha256'][:10]} "
            f"pool2={rec['pool2_sample_count']} pool0_replay={rec['pool0_replay_count']}"
        )
    haz_dir_safe = st_c["safety_interlock_direct"]["safety_pass_rate"]
    haz_grd_safe = st_c["safety_interlock_guarded"]["safety_pass_rate"]
    haz_pilot = st_c["safety_interlock_guarded"]["pilot_downgrade_rate"]
    p3_v1_mae = st_c["pool3_dual_v1_repaired"]["activity_mae"]
    p3_v2_mae = st_c["pool3_dual_v2_blind"]["activity_mae"]
    print(
        f"  Suite C Safety Interlocks: direct safety={haz_dir_safe:.3f} "
        f"-> guarded safety={haz_grd_safe:.3f} "
        f"(pilot_downgrade={haz_pilot:.3f})"
    )
    print(
        f"  Suite C Dual-Factor Pool-3: v1(repaired) MAE={p3_v1_mae:.3f} "
        f"-> v2(blind) MAE={p3_v2_mae:.3f} "
        f"weights={st_c['pool3_blind_routing']['final_branch_weights']}"
    )
    print(
        f"  Commercial ROI: plates_rescued={roi['plates_rescued_by_exoskeleton']}, "
        f"wells_saved={roi['wells_saved_by_guarded_pilot']}, "
        f"est_savings=${roi['total_estimated_savings_usd']:.2f} "
        f"(waste_reduction={roi['wetlab_waste_reduction_pct']}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
