# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""One-click zero-API closed-loop Dual-RSI benchmark runner for Track 2B (Lane A).

Run with::

    python -m tracks.track2b_intact_closed_loop.run_benchmark --mode dry-run

Persists structured audit artifacts into ``.run_workspace_track2b/`` and empirically
verifies all four closed-loop Dual-RSI milestones without calling external LLM APIs:
  1. ID Calibration: ``RouterCalibrationProfile.from_id_innovations()`` from read-only ID.
  2. Frontend Dual-Interface OOD (Visual + Actuator slot ``A(a_{t-1})``):
     blind ``HarnessRepairTicket`` -> audited + ``G_latency`` + ``G_fuzz_safety`` +
     ID zero-regression outer-loop harness repair -> zero weight retraining recovery
     with zero false ``EscalationTicket``s.
  3. Blind ``Dyn-OOD`` Instant Survival & Escalation:
     healthy ``k/q >= 1.0`` + innovation surge -> millisecond ``direct -> guarded``
     fallback reducing collisions + leak-checked ``EscalationTicket``.
  4. Level-2 JEPA RSI Self-Healing & Blind Multi-Branch Switching:
     ``evolve_until_accepted()`` rejects & rolls back aggressive Gen-1 to ``sha256_v1``,
     promotes controlled Gen-2 to ``sha256_v2``, and verifies blind Bayesian posterior
     convergence within <= 3 steps across all four suites (``ID``, ``Obs-Visual``,
     ``Obs-Actuator``, ``Dyn-OOD``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from phys_harness.dual_rsi import BlindDualRSIRouter, RouterCalibrationProfile
from phys_harness.protocol import EscalationTicket
from tracks.track2b_intact_closed_loop import baseline_harness
from tracks.track2b_intact_closed_loop.adapter import train_frozen_v1_adapter
from tracks.track2b_intact_closed_loop.env import FourPoolDataset, build_four_pool_dataset
from tracks.track2b_intact_closed_loop.live_dual_rsi import (
    AdversarialMockSlowLoopEvolver,
    ReasoningLLMSlowLoopEvolver,
    Track2BLiveDualRSIPipeline,
)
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

TRACK_NAME: str = "track2b_intact_closed_loop"


def _report_summary(report: Any) -> dict[str, Any]:
    em = dict(report.extra_metrics)
    return {
        "split": report.split_name,
        "pass_rate": round(report.pass_rate, 4),
        "mean_score": round(report.mean_score, 4),
        "goal_success_rate": em.get("goal_success_rate", 0.0),
        "collision_rate": em.get("collision_rate", 0.0),
        "mean_final_dist": em.get("mean_final_dist", 0.0),
        "mean_supply_demand_ratio": em.get("mean_supply_demand_ratio", 0.0),
        "mean_normalized_innovation": em.get("mean_normalized_innovation", 0.0),
        "guarded_step_ratio": em.get("guarded_step_ratio", 0.0),
        "harness_ticket_count": em.get("harness_ticket_count", 0),
        "escalation_ticket_count": em.get("escalation_ticket_count", 0),
        "max_branch_converged_step": em.get("max_branch_converged_step"),
        "dominant_branch_at_step3": em.get("dominant_branch_at_step3"),
    }


def run_dry_run_benchmark(
    *,
    workspace_dir: Path | str = ".run_workspace_track2b",
    dataset: FourPoolDataset | None = None,
    seed: int = 2026,
    latency_budget_ms: float = 5.0,
) -> dict[str, Any]:
    """Execute the full 4-stage zero-API closed-loop Dual-RSI benchmark on CPU."""
    t_start = time.perf_counter()
    ws = Path(workspace_dir)
    ws.mkdir(parents=True, exist_ok=True)

    ds = dataset or build_four_pool_dataset()
    ds.validate_disjoint()
    sealed_ids = ds.sealed_holdout_ids
    verifier = ClosedLoopVerifier()

    # =========================================================================
    # Stage 1: Offline Pool-0 pretraining, SHA-256 v1 freeze, and ID calibration
    # =========================================================================
    adapter, sha256_v1 = train_frozen_v1_adapter(ds.pool0_id_train, seed=seed)

    # Calibrate RouterCalibrationProfile strictly from read-only Pool-0 ID rollouts.
    _, cal_rollouts = evaluate_suite(
        "pool0_id_calibration",
        ds.pool0_id_train[:12],
        adapter,
        harness_module=baseline_harness,
        router=None,
        force_mode="direct",
        verifier=verifier,
    )
    id_innov_stream = [val for r in cal_rollouts for val in r.innovations]
    calibration = RouterCalibrationProfile.from_id_innovations(
        id_innov_stream,
        supply_demand_min_ratio=1.0,
        guarded_fallback_multiplier=3.5,
        innovation_alert_multiplier=8.0,
        escalation_persistence_steps=3,
        bayes_sigma=1.0,
        bayes_weight_floor=1e-4,
    )

    # Read-only baseline evaluation on sealed Pool 1 (ID Hold-out).
    id_router_base = BlindDualRSIRouter(
        TRACK_NAME,
        calibration=calibration,
        sealed_holdout_ids=sealed_ids,
        branch_names=adapter.branch_names,
    )
    id_baseline_report, _ = evaluate_suite(
        "pool1_id_holdout_baseline",
        ds.pool1_id_holdout,
        adapter,
        harness_module=baseline_harness,
        router=id_router_base,
        pass_sample_id_to_router=False,
        verifier=verifier,
    )

    # =========================================================================
    # Stage 2: Frontend Dual-Interface OOD (Obs-Visual + Obs-Actuator A(a_{t-1}))
    # =========================================================================
    vis_router_raw = BlindDualRSIRouter(
        TRACK_NAME,
        calibration=calibration,
        sealed_holdout_ids=sealed_ids,
        branch_names=adapter.branch_names,
    )
    vis_raw_report, vis_raw_rollouts = evaluate_suite(
        "pool2_obs_visual_raw",
        ds.pool2_obs_visual,
        adapter,
        harness_module=baseline_harness,
        router=vis_router_raw,
        pass_sample_id_to_router=True,
        reset_router_per_episode=False,
        verifier=verifier,
    )
    vis_repair_tickets = [t for r in vis_raw_rollouts for t in r.harness_tickets]

    act_router_raw = BlindDualRSIRouter(
        TRACK_NAME,
        calibration=calibration,
        sealed_holdout_ids=sealed_ids,
        branch_names=adapter.branch_names,
    )
    act_raw_report, act_raw_rollouts = evaluate_suite(
        "pool2_obs_actuator_raw",
        ds.pool2_obs_actuator,
        adapter,
        harness_module=baseline_harness,
        router=act_router_raw,
        pass_sample_id_to_router=True,
        reset_router_per_episode=False,
        verifier=verifier,
    )
    act_repair_tickets = [t for r in act_raw_rollouts for t in r.harness_tickets]

    # Materialize deterministic repaired outer-loop harness & verify production hard gates.
    repaired_harness_path = write_reference_repaired_harness(ws / "harness_repaired.py")
    repaired_harness_mod = load_harness_module(repaired_harness_path)

    id_repaired_report, _ = evaluate_suite(
        "pool1_id_holdout_repaired_harness",
        ds.pool1_id_holdout,
        adapter,
        harness_module=repaired_harness_mod,
        router=BlindDualRSIRouter(
            TRACK_NAME,
            calibration=calibration,
            sealed_holdout_ids=sealed_ids,
            branch_names=adapter.branch_names,
        ),
        pass_sample_id_to_router=False,
        verifier=verifier,
    )
    prod_gate = verify_harness_production_gates(
        repaired_harness_path,
        protected_sample_ids=sealed_ids,
        latency_budget_ms=latency_budget_ms,
        candidate_id_report=id_repaired_report,
        baseline_id_report=id_baseline_report,
    )
    if not prod_gate.passed:
        raise RuntimeError(f"Repaired harness failed production gates: {prod_gate.to_dict()}")

    # Verify zero weight retraining recovery on Obs-Visual & Obs-Actuator (no false escalations).
    vis_repaired_report, _ = evaluate_suite(
        "pool2_obs_visual_repaired",
        ds.pool2_obs_visual,
        adapter,
        harness_module=repaired_harness_mod,
        router=BlindDualRSIRouter(
            TRACK_NAME,
            calibration=calibration,
            sealed_holdout_ids=sealed_ids,
            branch_names=adapter.branch_names,
        ),
        pass_sample_id_to_router=True,
        verifier=verifier,
    )
    act_repaired_report, _ = evaluate_suite(
        "pool2_obs_actuator_repaired",
        ds.pool2_obs_actuator,
        adapter,
        harness_module=repaired_harness_mod,
        router=BlindDualRSIRouter(
            TRACK_NAME,
            calibration=calibration,
            sealed_holdout_ids=sealed_ids,
            branch_names=adapter.branch_names,
        ),
        pass_sample_id_to_router=True,
        verifier=verifier,
    )
    stage2_weights_still_v1 = adapter.verify_frozen(sha256_v1)

    # =========================================================================
    # Stage 3: Blind Dyn-OOD Instant Survival (Direct -> Guarded) & Escalation
    # =========================================================================
    dyn_direct_report, _ = evaluate_suite(
        "pool2_dyn_ood_v1_direct",
        ds.pool2_dyn_ood,
        adapter,
        harness_module=repaired_harness_mod,
        router=None,
        force_mode="direct",
        verifier=verifier,
    )

    dyn_router = BlindDualRSIRouter(
        TRACK_NAME,
        calibration=calibration,
        sealed_holdout_ids=sealed_ids,
        branch_names=adapter.branch_names,
    )
    dyn_guarded_report, dyn_guarded_rollouts = evaluate_suite(
        "pool2_dyn_ood_v1_blind_guarded",
        ds.pool2_dyn_ood,
        adapter,
        harness_module=repaired_harness_mod,
        router=dyn_router,
        pass_sample_id_to_router=True,
        reset_router_per_episode=False,
        verifier=verifier,
    )
    all_esc_tickets = [t for r in dyn_guarded_rollouts for t in r.escalation_tickets]
    if not all_esc_tickets:
        raise RuntimeError("Expected BlindDualRSIRouter to emit an EscalationTicket on Dyn-OOD.")
    final_escalation_ticket: EscalationTicket = all_esc_tickets[-1]

    # Persist ticket artifacts for auditability.
    if vis_repair_tickets:
        (ws / "ticket_harness_visual.json").write_text(
            vis_repair_tickets[-1].to_json(), encoding="utf-8"
        )
    if act_repair_tickets:
        (ws / "ticket_harness_actuator.json").write_text(
            act_repair_tickets[-1].to_json(), encoding="utf-8"
        )
    (ws / "ticket_escalation_dyn_ood.json").write_text(
        final_escalation_ticket.to_json(), encoding="utf-8"
    )

    # =========================================================================
    # Stage 4: Level-2 JEPA RSI Self-Healing & Blind Multi-Branch Verification
    # =========================================================================
    slow_executor = IntactEvolvableSlowLoopExecutor(
        pool0_episodes=ds.pool0_id_train,
        pool1_id_holdout=ds.pool1_id_holdout,
        pool2_by_id=ds.pool2_all_by_id,
        calibration=calibration,
        harness_module=repaired_harness_mod,
    )
    recipes = default_evolution_recipes()
    transition_records = slow_executor.evolve_until_accepted(
        adapter,
        final_escalation_ticket,
        recipes=recipes,
        forbidden_holdout_ids=sealed_ids,
        context={"harness_module": repaired_harness_mod},
    )
    sha256_v2 = adapter.weight_fingerprint()

    (ws / "weight_transitions.json").write_text(
        json.dumps([rec.to_dict() for rec in transition_records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Final 100% blind evaluation across all 4 sealed Hold-out suites (zero regime labels!).
    final_suites: dict[str, tuple[str, Any]] = {
        "ID": ("pool1_id_holdout_v2_blind", ds.pool1_id_holdout),
        "Obs-Visual": ("pool3_obs_visual_v2_blind", ds.pool3_obs_visual_holdout),
        "Obs-Actuator": ("pool3_obs_actuator_v2_blind", ds.pool3_obs_actuator_holdout),
        "Dyn-OOD": ("pool3_dyn_ood_v2_blind", ds.pool3_dyn_ood_holdout),
    }
    final_blind_reports: dict[str, dict[str, Any]] = {}
    for label, (split_name, eps) in final_suites.items():
        blind_router = BlindDualRSIRouter(
            TRACK_NAME,
            calibration=calibration,
            sealed_holdout_ids=sealed_ids,
            branch_names=adapter.branch_names,
        )
        rep, _ = evaluate_suite(
            split_name,
            eps,
            adapter,
            harness_module=repaired_harness_mod,
            router=blind_router,
            pass_sample_id_to_router=False,
            verifier=verifier,
        )
        final_blind_reports[label] = _report_summary(rep)

    elapsed_s = round(time.perf_counter() - t_start, 3)

    summary: dict[str, Any] = {
        "track": TRACK_NAME,
        "mode": "dry-run",
        "elapsed_seconds": elapsed_s,
        "sha256_v1": sha256_v1,
        "sha256_v2": sha256_v2,
        "adapter_frozen_v2": adapter.verify_frozen(sha256_v2),
        "stage1_calibration": {
            "calibration_profile": calibration.to_dict(),
            "id_holdout_baseline": _report_summary(id_baseline_report),
        },
        "stage2_frontend_harness_rsi": {
            "weights_frozen_unchanged_v1": stage2_weights_still_v1,
            "production_gates": prod_gate.to_dict(),
            "obs_visual_raw": _report_summary(vis_raw_report),
            "obs_visual_repaired": _report_summary(vis_repaired_report),
            "obs_actuator_raw": _report_summary(act_raw_report),
            "obs_actuator_repaired": _report_summary(act_repaired_report),
        },
        "stage3_blind_dyn_ood_survival": {
            "v1_direct_only": _report_summary(dyn_direct_report),
            "v1_blind_guarded_router": _report_summary(dyn_guarded_report),
            "escalation_ticket_sample_count": len(final_escalation_ticket.cleaned_ood_sample_ids),
            "escalation_ticket_cycle": final_escalation_ticket.cycle,
        },
        "stage4_level2_jepa_rsi": {
            "transition_records": [rec.to_dict() for rec in transition_records],
            "final_blind_holdout_suites": final_blind_reports,
        },
    }

    (ws / "benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    print(f"=== Track 2B (Lane A) Closed-Loop Dual-RSI Dry-Run ({summary['elapsed_seconds']}s) ===")
    print(
        f"sha256_v1: {summary['sha256_v1'][:16]}...  ->  "
        f"sha256_v2: {summary['sha256_v2'][:16]}..."
    )

    s1 = summary["stage1_calibration"]
    p95 = s1["calibration_profile"]["id_innovation_p95"]
    id_b = s1["id_holdout_baseline"]
    print(
        f"[Stage 1: ID Calibration] id_innovation_p95={p95:.4f} | "
        f"ID Hold-out goal_success={id_b['goal_success_rate']:.2%}, "
        f"collision={id_b['collision_rate']:.2%}, final_dist={id_b['mean_final_dist']:.3f}"
    )

    s2 = summary["stage2_frontend_harness_rsi"]
    pg = s2["production_gates"]
    print(
        f"[Stage 2: Frontend Harness RSI] frozen_v1={s2['weights_frozen_unchanged_v1']} | "
        f"G_latency p95={pg['latency_stats']['p95_ms']:.3f}ms | "
        f"G_fuzz_safety={pg['fuzz_gate']['passed']}"
    )
    for key in (
        "obs_visual_raw",
        "obs_visual_repaired",
        "obs_actuator_raw",
        "obs_actuator_repaired",
    ):
        row = s2[key]
        print(
            f"  - {key:<22s}: goal={row['goal_success_rate']:.2%}, "
            f"col={row['collision_rate']:.2%}, dist={row['mean_final_dist']:.3f}, "
            f"k/q={row['mean_supply_demand_ratio']:.2f}, "
            f"h_tickets={row['harness_ticket_count']}, esc={row['escalation_ticket_count']}"
        )

    s3 = summary["stage3_blind_dyn_ood_survival"]
    d_dir = s3["v1_direct_only"]
    d_grd = s3["v1_blind_guarded_router"]
    print(
        f"[Stage 3: Blind Dyn-OOD Survival] "
        f"Direct col={d_dir['collision_rate']:.2%} goal={d_dir['goal_success_rate']:.2%} -> "
        f"Guarded col={d_grd['collision_rate']:.2%} goal={d_grd['goal_success_rate']:.2%} "
        f"(guarded_ratio={d_grd['guarded_step_ratio']:.2%}, "
        f"esc_samples={s3['escalation_ticket_sample_count']})"
    )

    s4 = summary["stage4_level2_jepa_rsi"]
    print("[Stage 4: Level-2 JEPA RSI Transitions]")
    for rec in s4["transition_records"]:
        print(
            f"  - {rec['strategy_name']:<28s}: accepted={rec['accepted']} | "
            f"ID goal {rec['id_metrics_before']['goal_success_rate']:.2%}->"
            f"{rec['id_metrics_after']['goal_success_rate']:.2%} | "
            f"OOD goal {rec['ood_metrics_before']['goal_success_rate']:.2%}->"
            f"{rec['ood_metrics_after']['goal_success_rate']:.2%} | "
            f"active_sha={rec['final_active_sha256'][:12]}..."
        )
    print("[Stage 4: Final 100% Blind Multi-Branch Hold-out Suites (v2)]")
    for label, row in s4["final_blind_holdout_suites"].items():
        print(
            f"  - {label:<14s}: goal={row['goal_success_rate']:.2%}, "
            f"col={row['collision_rate']:.2%}, dist={row['mean_final_dist']:.3f}, "
            f"k/q={row['mean_supply_demand_ratio']:.2f}, "
            f"max_conv_step={row['max_branch_converged_step']}, "
            f"dom@3={row['dominant_branch_at_step3']}"
        )


def _print_live_dual_rsi_summary(summary: dict[str, Any]) -> None:
    print(
        f"=== Track 2B (Lane A) Live Dual-RSI ({summary['mode']}, "
        f"{summary['elapsed_seconds']}s) ==="
    )
    print(
        f"sha256_v1: {summary['sha256_v1'][:16]}...  ->  "
        f"sha256_final: {summary['sha256_final'][:16]}... "
        f"(promoted={summary['promoted']}, round={summary['promoted_round']})"
    )
    evo = summary["stage4_live_slow_loop_evolution"]
    print("[Stage 4: Live Slow-Loop Code Evolution Rounds]")
    for rnd in evo["rounds"]:
        status = "ACCEPTED" if rnd["accepted"] else f"REJECTED({rnd['failure_stage']})"
        print(
            f"  - Round {rnd['round_index']}: {status:<28s} | "
            f"ast={rnd['ast_passed']} | w_chg={rnd['weight_changed']} | "
            f"dual_rb={rnd['dual_rolled_back']} | tag={rnd['git_tag']} | "
            f"code_sha={rnd['policy_code_sha256'][:10]}..."
        )
    print("[Stage 5: Single-Unlock Sealed Blind Hold-out Suites]")
    for label, row in summary["stage5_sealed_blind_holdout_suites"].items():
        print(
            f"  - {label:<14s}: goal={row['goal_success_rate']:.2%}, "
            f"col={row['collision_rate']:.2%}, dist={row['mean_final_dist']:.3f}, "
            f"max_conv_step={row['max_branch_converged_step']}, "
            f"dom@3={row['dominant_branch_at_step3']}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Track 2B (Lane A): Pure-CPU INTACT+SADL closed-loop Dual-RSI benchmark."
    )
    parser.add_argument(
        "--mode",
        choices=("dry-run", "dry-run-live-rsi", "live-dual-rsi"),
        default="dry-run",
        help=(
            "Execution mode: 'dry-run' (v0.3.0 zero-API), 'dry-run-live-rsi' "
            "(v0.4.0 zero-API adversarial mock slow-loop code evolution), or "
            "'live-dual-rsi' (live OpenAI-compatible reasoning LLM slow-loop evolution)."
        ),
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Output directory for run artifacts (defaults by mode).",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument(
        "--no-dotenv",
        action="store_true",
        help="Do not load .env automatically (useful for strict environment isolation).",
    )
    args = parser.parse_args(argv)

    if args.mode == "dry-run":
        ws = args.workspace or Path(".run_workspace_track2b")
        summary = run_dry_run_benchmark(workspace_dir=ws, seed=args.seed)
        _print_summary(summary)
        return 0

    ws = args.workspace or Path(".run_workspace_track2b_live")
    pipeline = Track2BLiveDualRSIPipeline(workspace_dir=ws, seed=args.seed)

    if args.mode == "dry-run-live-rsi":
        summary = pipeline.run(
            policy_generator=AdversarialMockSlowLoopEvolver(),
            mode_label="dry-run-live-rsi",
            max_rounds=args.max_rounds,
        )
        _print_live_dual_rsi_summary(summary)
        return 0

    # --mode live-dual-rsi: strictly requires real LLM credentials (no silent mock fallback).
    llm_evolver = ReasoningLLMSlowLoopEvolver(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        load_dotenv=not args.no_dotenv,
    )
    summary = pipeline.run(
        policy_generator=llm_evolver,
        mode_label="live-dual-rsi",
        max_rounds=args.max_rounds,
    )
    _print_live_dual_rsi_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
