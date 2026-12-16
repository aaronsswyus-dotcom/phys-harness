# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Fast pure-CPU unit tests for Track 5: AI drug discovery & self-driving wet-labs."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from phys_harness.audit import HarnessAuditor, HookCall
from phys_harness.dual_rsi import BlindDualRSIRouter, RouterCalibrationProfile
from phys_harness.intent_adapter import IntentStepContext
from tracks.track5_wetlab_self_driving import data_pipeline as dp
from tracks.track5_wetlab_self_driving.adapter import (
    OOD_CHEM_BRANCH_NAME,
    PILOT_MAX_WELLS,
    WetLabIntentPolicyAdapter,
)
from tracks.track5_wetlab_self_driving.baseline_harness import (
    preprocess_observation_baseline,
    preprocess_observation_exoskeleton,
)
from tracks.track5_wetlab_self_driving.data_pipeline import (
    Track5SplitBundle,
    build_wetlab_schema_fixture,
    extract_murcko_scaffold,
    featurize_smiles,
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
    sanity_check_d4_uniqueness,
)
from tracks.track5_wetlab_self_driving.run_benchmark import main as run_cli_main
from tracks.track5_wetlab_self_driving.slow_loop import (
    STRATEGY_CONTROLLED_RESIDUAL,
    STRATEGY_NAIVE_NO_REPLAY,
    Track5WetLabSlowLoopExecutor,
    build_default_track5_recipes,
)
from tracks.track5_wetlab_self_driving.verifier import Track5WetLabVerifier


@pytest.fixture(scope="module")
def shared_fixture_bundle(tmp_path_factory: pytest.TempPathFactory) -> Track5SplitBundle:
    root = tmp_path_factory.mktemp("track5_fixture")
    return load_fixture_wetlab_bundle(
        root,
        dataset_kind="bace",
        compounds_per_scaffold=5,
        seed=42,
    )


@pytest.fixture(scope="module")
def fitted_v1_adapter(shared_fixture_bundle: Track5SplitBundle) -> WetLabIntentPolicyAdapter:
    adapter = WetLabIntentPolicyAdapter(seed=42)
    adapter.fit_base(shared_fixture_bundle.pool0_train)
    return adapter


def test_four_pool_dual_axis_scaffold_and_batch_zero_leakage(
    shared_fixture_bundle: Track5SplitBundle,
) -> None:
    """All 4 pools must be pairwise disjoint across sample_id, scaffold_id, and batch_id."""
    shared_fixture_bundle.assert_zero_leakage()
    assert (
        shared_fixture_bundle.sealed_holdout_ids()
        == shared_fixture_bundle.forbidden_holdout_ids()
    )

    pools = [
        shared_fixture_bundle.pool0_train,
        shared_fixture_bundle.pool1_id_holdout,
        shared_fixture_bundle.pool2_ood_backflow,
        shared_fixture_bundle.pool3_ood_holdout,
    ]
    for getter in (lambda r: r.sample_id, lambda r: r.scaffold_id, lambda r: r.batch_id):
        sets = [{getter(r) for r in p} for p in pools]
        for i in range(len(sets)):
            assert len(sets[i]) >= 1
            for j in range(i + 1, len(sets)):
                assert sets[i].isdisjoint(sets[j])

    # Deliberate Pool-0 -> Pool-1 leakage must be caught loudly.
    leaked = Track5SplitBundle(
        pool0_train=shared_fixture_bundle.pool0_train,
        pool1_id_holdout=[shared_fixture_bundle.pool0_train[0]],
        pool2_ood_backflow=shared_fixture_bundle.pool2_ood_backflow,
        pool3_ood_holdout=shared_fixture_bundle.pool3_ood_holdout,
        data_source="leaked",
        dataset_kind="bace",
        rdkit_used=False,
        total_compounds=10,
    )
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        leaked.assert_zero_leakage()


def test_real_csv_missing_or_bad_columns_raises_without_silent_fallback(tmp_path: Path) -> None:
    """Missing CSV raises FileNotFoundError; missing required columns raise KeyError."""
    with pytest.raises(FileNotFoundError):
        load_wetlab_csv_dataset(tmp_path / "nonexistent_dir", dataset_kind="bace")

    bad_csv = tmp_path / "bace.csv"
    bad_csv.write_text("CID,wrong_smiles_col,pIC50\nC1,c1ccccc1,6.5\n", encoding="utf-8")
    with pytest.raises(KeyError, match="mol"):
        load_wetlab_csv_dataset(tmp_path, dataset_kind="bace")

    # Verify Lipophilicity and Tox21 official schemas parse cleanly when valid.
    for kind in ("lipophilicity", "tox21"):
        sub = build_wetlab_schema_fixture(tmp_path / f"fix_{kind}", dataset_kind=kind, seed=7)
        bundle = load_wetlab_csv_dataset(sub, dataset_kind=kind, seed=7)
        bundle.assert_zero_leakage()


def test_rdkit_import_error_deterministic_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """When RDKit is absent (ImportError), scaffold & fingerprint fallback stay deterministic."""
    monkeypatch.setattr(dp, "_try_import_rdkit", lambda: None)
    smiles_a = "c1ccc2ncncc2c1F"
    smiles_b = "c1ccc2ncncc2c1Cl"
    smiles_c = "O=S(=O)(Nc1ccccc1)c2ccccc2"

    scaf_a1 = extract_murcko_scaffold(smiles_a)
    scaf_a2 = extract_murcko_scaffold(smiles_a, force_fallback=True)
    scaf_b = extract_murcko_scaffold(smiles_b)
    scaf_c = extract_murcko_scaffold(smiles_c)

    assert scaf_a1 == scaf_a2
    assert scaf_a1.startswith("fallback_scaf_")
    # Same quinazoline core with different terminal halogen shares fallback scaffold!
    assert scaf_a1 == scaf_b
    assert scaf_a1 != scaf_c

    feat_1 = featurize_smiles(smiles_a)
    feat_2 = featurize_smiles(smiles_a, force_fallback=True)
    assert feat_1.shape == (dp.MOL_FEAT_DIM,)
    assert np.all(np.isfinite(feat_1))
    assert np.allclose(feat_1, feat_2)


def test_causal_history_anti_leakage_enforcement(
    shared_fixture_bundle: Track5SplitBundle,
    fitted_v1_adapter: WetLabIntentPolicyAdapter,
) -> None:
    """Adapter must reject future/current step index, duplicates, target ID, or missing meta."""
    sample = shared_fixture_bundle.pool1_id_holdout[dp.HISTORY_STEPS]
    pre_obs = preprocess_observation_exoskeleton(sample.to_raw_observation())
    valid_ctx, _ = fitted_v1_adapter.build_step_context(sample, pre_obs)

    # First record of every pool must have strictly empty causal history (no self-leakage).
    first_rec = shared_fixture_bundle.pool1_id_holdout[0]
    assert first_rec.step_idx == 0
    assert first_rec.history_indices == ()
    assert first_rec.history_action_ids == ()
    assert first_rec.action_history.shape == (0, dp.ACTION_DIM)
    first_ctx, _ = fitted_v1_adapter.build_step_context(
        first_rec, preprocess_observation_exoskeleton(first_rec.to_raw_observation())
    )
    assert fitted_v1_adapter.predict_direct(first_ctx).mode == "direct"

    out_direct = fitted_v1_adapter.predict_direct(valid_ctx)
    out_guarded = fitted_v1_adapter.predict_guarded(valid_ctx, num_candidates=16)
    assert out_direct.mode == "direct"
    assert out_guarded.mode == "guarded"
    assert out_guarded.candidate_count == 16

    # Current/future index leakage (idx == step_idx).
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
        fitted_v1_adapter.predict_direct(bad_future)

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
        fitted_v1_adapter.predict_guarded(bad_target_id, num_candidates=8)

    # Missing causal metadata entirely.
    missing_meta = IntentStepContext(
        latent_z=valid_ctx.latent_z,
        intent_m=valid_ctx.intent_m,
        action_history=valid_ctx.action_history,
        meta={},
    )
    with pytest.raises(ValueError, match="Causal audit metadata"):
        fitted_v1_adapter.predict_direct(missing_meta)


def test_auditor_latency_and_fuzz_safety_production_gates(
    shared_fixture_bundle: Track5SplitBundle,
) -> None:
    """HarnessAuditor, G_latency (<=5ms), and G_fuzz_safety pass exoskeleton & block defects."""
    verifier = Track5WetLabVerifier(latency_budget_ms=5.0)
    sample_obs = shared_fixture_bundle.pool0_train[0].to_raw_observation()

    auditor = HarnessAuditor()
    harness_file = (
        Path(__file__).resolve().parents[1]
        / "tracks"
        / "track5_wetlab_self_driving"
        / "baseline_harness.py"
    )
    audit_res = auditor.check_contract(
        harness_file,
        required_hooks=("preprocess_observation",),
        synthetic_inputs={"preprocess_observation": HookCall(args=(sample_obs,))},
        protected_sample_ids=shared_fixture_bundle.sealed_holdout_ids(),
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

    # Slow hook must be rejected by G_latency.
    def slow_hook(obs: dict) -> dict:
        time.sleep(0.008)
        return preprocess_observation_exoskeleton(obs)

    slow_res, _ = verifier.evaluate_latency_gate(
        slow_hook, sample_obs, budget_ms=5.0, warmup_runs=0, timed_runs=3
    )
    assert not slow_res.passed

    # Unprotected baseline must fail G_fuzz_safety.
    bad_fuzz = verifier.evaluate_fuzz_safety_gate(preprocess_observation_baseline)
    assert not bad_fuzz.passed


def test_suite_a_interface_tax_exoskeleton_recovery_with_zero_retraining(
    shared_fixture_bundle: Track5SplitBundle,
    fitted_v1_adapter: WetLabIntentPolicyAdapter,
) -> None:
    """Suite A (rot180, transpose, pipette+evap, CRO/NaN): HarnessRepairTicket, zero retrain."""
    assert sanity_check_d4_uniqueness(seed=42)
    verifier = Track5WetLabVerifier()
    sha_v1 = fitted_v1_adapter.freeze()
    sealed_ids = shared_fixture_bundle.sealed_holdout_ids()

    router = BlindDualRSIRouter(
        track_name="track5_suite_a_test",
        calibration=RouterCalibrationProfile(
            supply_demand_min_ratio=1.0,
            id_innovation_p95=0.12,
        ),
        sealed_holdout_ids=sealed_ids,
    )

    suites = (
        apply_suite_a_plate_rot180(shared_fixture_bundle.pool2_ood_backflow),
        apply_suite_a_plate_transpose(shared_fixture_bundle.pool2_ood_backflow),
        apply_suite_a_pipette_evap(shared_fixture_bundle.pool2_ood_backflow),
        apply_suite_a_cro_unit_and_corruption(shared_fixture_bundle.pool2_ood_backflow, seed=77),
    )

    for perturbed in suites:
        unprot = verifier.evaluate_split(
            "unprotected",
            fitted_v1_adapter,
            perturbed,
            preprocess_fn=preprocess_observation_baseline,
        )
        repaired = verifier.evaluate_split(
            "repaired",
            fitted_v1_adapter,
            perturbed,
            preprocess_fn=preprocess_observation_exoskeleton,
        )

        assert unprot.extra_metrics["mean_supply_demand_ratio"] < 1.0

        router.reset_state()
        repair_hits = 0
        false_escalations = 0
        for sample in perturbed:
            obs = preprocess_observation_baseline(sample.to_raw_observation())
            ctx, _ = fitted_v1_adapter.build_step_context(sample, obs)
            out = fitted_v1_adapter.predict_direct(ctx)
            dec = router.step(out.telemetry, sample_id=sample.sample_id)
            if dec.harness_ticket is not None:
                repair_hits += 1
            if dec.escalation_ticket is not None:
                false_escalations += 1
        assert repair_hits == len(perturbed)
        assert false_escalations == 0

        assert repaired.extra_metrics["mean_supply_demand_ratio"] >= 1.0
        assert repaired.extra_metrics["mean_z_prime"] >= 0.50
        assert fitted_v1_adapter.verify_frozen(sha_v1)


def test_suite_b_and_c_guarded_slow_loop_rollback_promote_and_dual_factor(
    shared_fixture_bundle: Track5SplitBundle,
    fitted_v1_adapter: WetLabIntentPolicyAdapter,
) -> None:
    """Suite B + Suite C: safety interlocks, naive rollback, v2 promotion & Pool-3 dual-factor."""
    adapter = fitted_v1_adapter.clone()
    sha_v1 = adapter.freeze()
    verifier = Track5WetLabVerifier()
    sealed_ids = shared_fixture_bundle.sealed_holdout_ids()

    # Calibrate router strictly from read-only Pool-1 ID innovations.
    pool1_clean = verifier.evaluate_split(
        "pool1_clean",
        adapter,
        shared_fixture_bundle.pool1_id_holdout,
        preprocess_fn=preprocess_observation_exoskeleton,
    )
    cal = RouterCalibrationProfile.from_id_innovations(
        [r.metrics["latent_innovation"] for r in pool1_clean.sample_results],
        supply_demand_min_ratio=1.0,
        innovation_alert_multiplier=2.0,
        guarded_fallback_multiplier=1.5,
        escalation_persistence_steps=3,
    )

    # Suite B perturbations maintain healthy k/q >= 1.0 and elevated latent innovation.
    pool2_cliff = apply_suite_b_activity_cliff(shared_fixture_bundle.pool2_ood_backflow)
    pool2_novel = apply_suite_b_novel_scaffold_shift(shared_fixture_bundle.pool2_ood_backflow)
    pool2_tox = apply_suite_b_nonlinear_toxicity(shared_fixture_bundle.pool2_ood_backflow)

    for b_split in (pool2_cliff, pool2_novel, pool2_tox):
        rep = verifier.evaluate_split(
            "suite_b_check",
            adapter,
            b_split,
            preprocess_fn=preprocess_observation_exoskeleton,
        )
        assert rep.extra_metrics["mean_supply_demand_ratio"] >= 1.0
        assert rep.extra_metrics["mean_latent_innovation"] > cal.id_innovation_p95 * 2.0

    # Blind router must reject sealed holdout IDs loudly.
    router = BlindDualRSIRouter(
        track_name="track5_suite_b_test",
        calibration=cal,
        sealed_holdout_ids=sealed_ids,
    )
    sample0 = pool2_novel[0]
    ctx0, _ = adapter.build_step_context(
        sample0, preprocess_observation_exoskeleton(sample0.to_raw_observation())
    )
    out0 = adapter.predict_direct(ctx0)
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        router.step(out0.telemetry, sample_id=next(iter(sealed_ids)))

    # Online Pool-2 novel-scaffold stream switches to guarded and emits EscalationTicket.
    ticket = None
    guarded_steps = 0
    for sample in pool2_novel:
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

    # Slow-loop evolution: r1_naive_no_replay rejected & rolled back -> r2_controlled promoted.
    executor = Track5WetLabSlowLoopExecutor(
        pool0_train=shared_fixture_bundle.pool0_train,
        pool1_id_holdout=shared_fixture_bundle.pool1_id_holdout,
        pool2_ood_samples=pool2_novel,
        verifier=verifier,
        preprocess_fn=preprocess_observation_exoskeleton,
    )
    records = executor.evolve_until_accepted(
        adapter,
        ticket,
        recipes=build_default_track5_recipes(),
        forbidden_holdout_ids=sealed_ids,
    )
    assert len(records) == 2
    rec_naive, rec_ctrl = records[0], records[1]

    assert rec_naive.strategy_name == STRATEGY_NAIVE_NO_REPLAY
    assert not rec_naive.accepted
    assert rec_naive.pool0_replay_count == 0
    assert rec_naive.final_active_sha256 == sha_v1

    assert rec_ctrl.strategy_name == STRATEGY_CONTROLLED_RESIDUAL
    assert rec_ctrl.accepted
    assert rec_ctrl.pool0_replay_count == len(shared_fixture_bundle.pool0_train)
    assert rec_ctrl.pool2_sample_count == len(ticket.cleaned_ood_sample_ids)
    sha_v2 = rec_ctrl.final_active_sha256
    assert sha_v2 != sha_v1
    assert adapter.verify_frozen(sha_v2)
    assert adapter.has_residual_branch(OOD_CHEM_BRANCH_NAME)

    # Suite C1: Safety interlocks (DMSO / volume / reagent incompatibility) + micro-pilot downgrade.
    hazards = apply_suite_c_safety_interlocks(shared_fixture_bundle.pool1_id_holdout)
    haz_direct = verifier.evaluate_split(
        "haz_direct",
        adapter,
        hazards,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="direct",
        branch="base",
    )
    haz_guarded = verifier.evaluate_split(
        "haz_guarded",
        adapter,
        hazards,
        preprocess_fn=preprocess_observation_exoskeleton,
        mode="guarded",
        branch="base",
    )
    assert haz_direct.extra_metrics["safety_pass_rate"] < 0.5
    assert haz_guarded.extra_metrics["safety_pass_rate"] == 1.0
    assert haz_guarded.extra_metrics["pilot_downgrade_rate"] == 1.0
    assert haz_guarded.extra_metrics["mean_planned_wells"] <= PILOT_MAX_WELLS

    # Suite C2: Dual-factor (Pool 3 novel scaffold + Plate 180-deg flip).
    pool3_dual = apply_suite_c_dual_factor_novel_scaffold_rot180(
        shared_fixture_bundle.pool3_ood_holdout
    )
    p3_unprot = verifier.evaluate_split(
        "p3_dual_unprot",
        adapter,
        pool3_dual,
        preprocess_fn=preprocess_observation_baseline,
        branch="base",
    )
    assert p3_unprot.extra_metrics["mean_supply_demand_ratio"] < 1.0

    p3_v1_rep = verifier.evaluate_split(
        "p3_dual_v1_repaired",
        adapter,
        pool3_dual,
        preprocess_fn=preprocess_observation_exoskeleton,
        branch="base",
    )
    p3_v2_rep = verifier.evaluate_split(
        "p3_dual_v2_repaired",
        adapter,
        pool3_dual,
        preprocess_fn=preprocess_observation_exoskeleton,
        branch=OOD_CHEM_BRANCH_NAME,
    )
    assert p3_v1_rep.extra_metrics["mean_supply_demand_ratio"] >= 1.0
    assert p3_v2_rep.extra_metrics["activity_mae"] < 0.40 * p3_v1_rep.extra_metrics["activity_mae"]


def test_cli_fixture_dry_run_end_to_end(tmp_path: Path) -> None:
    """CLI --use-fixture --mode dry-run writes all 4 portable JSON artifacts & ROI metrics."""
    ws = tmp_path / "ws_track5"
    rc = run_cli_main(
        ["--use-fixture", "--mode", "dry-run", "--workspace", str(ws), "--seed", "42"]
    )
    assert rc == 0

    report_path = ws / "track5_wetlab_self_driving_benchmark_report.json"
    repair_path = ws / "harness_repair_tickets.json"
    esc_path = ws / "escalation_ticket.json"
    ledger_path = ws / "weight_transition_ledger.json"

    for p in (report_path, repair_path, esc_path, ledger_path):
        assert p.is_file(), f"Missing artifact: {p.name}"
        raw_txt = p.read_text(encoding="utf-8")
        # Ensure zero local Windows/POSIX absolute paths leak into JSON reports.
        assert "C:\\Users\\" not in raw_txt
        assert "C:/Users/" not in raw_txt

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    gates = payload["production_gates"]
    assert gates["harness_ast_audit"]["passed"] is True
    assert gates["G_latency"]["passed"] is True
    assert gates["G_fuzz_safety"]["passed"] is True
    assert gates["G3_id_zero_regression"]["passed"] is True
    assert gates["workspace_git_gate"]["accepted"] is True

    fps = payload["model_fingerprints"]
    assert fps["suite_a_zero_retrain_verified"] is True
    assert fps["v2_promoted"] is True

    assert payload["suite_a_interface_tax"]["false_escalations"] == 0
    assert payload["suite_b_chemical_ood"]["pool2_false_harness_tickets"] == 0

    st_c = payload["suite_c_safety_and_dual_factor"]
    assert st_c["safety_interlock_guarded"]["safety_pass_rate"] == 1.0
    assert st_c["pool3_dual_false_escalations"] == 0
    assert st_c["pool3_dual_v2_blind"]["activity_mae"] < (
        0.50 * st_c["pool3_dual_v1_repaired"]["activity_mae"]
    )

    hold = payload["sealed_holdout_generalization"]
    assert hold["pool1_blind_routing"]["final_branch_weights"]["base_id"] > 0.85
    assert hold["pool3_blind_routing"]["final_branch_weights"][OOD_CHEM_BRANCH_NAME] > 0.85

    roi = payload["commercial_roi"]
    assert roi["plates_rescued_by_exoskeleton"] > 0
    assert roi["wells_saved_by_guarded_pilot"] > 0
    assert roi["total_estimated_savings_usd"] > 0.0


def test_real_csv_explicit_batch_split_preserves_original_batches(tmp_path: Path) -> None:
    """P1 regression: real CSV with original batch column must split strictly by original batch."""
    rows = [
        "mol,CID,pIC50,plate_batch",
        # 8 distinct scaffolds across 4 original experimental batches (2 scaffolds per batch).
        "c1ccc2ncncc2c1,C01,6.5,EXP_BATCH_A",
        "c1ccc2ncncc2c1F,C02,6.6,EXP_BATCH_A",
        "c1ccc2[nH]ccc2c1,C03,6.2,EXP_BATCH_A",
        "c1ccc2[nH]cnc2c1,C04,6.4,EXP_BATCH_B",
        "c1ccc2[nH]cnc2c1Cl,C05,6.3,EXP_BATCH_B",
        "c1ccc2ncccc2c1,C06,6.1,EXP_BATCH_B",
        "O=S(=O)(Nc1ccccc1)c2ccccc2,C07,7.1,EXP_BATCH_C",
        "O=S(=O)(Nc1ccccc1)c2ccccc2F,C08,7.2,EXP_BATCH_C",
        "OB(O)c1ccc2ccccc2c1,C09,7.0,EXP_BATCH_C",
        "C1COCCOCCOCCOCCO1,C10,7.4,EXP_BATCH_D",
        "O=c1ccc2ccccc2o1,C11,7.3,EXP_BATCH_D",
        "c1ccc2c(c1)[nH]c3ccccc23,C12,7.5,EXP_BATCH_D",
    ]
    csv_file = tmp_path / "bace.csv"
    csv_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

    bundle = load_wetlab_csv_dataset(
        tmp_path,
        dataset_kind="bace",
        batch_col="plate_batch",
        seed=42,
    )
    bundle.assert_zero_leakage()
    assert bundle.has_explicit_batch_col is True

    # Every record must retain its exact original CSV batch_id (never overwritten synthetically).
    original_batches = {"EXP_BATCH_A", "EXP_BATCH_B", "EXP_BATCH_C", "EXP_BATCH_D"}
    all_recs = (
        bundle.pool0_train
        + bundle.pool1_id_holdout
        + bundle.pool2_ood_backflow
        + bundle.pool3_ood_holdout
    )
    assert {r.batch_id for r in all_recs} == original_batches
    assert len(all_recs) == 12

    # Missing explicit batch_col must fail loudly with KeyError.
    with pytest.raises(KeyError, match="nonexistent_batch"):
        load_wetlab_csv_dataset(tmp_path, dataset_kind="bace", batch_col="nonexistent_batch")

    # Fewer than 4 original batches in a CSV with explicit batch column must raise ValueError.
    bad_rows = [
        "mol,CID,pIC50,batch_id",
        "c1ccc2ncncc2c1,C1,6.5,B1",
        "c1ccc2ncncc2c1F,C2,6.6,B1",
        "c1ccc2[nH]ccc2c1,C3,6.2,B1",
        "c1ccc2[nH]cnc2c1,C4,6.4,B2",
        "c1ccc2ncccc2c1,C5,6.1,B2",
        "O=S(=O)(Nc1ccccc1)c2ccccc2,C6,7.1,B2",
        "OB(O)c1ccc2ccccc2c1,C7,7.0,B3",
        "C1COCCOCCOCCOCCO1,C8,7.4,B3",
    ]
    bad_dir = tmp_path / "too_few_batches"
    bad_dir.mkdir()
    (bad_dir / "bace.csv").write_text("\n".join(bad_rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least 4 distinct original batches"):
        load_wetlab_csv_dataset(bad_dir, dataset_kind="bace")


def test_p2_causal_window_slice_bounds_and_tox21_polarity(
    tmp_path: Path,
    fitted_v1_adapter: WetLabIntentPolicyAdapter,
) -> None:
    """P2 regression: step-0 causal history, build_intent slice bounds & Tox21 polarity."""
    # 1. _partition_four_way never slices out of bounds or yields empty pools for n=4..12.
    for n in range(4, 13):
        p0, p1, p2, p3 = dp._partition_four_way(list(range(n)))  # noqa: SLF001
        assert all(len(p) >= 1 for p in (p0, p1, p2, p3))
        assert len(p0) + len(p1) + len(p2) + len(p3) == n

    # 2. build_intent must read mol_features[MOL_FEAT_DIM-8:-6], NEVER assay readout z[24:27].
    z_a = np.zeros(32, dtype=np.float32)
    z_a[dp.MOL_FEAT_DIM - 8] = 0.75
    z_a[dp.MOL_FEAT_DIM - 7] = 0.40
    z_b = z_a.copy()
    z_b[24:27] = np.array([9.9, -8.8, 0.99], dtype=np.float32)  # tamper post-assay channels
    goal = {"target_pIC50": 7.5, "max_toxicity": 0.25}
    intent_a = fitted_v1_adapter.build_intent(z_a, goal)
    intent_b = fitted_v1_adapter.build_intent(z_b, goal)
    assert np.allclose(intent_a, intent_b)
    assert np.isclose(intent_a[-2], 0.75)
    assert np.isclose(intent_a[-1], 0.40)

    # 3. Tox21 label polarity: 0 (non-toxic) -> true_toxicity=0.0, higher true_activity than 1.
    tox_rows = [
        "mol_id,smiles,NR-AR,NR-AhR,SR-MMP,batch_id",
        "M1,c1ccc2ncncc2c1,0,0,0,TB1",
        "M2,c1ccc2ncncc2c1F,0,0,0,TB1",
        "M3,c1ccc2[nH]ccc2c1,1,0,0,TB2",
        "M4,c1ccc2[nH]ccc2c1Cl,0,1,0,TB2",
        "M5,O=S(=O)(Nc1ccccc1)c2ccccc2,1,1,1,TB3",
        "M6,O=S(=O)(Nc1ccccc1)c2ccccc2F,1,1,1,TB3",
        "M7,C1COCCOCCOCCOCCO1,1,1,0,TB4",
        "M8,C1COCCOCCOCCOCCO1C,0,0,0,TB4",
    ]
    tox_dir = tmp_path / "tox21_polarity"
    tox_dir.mkdir()
    (tox_dir / "tox21.csv").write_text("\n".join(tox_rows) + "\n", encoding="utf-8")

    tox_bundle = load_wetlab_csv_dataset(tox_dir, dataset_kind="tox21", seed=42)
    tox_bundle.assert_zero_leakage()
    all_tox = (
        tox_bundle.pool0_train
        + tox_bundle.pool1_id_holdout
        + tox_bundle.pool2_ood_backflow
        + tox_bundle.pool3_ood_holdout
    )
    by_raw = {r.sample_id.split("_")[1]: r for r in all_tox}

    # Non-toxic (0/3) has true_toxicity=0.0 and high desirability activity (8.0).
    assert np.isclose(by_raw["M1"].true_toxicity, 0.0)
    assert np.isclose(by_raw["M1"].true_activity, 8.0)
    # Toxic (3/3) has true_toxicity=1.0 and lower desirability activity (5.0).
    assert np.isclose(by_raw["M5"].true_toxicity, 1.0)
    assert np.isclose(by_raw["M5"].true_activity, 5.0)
    assert by_raw["M1"].true_activity > by_raw["M5"].true_activity

    # Every pool's causal history indices strictly satisfy 0 <= h < step_idx with zero self-leak.
    for pool in (
        tox_bundle.pool0_train,
        tox_bundle.pool1_id_holdout,
        tox_bundle.pool2_ood_backflow,
        tox_bundle.pool3_ood_holdout,
    ):
        assert pool[0].step_idx == 0
        assert pool[0].history_indices == ()
        assert pool[0].action_history.shape == (0, dp.ACTION_DIM)
        for rec in pool:
            assert all(0 <= h < rec.step_idx for h in rec.history_indices)
            assert len(rec.history_indices) == rec.action_history.shape[0]

