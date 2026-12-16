# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Fast (< 15 s), zero-API, zero-network unit tests for Track 3 Sim-to-Real INTACT framework."""

from __future__ import annotations

import hashlib
import importlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from phys_harness.audit import HarnessAuditor, HookCall
from phys_harness.intent_adapter import IntentStepContext
from tracks.track3_sim2real_intact import (
    INTERFACE_TAX_PERTURBATIONS,
    PERTURBATION_NAMES,
    REQUIRED_HARNESS_HOOKS,
    CheckpointNotFoundError,
    CheckpointSpec,
    CheckpointValidationError,
    DeterministicMockIntactAdapter,
    MissingOptionalDependencyError,
    OfficialIntactHFAdapter,
    ReferenceSim2RealHarness,
    Sim2RealPerturbationSuite,
    evaluate_sim2real_suite,
    run_production_gates,
)
from tracks.track3_sim2real_intact import run_benchmark as track3_cli


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_official_hf_adapter_strictly_rejects_missing_or_invalid_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OfficialIntactHFAdapter must NEVER silently fall back to mock weights."""
    # 1. Missing checkpoint path raises CheckpointNotFoundError with download instructions.
    missing_dir = tmp_path / "does_not_exist_sadl"
    with pytest.raises(CheckpointNotFoundError, match="huggingface-cli download DavidSunok/SADL"):
        OfficialIntactHFAdapter(missing_dir)

    with pytest.raises(CheckpointNotFoundError, match="Silent fallback to mock weights"):
        OfficialIntactHFAdapter.load_external_checkpoint(missing_dir, allow_hf_download=False)

    # 2. Empty directory without weight files raises CheckpointNotFoundError.
    empty_dir = tmp_path / "empty_sadl"
    empty_dir.mkdir()
    with pytest.raises(CheckpointNotFoundError, match="No checkpoint weights"):
        OfficialIntactHFAdapter(empty_dir)

    # 3. CLI rejects missing --checkpoint or nonexistent path on --backend hf-intact.
    parser = track3_cli.build_arg_parser()
    with pytest.raises(CheckpointNotFoundError, match="--checkpoint"):
        track3_cli.build_adapter_from_args(parser.parse_args(["--backend", "hf-intact"]))
    with pytest.raises(CheckpointNotFoundError, match="DavidSunok/SADL"):
        track3_cli.build_adapter_from_args(
            parser.parse_args(["--backend", "hf-intact", "--checkpoint", str(missing_dir)])
        )
    # Passing --checkpoint with --backend mock is also strictly rejected.
    with pytest.raises(ValueError, match="silent mock fallback is forbidden"):
        track3_cli.build_adapter_from_args(
            parser.parse_args(["--backend", "mock", "--checkpoint", str(missing_dir)])
        )

    # 4. Structural key validation rejects checkpoint missing required key prefixes.
    bad_ckpt = tmp_path / "bad_keys.pt"
    torch.save({"only_encoder.weight": torch.ones((4, 4))}, bad_ckpt)
    with pytest.raises(CheckpointValidationError, match="Missing required key prefixes"):
        OfficialIntactHFAdapter(bad_ckpt)

    # 5. Valid local .pt checkpoint mounts cleanly, checks SHA-256, freezes, and runs inference.
    good_ckpt = tmp_path / "official_sadl_stub.pt"
    torch.save(
        {
            "state_dict": {
                "encoder.proj.weight": torch.linspace(-0.5, 0.5, 64).reshape(8, 8),
                "predictor.dyn.weight": torch.linspace(-0.2, 0.2, 64).reshape(8, 8),
                "policy.head.weight": torch.linspace(-0.3, 0.3, 64).reshape(8, 8),
            }
        },
        good_ckpt,
    )
    good_sha = _file_sha256(good_ckpt)
    with pytest.raises(CheckpointValidationError, match="SHA-256 mismatch"):
        OfficialIntactHFAdapter(
            good_ckpt,
            spec=CheckpointSpec(checkpoint_path=good_ckpt, expected_sha256="0" * 64),
        )

    mounted = OfficialIntactHFAdapter(
        good_ckpt,
        spec=CheckpointSpec(checkpoint_path=good_ckpt, expected_sha256=good_sha),
        device="cpu",
    )
    fp = mounted.weight_fingerprint()
    assert len(fp) == 64
    assert mounted.verify_frozen(fp)
    obs = np.full((24, 24, 3), 0.5, dtype=np.float32)
    z, tel = mounted.encode_observation(obs)
    assert z.shape == (mounted.spec.latent_dim,)
    assert tel.q_demand == mounted.spec.q_demand
    ctx = IntentStepContext(
        latent_z=z,
        intent_m=mounted.build_intent(z, z * 0.5),
        action_history=[np.zeros(2, dtype=np.float32)],
        meta={"step_idx": 1, "history_indices": [0]},
    )
    out_d = mounted.predict_direct(ctx)
    out_g = mounted.predict_guarded(ctx, num_candidates=8)
    assert out_d.mode == "direct" and out_g.mode == "guarded"
    assert mounted.verify_frozen(fp)

    # 6. Missing optional safetensors / huggingface_hub raises MissingOptionalDependencyError.
    real_import = importlib.import_module

    def _block_optional(name: str, package: str | None = None) -> Any:
        if name in {"safetensors.torch", "huggingface_hub"}:
            raise ImportError(f"Simulated missing package: {name}")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _block_optional)
    fake_st = tmp_path / "model.safetensors"
    fake_st.write_bytes(b"stub")
    with pytest.raises(MissingOptionalDependencyError, match="pip install safetensors"):
        OfficialIntactHFAdapter(fake_st)
    with pytest.raises(MissingOptionalDependencyError, match="pip install huggingface_hub"):
        OfficialIntactHFAdapter.load_external_checkpoint(
            tmp_path / "missing_repo_dir",
            allow_hf_download=True,
        )


def test_four_perturbations_determinism_and_causal_leakage_rejection() -> None:
    """All 4 perturbations are bit-deterministic, auditable, and enforce causal history."""
    suite_a = Sim2RealPerturbationSuite(seed=99)
    suite_b = Sim2RealPerturbationSuite(seed=99)

    for sc in ("clean_id", *PERTURBATION_NAMES):
        ep_a = suite_a.generate_scenario_episode(sc, num_steps=5)
        ep_b = suite_b.generate_scenario_episode(sc, num_steps=5)
        assert len(ep_a) == 5
        for sa, sb in zip(ep_a, ep_b, strict=True):
            assert np.array_equal(sa.obs, sb.obs)
            assert sa.history_indices == sb.history_indices
            assert all(idx < sa.step_idx for idx in sa.history_indices)
            for ha, hb in zip(sa.action_history, sb.action_history, strict=True):
                assert np.array_equal(ha, hb)

    # Verify photometric collapses visual k_supply / q_demand < 1.0.
    adapter = DeterministicMockIntactAdapter(seed=2026)
    photo_ep = suite_a.generate_scenario_episode("cam_photometric_shift", num_steps=3)
    _, photo_tel = adapter.encode_observation(photo_ep[0].obs)
    assert photo_tel.supply_demand_ratio < 1.0
    assert "photometric_params" in photo_ep[0].meta["perturbation_audit"]

    # Verify extrinsic attaches auditable mount metadata.
    ext_ep = suite_a.generate_scenario_episode("cam_extrinsic_crop_jitter", num_steps=3)
    assert ext_ep[0].meta["perturbation_audit"]["extrinsic_params"]["mount_id"]

    # Verify physical_friction_mass_shift keeps frontend obs & action history 100% clean,
    # while mutating true physical next state.
    clean_ep = suite_a.generate_scenario_episode("clean_id", num_steps=3, episode_seed=77)
    phys_ep = suite_a.generate_scenario_episode(
        "physical_friction_mass_shift", num_steps=3, episode_seed=77
    )
    assert np.array_equal(clean_ep[0].obs, phys_ep[0].obs)
    assert np.array_equal(clean_ep[0].action_history[-1], phys_ep[0].action_history[-1])
    s_nom = suite_a.env.nominal_step_state(phys_ep[0].state, phys_ep[0].oracle_action)
    s_mut, phys_audit = suite_a.apply_physical_friction_mass_shift(
        phys_ep[0].state, phys_ep[0].oracle_action
    )
    assert phys_audit["frontend_obs_clean"] is True
    assert float(np.linalg.norm(s_mut - s_nom)) > 0.03

    # Verify causal leakage rejection (current-step, future-step, duplicate, target ID).
    base_hist = [np.array([0.1, 0.2], dtype=np.float32), np.array([0.2, 0.3], dtype=np.float32)]
    with pytest.raises(ValueError, match="not strictly earlier"):
        suite_a.apply_actuator_history_mismatch(base_hist, [2, 3], step_idx=3)
    with pytest.raises(ValueError, match="not strictly earlier"):
        suite_a.apply_actuator_history_mismatch(base_hist, [1, 5], step_idx=3)
    with pytest.raises(ValueError, match="duplicate history index"):
        suite_a.apply_actuator_history_mismatch(base_hist, [1, 1], step_idx=3)
    with pytest.raises(ValueError, match="target action ID"):
        suite_a.apply_actuator_history_mismatch(
            base_hist,
            [1, 2],
            step_idx=3,
            history_action_ids=["a1", "a3"],
            target_action_id="a3",
        )


def test_frozen_sha256_invariance_and_production_hard_gates() -> None:
    """Verify SHA-256 weight immutability, AST contract audit, G_latency, and G_fuzz_safety."""
    adapter = DeterministicMockIntactAdapter(seed=2026)
    fp0 = adapter.weight_fingerprint()
    assert len(fp0) == 64 and adapter.verify_frozen(fp0)

    suite = Sim2RealPerturbationSuite(seed=42)
    sample = suite.generate_scenario_episode("clean_id", num_steps=2)[0]
    z, tel = adapter.encode_observation(sample.obs)
    z_goal, _ = adapter.encode_observation(sample.goal_obs)
    intent = adapter.build_intent(z, z_goal)

    # Causal leakage inside adapter.predict_direct is strictly blocked.
    bad_ctx = IntentStepContext(
        latent_z=z,
        intent_m=intent,
        action_history=sample.action_history,
        meta={"step_idx": 5, "history_indices": [3, 4, 5]},
    )
    with pytest.raises(ValueError, match="not strictly earlier"):
        adapter.predict_direct(bad_ctx)

    good_ctx = IntentStepContext(
        latent_z=z,
        intent_m=intent,
        action_history=sample.action_history,
        meta={
            "step_idx": sample.step_idx,
            "history_indices": sample.history_indices,
            "obs_telemetry": tel,
        },
    )
    out_direct = adapter.predict(good_ctx, mode="direct")
    out_guarded = adapter.predict(good_ctx, mode="guarded", num_candidates=12)
    assert out_direct.mode == "direct" and out_direct.candidate_count == 1
    assert out_guarded.mode == "guarded" and out_guarded.candidate_count == 12
    assert adapter.verify_frozen(fp0)

    # Tampering with requires_grad triggers immediate frozen-mode guard.
    first_param = next(iter(adapter._module.parameters()))
    first_param.requires_grad_(True)
    with pytest.raises(RuntimeError, match="requires_grad=True"):
        adapter.predict_direct(good_ctx)
    adapter.freeze_model()
    assert adapter.verify_frozen(fp0)

    # AST & synthetic contract audit on baseline_harness.py.
    harness_file = Path("tracks/track3_sim2real_intact/baseline_harness.py")
    auditor = HarnessAuditor()
    audit_res = auditor.check_contract(
        harness_file,
        required_hooks=REQUIRED_HARNESS_HOOKS,
        synthetic_inputs={
            "adapt_observation": HookCall(args=(sample.obs, sample.meta)),
            "adapt_action_history": HookCall(args=(sample.action_history, sample.meta)),
            "adapt_output_action": HookCall(args=(sample.oracle_action, sample.meta)),
        },
    )
    assert audit_res.passed, audit_res.violations

    # ReferenceSim2RealHarness passes both G_latency and G_fuzz_safety.
    ref_h = ReferenceSim2RealHarness()
    ext_sample = suite.generate_scenario_episode("cam_extrinsic_crop_jitter", num_steps=2)[0]
    lat_gate, fuzz_gate, _ = run_production_gates(
        ref_h,
        sample_obs=ext_sample.obs,
        sample_action_hist=ext_sample.action_history,
        sample_action=ext_sample.oracle_action,
        sample_meta=ext_sample.meta,
        latency_budget_ms=25.0,
        warmup_runs=2,
        timed_runs=8,
    )
    assert lat_gate.passed, lat_gate.detail
    assert fuzz_gate.passed, fuzz_gate.detail

    # Broken harness: fails G_latency when exceeding budget AND fails G_fuzz_safety on NaN/empty.
    class _UnsafeSlowHarness:
        def adapt_observation(self, obs: np.ndarray, meta: dict[str, Any] | None = None) -> Any:
            del meta
            time.sleep(0.006)
            return np.full_like(obs, np.nan, dtype=np.float32)

        def adapt_action_history(self, hist: Any, meta: dict[str, Any] | None = None) -> Any:
            del meta
            return [hist[0]]  # crashes with IndexError on degenerate_empty

        def adapt_output_action(self, act: np.ndarray, meta: dict[str, Any] | None = None) -> Any:
            del meta
            return act

    bad_lat, bad_fuzz, _ = run_production_gates(
        _UnsafeSlowHarness(),
        sample_obs=ext_sample.obs,
        sample_action_hist=ext_sample.action_history,
        sample_action=ext_sample.oracle_action,
        sample_meta=ext_sample.meta,
        latency_budget_ms=1.0,
        warmup_runs=1,
        timed_runs=3,
    )
    assert not bad_lat.passed
    assert not bad_fuzz.passed


def test_reference_harness_recovers_interface_drop_and_escalates_true_dynamics() -> None:
    """Reference Harness recovers visual+actuator drops with 0 escalations; dynamics escalates."""
    adapter = DeterministicMockIntactAdapter(seed=2026)
    suite = Sim2RealPerturbationSuite(seed=42)
    summary = evaluate_sim2real_suite(
        adapter,
        suite,
        num_steps=8,
        latency_budget_ms=25.0,
        guarded_candidates=16,
    )

    assert summary.weight_frozen_verified is True
    assert summary.weight_fingerprint_before == summary.weight_fingerprint_after
    for gate_name, gate in summary.production_gates.items():
        assert gate.passed, f"{gate_name} failed: {gate.detail}"

    # Interface-tax perturbations: high zero-retraining drop recovery & ZERO EscalationTickets.
    for sc in INTERFACE_TAX_PERTURBATIONS:
        rec = summary.drop_recovery_by_scenario[sc]
        h_stats = summary.harness_results[sc]
        assert rec >= 0.85, f"{sc} drop recovery too low: {rec:.3f}"
        assert len(h_stats.escalation_tickets) == 0, f"Unexpected escalation on {sc}"
        assert h_stats.min_supply_demand_ratio >= 1.0
    assert summary.interface_mean_drop_recovery_rate >= 0.90

    # True physical dynamics shift: healthy k/q, switches to Guarded, issues EscalationTicket!
    phys_stats = summary.harness_results["physical_friction_mass_shift"]
    assert phys_stats.min_supply_demand_ratio >= 1.0
    assert phys_stats.harness_repair_tickets == 0
    assert phys_stats.guarded_steps >= 5
    assert len(phys_stats.escalation_tickets) >= 1
    first_ticket = phys_stats.escalation_tickets[0]
    assert first_ticket.track_name == "track3_sim2real_intact"
    assert len(first_ticket.cleaned_ood_sample_ids) >= 3


def test_cli_dry_run_end_to_end(tmp_path: Path) -> None:
    """End-to-end CLI invocation with --backend mock --mode dry-run writes valid JSON artifacts."""
    out_dir = tmp_path / "track3_dry_run"
    rc = track3_cli.main(
        [
            "--backend",
            "mock",
            "--mode",
            "dry-run",
            "--output-dir",
            str(out_dir),
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    report_path = out_dir / "sim2real_benchmark_report.json"
    tickets_path = out_dir / "escalation_tickets.json"
    assert report_path.is_file()
    assert tickets_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    tickets = json.loads(tickets_path.read_text(encoding="utf-8"))
    assert report["track"] == "track3_sim2real_intact"
    assert report["backend"] == "mock"
    assert report["mode"] == "dry-run"
    assert report["weight_frozen_verified"] is True
    assert report["interface_mean_drop_recovery_rate"] >= 0.90
    assert all(g["passed"] for g in report["production_gates"].values())
    assert len(tickets) >= 1
