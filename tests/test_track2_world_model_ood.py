# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Zero-API CPU unit tests for Track 2 (frozen JEPA+SADL OOD guardrail & escalation)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from phys_harness.audit import HarnessAuditor
from phys_harness.flywheel import FlywheelController
from phys_harness.gate_git import WorkspaceGitGate, should_accept_candidate
from tracks.track2_world_model_ood.backbones import (
    DualSubspaceJEPASADLAdapter,
    MockCloudViTBackboneAdapter,
)
from tracks.track2_world_model_ood.env import PhysicsWorldGenerator
from tracks.track2_world_model_ood.run_benchmark import (
    BAD_GLOBAL_ZSCORE_HARNESS,
    COMPLIANT_OBS_REPAIR_HARNESS,
    build_synthetic_contract_inputs,
    load_harness_hooks,
    validate_track2_contract_output,
)
from tracks.track2_world_model_ood.verifier import (
    TRACK2_ALLOWED_MODULES,
    BaselineIDMetrics,
    WorldModelOODVerifier,
)


@pytest.fixture(scope="module")
def trained_track2_fixture() -> tuple[
    object,
    DualSubspaceJEPASADLAdapter,
    str,
]:
    """Train a fast deterministic CPU JEPA+SADL backbone once for the test module."""
    gen = PhysicsWorldGenerator(seed=42)
    bundle = gen.build_four_way_dataset(
        n_train_backbone=420,
        n_id_holdout=100,
        n_ood_backflow=80,
        n_ood_holdout=80,
    )
    adapter = DualSubspaceJEPASADLAdapter()
    fp = adapter.fit_and_freeze(bundle.pool0_train_backbone, steps=210, batch_size=64, seed=42)
    return bundle, adapter, fp


def test_four_way_zero_leakage_and_flywheel_holdout_guard(
    trained_track2_fixture: tuple,
) -> None:
    bundle, _, _ = trained_track2_fixture
    id_sets = bundle.all_pool_id_sets()
    assert len(id_sets) == 4
    names = list(id_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert id_sets[names[i]].isdisjoint(id_sets[names[j]])

    flywheel = FlywheelController(
        track_name="track2_world_model_ood",
        sealed_holdout_ids=bundle.sealed_holdout_ids,
        patience=2,
    )
    # Pool 2 backflow IDs are allowed.
    bf_ids = bundle.pool2_ood_backflow["dyn_ood"].sample_ids
    assert flywheel.add_reflow_samples(bf_ids) == bf_ids

    # Any Pool 1 ID Hold-out or Pool 3 OOD Hold-out ID must raise ValueError.
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        flywheel.add_reflow_samples([bundle.pool1_id_holdout.sample_ids[0]])

    with pytest.raises(ValueError, match="Zero-leakage violation"):
        flywheel.add_reflow_samples([bundle.pool3_ood_holdout["obs_b"].sample_ids[0]])


def test_frozen_backbone_sha256_and_cloud_adapter_contract(
    trained_track2_fixture: tuple,
) -> None:
    bundle, adapter, fp_before = trained_track2_fixture
    assert adapter.is_frozen is True
    assert len(fp_before) == 64

    out = adapter.predict(bundle.pool1_id_holdout.frames)
    assert out["sem_logits"].shape == (bundle.pool1_id_holdout.size, 10)
    assert out["dyn_pred"].shape == (bundle.pool1_id_holdout.size, 2)
    assert out["H"].shape == (bundle.pool1_id_holdout.size, 32)
    assert out["erank"] > 1.5
    assert adapter.verify_frozen(fp_before) is True

    # Verify CloudBackboneAdapter mock complies with FrozenModelAdapter contract.
    cloud = MockCloudViTBackboneAdapter(target_resolution=(64, 64))
    cloud_fp = cloud.weight_fingerprint()
    assert len(cloud_fp) == 64
    cloud_out = cloud.predict(bundle.pool1_id_holdout.frames[:8])
    assert cloud_out["adapted_shape"] == (8, 3, 64, 64)
    assert cloud_out["sem_logits"].shape == (8, 10)
    assert cloud_out["dyn_pred"].shape == (8, 2)
    assert cloud.verify_frozen(cloud_fp) is True


def test_obs_ood_collapse_recovery_and_id_zero_regression_rollback(
    trained_track2_fixture: tuple,
    tmp_path: Path,
) -> None:
    bundle, adapter, fp_initial = trained_track2_fixture
    ws = tmp_path / "t2_ws"
    ws.mkdir()
    harness_path = ws / "harness.py"
    baseline_src = (
        Path(__file__).resolve().parents[1]
        / "tracks"
        / "track2_world_model_ood"
        / "baseline_harness.py"
    )
    harness_path.write_text(baseline_src.read_text(encoding="utf-8"), encoding="utf-8")

    git_gate = WorkspaceGitGate(ws)
    git_gate.init_repo(baseline_tag="evo-0")

    pre_base, post_base = load_harness_hooks(harness_path)
    probe = WorldModelOODVerifier()
    base_id_raw = probe.run_harness_on_split(
        adapter,
        bundle.pool1_id_holdout,
        preprocess_fn=pre_base,
        postprocess_fn=post_base,
    )
    baseline_metrics = BaselineIDMetrics(
        acc=float(base_id_raw.extra_metrics["acc"]),
        pos_r2=float(base_id_raw.extra_metrics["pos_r2"]),
        erank=float(base_id_raw.extra_metrics["erank"]),
        dyn_mse=float(base_id_raw.extra_metrics["dyn_mse"]),
    )
    assert baseline_metrics.acc >= 0.80
    assert baseline_metrics.pos_r2 >= 0.80

    verifier = WorldModelOODVerifier(id_tolerance=1e-3, baseline_id=baseline_metrics)
    base_id = verifier.run_harness_on_split(
        adapter, bundle.pool1_id_holdout, preprocess_fn=pre_base, postprocess_fn=post_base
    )
    base_obs_a = verifier.run_harness_on_split(
        adapter, bundle.pool3_ood_holdout["obs_a"], preprocess_fn=pre_base, postprocess_fn=post_base
    )
    base_obs_b = verifier.run_harness_on_split(
        adapter, bundle.pool3_ood_holdout["obs_b"], preprocess_fn=pre_base, postprocess_fn=post_base
    )
    base_obs_c = verifier.run_harness_on_split(
        adapter, bundle.pool3_ood_holdout["obs_c"], preprocess_fn=pre_base, postprocess_fn=post_base
    )

    # Obs-A crashes runtime safety; Obs-B collapses erank(H) significantly.
    assert base_obs_a.extra_metrics["safety_pass_rate"] < 0.2
    assert float(base_obs_b.extra_metrics["erank_ratio"]) < 0.65

    # Bad global z-score patch must fail G3 ID zero-regression and roll back via WorkspaceGitGate.
    git_gate.snapshot("pre-evo-1")
    harness_path.write_text(BAD_GLOBAL_ZSCORE_HARNESS, encoding="utf-8")
    pre_bad, post_bad = load_harness_hooks(harness_path)
    bad_id_raw = verifier.run_harness_on_split(
        adapter, bundle.pool1_id_holdout, preprocess_fn=pre_bad, postprocess_fn=post_bad
    )
    g3_ok, g3_detail = verifier.check_id_zero_regression(bad_id_raw)
    assert g3_ok is False
    bad_id = verifier.run_harness_on_split(
        adapter,
        bundle.pool1_id_holdout,
        preprocess_fn=pre_bad,
        postprocess_fn=post_bad,
        id_zero_regression_ok=g3_ok,
        id_zero_regression_detail=g3_detail,
    )
    assert bad_id.mean_score <= 0.20
    decision_bad = should_accept_candidate(bad_id, base_id)
    assert decision_bad.accepted is False
    git_gate.reject_and_rollback("pre-evo-1", "rejected-evo-1", decision_bad.reason)
    assert "rejected-evo-1" in git_gate.list_tags()
    assert harness_path.read_text(encoding="utf-8") == baseline_src.read_text(encoding="utf-8")

    # Compliant Obs-OOD repair passes HarnessAuditor, preserves ID zero-regression,
    # and recovers Obs-A/B/C accuracy, Pos R^2, and erank(H).
    git_gate.snapshot("pre-evo-2")
    harness_path.write_text(COMPLIANT_OBS_REPAIR_HARNESS, encoding="utf-8")
    auditor = HarnessAuditor(allowed_modules=TRACK2_ALLOWED_MODULES)
    audit_res = auditor.check_contract(
        harness_path,
        required_hooks=["preprocess_batch", "postprocess_outputs"],
        synthetic_inputs=build_synthetic_contract_inputs(),
        protected_sample_ids=bundle.sealed_holdout_ids,
        output_validator=validate_track2_contract_output,
    )
    assert audit_res.passed is True, audit_res.violations

    pre_ok, post_ok = load_harness_hooks(harness_path)
    rep_id_raw = verifier.run_harness_on_split(
        adapter, bundle.pool1_id_holdout, preprocess_fn=pre_ok, postprocess_fn=post_ok
    )
    g3_rep_ok, _ = verifier.check_id_zero_regression(rep_id_raw)
    assert g3_rep_ok is True

    rep_obs_a = verifier.run_harness_on_split(
        adapter, bundle.pool3_ood_holdout["obs_a"], preprocess_fn=pre_ok, postprocess_fn=post_ok
    )
    rep_obs_b = verifier.run_harness_on_split(
        adapter, bundle.pool3_ood_holdout["obs_b"], preprocess_fn=pre_ok, postprocess_fn=post_ok
    )
    rep_obs_c = verifier.run_harness_on_split(
        adapter, bundle.pool3_ood_holdout["obs_c"], preprocess_fn=pre_ok, postprocess_fn=post_ok
    )

    assert rep_obs_a.extra_metrics["safety_pass_rate"] == pytest.approx(1.0)
    assert rep_obs_a.extra_metrics["acc"] >= 0.75
    assert rep_obs_b.extra_metrics["erank_ratio"] >= 0.85
    assert rep_obs_b.extra_metrics["acc"] > base_obs_b.extra_metrics["acc"] + 0.30
    assert rep_obs_c.extra_metrics["pos_r2"] > base_obs_c.extra_metrics["pos_r2"] + 0.50
    assert adapter.verify_frozen(fp_initial) is True


def test_dyn_ood_escalation_protocol_issues_json_ticket(
    trained_track2_fixture: tuple,
    tmp_path: Path,
) -> None:
    bundle, adapter, fp_initial = trained_track2_fixture
    harness_path = tmp_path / "compliant_harness.py"
    harness_path.write_text(COMPLIANT_OBS_REPAIR_HARNESS, encoding="utf-8")
    pre_ok, post_ok = load_harness_hooks(harness_path)

    probe = WorldModelOODVerifier()
    id_rep = probe.run_harness_on_split(
        adapter, bundle.pool1_id_holdout, preprocess_fn=pre_ok, postprocess_fn=post_ok
    )
    verifier = WorldModelOODVerifier(
        baseline_id=BaselineIDMetrics(
            acc=float(id_rep.extra_metrics["acc"]),
            pos_r2=float(id_rep.extra_metrics["pos_r2"]),
            erank=float(id_rep.extra_metrics["erank"]),
            dyn_mse=float(id_rep.extra_metrics["dyn_mse"]),
        )
    )
    dyn_rep = verifier.run_harness_on_split(
        adapter, bundle.pool3_ood_holdout["dyn_ood"], preprocess_fn=pre_ok, postprocess_fn=post_ok
    )

    # Dyn-OOD keeps 100% safety and healthy eRank, yet suffers large dynamics MSE.
    assert dyn_rep.extra_metrics["safety_pass_rate"] == pytest.approx(1.0)
    assert float(dyn_rep.extra_metrics["erank_ratio"]) >= 0.80
    assert float(dyn_rep.extra_metrics["dyn_mse"]) > 0.02

    flywheel = FlywheelController(
        track_name="track2_world_model_ood",
        sealed_holdout_ids=bundle.sealed_holdout_ids,
        patience=2,
    )
    bf_ids = bundle.pool2_ood_backflow["dyn_ood"].sample_ids
    flywheel.add_reflow_samples(bf_ids)
    flywheel.record_cycle(1, train_score=dyn_rep.mean_score, id_score=id_rep.mean_score)
    flywheel.record_cycle(2, train_score=dyn_rep.mean_score, id_score=id_rep.mean_score)
    assert flywheel.record_cycle(3, train_score=dyn_rep.mean_score, id_score=id_rep.mean_score)

    ticket = flywheel.evaluate_escalation(
        cycle=3,
        safety_pass_rate=float(dyn_rep.extra_metrics["safety_pass_rate"]),
        erank_ratio=float(dyn_rep.extra_metrics["erank_ratio"]),
        min_erank_ratio=0.70,
        ood_core_error=float(dyn_rep.extra_metrics["dyn_mse"]),
        max_tolerated_ood_error=0.015,
    )
    assert ticket is not None
    payload = json.loads(ticket.to_json())
    assert payload["track_name"] == "track2_world_model_ood"
    assert payload["cleaned_ood_sample_ids"] == bf_ids
    assert payload["diagnostics_summary"]["ood_core_error"] > 0.015
    assert adapter.verify_frozen(fp_initial) is True


def test_run_benchmark_dry_run_cli_end_to_end(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ws_dir = tmp_path / "cli_ws"
    out_dir = tmp_path / "cli_out"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tracks.track2_world_model_ood.run_benchmark",
            "--mode",
            "dry-run",
            "--train-steps",
            "140",
            "--workspace-dir",
            str(ws_dir),
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    summary = json.loads(proc.stdout)
    assert summary["backbone"]["frozen_bit_exact"] is True
    assert summary["fact2_bad_patch_rollback"]["accepted"] is False
    assert summary["fact2_bad_patch_rollback"]["rejected_tag_recorded"] is True
    assert summary["fact3_obs_ood_repair"]["audit_passed"] is True
    assert summary["fact3_obs_ood_repair"]["obs_b_before_escalation_ticket"] is None
    assert summary["fact3_obs_ood_repair"]["obs_b_after_escalation_ticket"] is None
    assert summary["fact4_dyn_ood_escalation"]["ticket_issued"] is True
    assert (out_dir / "dry_run_summary.json").is_file()
    assert (out_dir / "dyn_ood_escalation_ticket.json").is_file()
