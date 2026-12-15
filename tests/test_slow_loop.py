# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Zero-API unit tests for SlowLoopExecutor, Track 2 Path B slow-loop, and closed-loop CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from phys_harness.protocol import EscalationTicket
from phys_harness.slow_loop import SlowLoopExecutor, WeightTransitionRecord
from tracks.track2_world_model_ood.backbones import DualSubspaceJEPASADLAdapter
from tracks.track2_world_model_ood.env import PhysicsWorldGenerator
from tracks.track2_world_model_ood.run_benchmark import (
    COMPLIANT_OBS_REPAIR_HARNESS,
    load_harness_hooks,
)
from tracks.track2_world_model_ood.slow_loop import (
    STRATEGY_CONTROLLED_SLOW_LOOP,
    STRATEGY_NAIVE_NO_REPLAY,
    Track2JEPASlowLoopExecutor,
    analyze_dynamics_observability_and_bayes_bound,
    resolve_operating_regime,
)
from tracks.track2_world_model_ood.verifier import BaselineIDMetrics, WorldModelOODVerifier


@pytest.fixture(scope="module")
def track2_slow_loop_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Build a deterministic frozen v1 backbone and Track 2 bundle once for slow-loop tests."""
    tmp_dir = tmp_path_factory.mktemp("t2_slow_loop")
    harness_path = tmp_dir / "harness.py"
    harness_path.write_text(COMPLIANT_OBS_REPAIR_HARNESS, encoding="utf-8")
    pre_fn, post_fn = load_harness_hooks(harness_path)

    gen = PhysicsWorldGenerator(seed=42)
    bundle = gen.build_four_way_dataset(
        n_train_backbone=640,
        n_id_holdout=120,
        n_ood_backflow=120,
        n_ood_holdout=120,
    )
    adapter = DualSubspaceJEPASADLAdapter(model_id="jepa-sadl-dual16-cpu-v1")
    sha256_v1 = adapter.fit_and_freeze(bundle.pool0_train_backbone, steps=210, seed=42)

    probe = WorldModelOODVerifier(id_tolerance=1e-3, baseline_id=None)
    raw_id = probe.run_harness_on_split(
        adapter,
        bundle.pool1_id_holdout,
        preprocess_fn=pre_fn,
        postprocess_fn=post_fn,
        regime="base",
    )
    verifier = WorldModelOODVerifier(
        id_tolerance=1e-3,
        baseline_id=BaselineIDMetrics(
            acc=float(raw_id.extra_metrics["acc"]),
            pos_r2=float(raw_id.extra_metrics["pos_r2"]),
            erank=float(raw_id.extra_metrics["erank"]),
            dyn_mse=float(raw_id.extra_metrics["dyn_mse"]),
        ),
    )

    ticket = EscalationTicket(
        track_name="track2_world_model_ood",
        cycle=3,
        reason="Outer loop saturated with healthy eRank and high Dyn-OOD MSE.",
        saturation_rounds=2,
        diagnostics_summary={"safety_pass_rate": 1.0, "erank_ratio": 0.99, "ood_core_error": 0.03},
        cleaned_ood_sample_ids=list(bundle.pool2_ood_backflow["dyn_ood"].sample_ids),
        recommended_action="Trigger Path B controlled slow-loop update.",
    )

    return {
        "bundle": bundle,
        "adapter_v1_snapshot": adapter.snapshot_weights(),
        "sha256_v1": sha256_v1,
        "verifier": verifier,
        "pre_fn": pre_fn,
        "post_fn": post_fn,
        "ticket": ticket,
    }


def _fresh_v1_adapter(fix: dict) -> DualSubspaceJEPASADLAdapter:
    adapter = DualSubspaceJEPASADLAdapter(model_id="jepa-sadl-dual16-cpu-v1")
    adapter.restore_weights(fix["adapter_v1_snapshot"])
    assert adapter.weight_fingerprint() == fix["sha256_v1"]
    return adapter


def test_slow_loop_zero_leakage_blocks_pool1_and_pool3_ids(track2_slow_loop_fixture: dict) -> None:
    bundle = track2_slow_loop_fixture["bundle"]
    forbidden = bundle.sealed_holdout_ids

    # 1. Empty ticket IDs must be rejected.
    empty_ticket = EscalationTicket(
        track_name="track2_world_model_ood",
        cycle=3,
        reason="empty",
        saturation_rounds=2,
        diagnostics_summary={},
        cleaned_ood_sample_ids=[],
        recommended_action="none",
    )
    with pytest.raises(ValueError, match="empty"):
        SlowLoopExecutor.validate_ticket_zero_leakage(empty_ticket, forbidden)

    # 2. Pool 1 (ID Hold-out) ID mixed into ticket must raise ValueError.
    leaked_p1 = EscalationTicket(
        track_name="track2_world_model_ood",
        cycle=3,
        reason="leaked p1",
        saturation_rounds=2,
        diagnostics_summary={},
        cleaned_ood_sample_ids=[
            bundle.pool2_ood_backflow["dyn_ood"].sample_ids[0],
            bundle.pool1_id_holdout.sample_ids[0],
        ],
        recommended_action="none",
    )
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        SlowLoopExecutor.validate_ticket_zero_leakage(leaked_p1, forbidden)

    # 3. Pool 3 (OOD Hold-out) ID mixed into ticket must raise ValueError.
    leaked_p3 = EscalationTicket(
        track_name="track2_world_model_ood",
        cycle=3,
        reason="leaked p3",
        saturation_rounds=2,
        diagnostics_summary={},
        cleaned_ood_sample_ids=[
            bundle.pool2_ood_backflow["dyn_ood"].sample_ids[0],
            bundle.pool3_ood_holdout["dyn_ood"].sample_ids[0],
        ],
        recommended_action="none",
    )
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        SlowLoopExecutor.validate_ticket_zero_leakage(leaked_p3, forbidden)

    # 4. Observability audit confirms Path B is mathematically mandatory.
    audit = analyze_dynamics_observability_and_bayes_bound(num_mc_samples=600, seed=42)
    assert audit["input_frame_count"] == 2
    assert audit["acceleration_observable_from_input"] is False
    assert audit["selected_architecture_path"] == "Path B"
    assert audit["mse_delta_f_id_vs_f_ood"] > 0.02


def test_naive_no_replay_triggers_forgetting_and_atomic_rollback(
    track2_slow_loop_fixture: dict,
) -> None:
    bundle = track2_slow_loop_fixture["bundle"]
    adapter = _fresh_v1_adapter(track2_slow_loop_fixture)
    sha256_v1 = track2_slow_loop_fixture["sha256_v1"]

    executor = Track2JEPASlowLoopExecutor(
        bundle=bundle,
        verifier=track2_slow_loop_fixture["verifier"],
        preprocess_fn=track2_slow_loop_fixture["pre_fn"],
        postprocess_fn=track2_slow_loop_fixture["post_fn"],
        seed=42,
    )
    record = executor.execute_update(
        adapter,
        track2_slow_loop_fixture["ticket"],
        strategy_name=STRATEGY_NAIVE_NO_REPLAY,
        forbidden_holdout_ids=bundle.sealed_holdout_ids,
        context={"naive_steps": 100},
    )

    assert isinstance(record, WeightTransitionRecord)
    assert record.accepted is False
    assert "G3_id_zero_regression" in record.rejection_reason
    assert record.pool0_replay_count == 0
    assert record.candidate_sha256 != sha256_v1
    # Atomic rollback must restore exact sha256_v1 bit-for-bit.
    assert record.final_active_sha256 == sha256_v1
    assert adapter.weight_fingerprint() == sha256_v1
    assert adapter.all_parameters_frozen() is True
    # Confirm catastrophic ID forgetting was genuinely observed on the rejected candidate.
    id_r2_after = float(record.id_metrics_after["pos_r2"])
    id_r2_before = float(record.id_metrics_before["pos_r2"])
    assert id_r2_after < id_r2_before - 0.2
    # Confirm JSON serialization round-trips cleanly.
    parsed = json.loads(record.to_json())
    assert parsed["strategy_name"] == STRATEGY_NAIVE_NO_REPLAY
    assert parsed["accepted"] is False


def test_controlled_slow_loop_promotes_and_refreezes_sha256_v2(
    track2_slow_loop_fixture: dict,
) -> None:
    bundle = track2_slow_loop_fixture["bundle"]
    adapter = _fresh_v1_adapter(track2_slow_loop_fixture)
    sha256_v1 = track2_slow_loop_fixture["sha256_v1"]

    executor = Track2JEPASlowLoopExecutor(
        bundle=bundle,
        verifier=track2_slow_loop_fixture["verifier"],
        preprocess_fn=track2_slow_loop_fixture["pre_fn"],
        postprocess_fn=track2_slow_loop_fixture["post_fn"],
        seed=42,
    )
    record = executor.execute_update(
        adapter,
        track2_slow_loop_fixture["ticket"],
        strategy_name=STRATEGY_CONTROLLED_SLOW_LOOP,
        forbidden_holdout_ids=bundle.sealed_holdout_ids,
        context={"controlled_steps": 240},
    )

    assert record.accepted is True
    assert record.rejection_reason == ""
    assert record.pool0_replay_count == bundle.pool0_train_backbone.size
    ticket_ids = track2_slow_loop_fixture["ticket"].cleaned_ood_sample_ids
    assert record.pool2_sample_count == len(ticket_ids)
    assert record.final_active_sha256 == record.candidate_sha256
    assert record.final_active_sha256 != sha256_v1

    sha256_v2 = adapter.weight_fingerprint()
    assert sha256_v2 == record.final_active_sha256
    assert adapter.all_parameters_frozen() is True

    # Run inference in both regimes and assert bit-exact weight immutability.
    _ = adapter.predict(bundle.pool1_id_holdout.frames[:8], regime="base")
    _ = adapter.predict(bundle.pool3_ood_holdout["dyn_ood"].frames[:8], regime="dyn_ood")
    assert adapter.weight_fingerprint() == sha256_v2
    assert adapter.verify_frozen(sha256_v2) is True


def test_v2_joint_recovery_on_sealed_pool3_dyn_ood_and_zero_id_regression(
    track2_slow_loop_fixture: dict,
) -> None:
    bundle = track2_slow_loop_fixture["bundle"]
    verifier = track2_slow_loop_fixture["verifier"]
    pre_fn = track2_slow_loop_fixture["pre_fn"]
    post_fn = track2_slow_loop_fixture["post_fn"]
    adapter = _fresh_v1_adapter(track2_slow_loop_fixture)

    # Measure v1 sealed Pool-3 Dyn-OOD error before slow-loop update.
    v1_p3_dyn = verifier.run_harness_on_split(
        adapter,
        bundle.pool3_ood_holdout["dyn_ood"],
        preprocess_fn=pre_fn,
        postprocess_fn=post_fn,
        regime="base",
    )
    assert float(v1_p3_dyn.extra_metrics["dyn_mse"]) > 0.015

    executor = Track2JEPASlowLoopExecutor(
        bundle=bundle,
        verifier=verifier,
        preprocess_fn=pre_fn,
        postprocess_fn=post_fn,
        seed=42,
    )
    record = executor.execute_update(
        adapter,
        track2_slow_loop_fixture["ticket"],
        strategy_name=STRATEGY_CONTROLLED_SLOW_LOOP,
        forbidden_holdout_ids=bundle.sealed_holdout_ids,
        context={"controlled_steps": 240},
    )
    assert record.accepted is True

    # Evaluate promoted v2 on permanently sealed Pool 1 (ID) & Pool 3 (Dyn-OOD).
    v2_id = verifier.run_harness_on_split(
        adapter,
        bundle.pool1_id_holdout,
        preprocess_fn=pre_fn,
        postprocess_fn=post_fn,
        regime=resolve_operating_regime(bundle.pool1_id_holdout.split_name, adapter=adapter),
    )
    g3_ok, _ = verifier.check_id_zero_regression(v2_id)
    assert g3_ok is True

    v2_p3_dyn = verifier.run_harness_on_split(
        adapter,
        bundle.pool3_ood_holdout["dyn_ood"],
        preprocess_fn=pre_fn,
        postprocess_fn=post_fn,
        id_zero_regression_ok=g3_ok,
        regime=resolve_operating_regime(
            bundle.pool3_ood_holdout["dyn_ood"].split_name, adapter=adapter
        ),
    )
    assert float(v2_p3_dyn.extra_metrics["safety_pass_rate"]) == 1.0
    assert float(v2_p3_dyn.extra_metrics["dyn_mse"]) <= 0.015
    assert float(v2_p3_dyn.extra_metrics["pos_r2"]) > 0.65
    assert float(v2_p3_dyn.extra_metrics["acc"]) == pytest.approx(
        float(v1_p3_dyn.extra_metrics["acc"]), abs=1e-6
    )
    assert float(v2_p3_dyn.extra_metrics["acc"]) >= 0.95


def test_track2_closed_loop_cli_end_to_end(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    out_dir = tmp_path / "out"
    cmd = [
        sys.executable,
        "-m",
        "tracks.track2_world_model_ood.run_benchmark",
        "--mode",
        "closed-loop",
        "--workspace-dir",
        str(ws_dir),
        "--output-dir",
        str(out_dir),
        "--train-steps",
        "200",
        "--naive-steps",
        "100",
        "--controlled-steps",
        "240",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    summary_file = out_dir / "closed_loop_summary.json"
    assert summary_file.is_file()
    summary = json.loads(summary_file.read_text(encoding="utf-8"))

    assert summary["mode"] == "closed-loop"
    assert summary["zero_llm_api_calls"] is True
    assert summary["backbone_lifecycle"]["naive_rollback_bit_exact"] is True
    assert summary["backbone_lifecycle"]["v2_frozen_bit_exact"] is True
    assert summary["backbone_lifecycle"]["sha256_changed"] is True
    assert summary["stage2_naive_no_replay"]["accepted"] is False
    assert summary["stage3_controlled_slow_loop"]["accepted"] is True
    stage4 = summary["stage4_v2_plus_outer_harness_sealed"]
    assert stage4["post_v2_escalation_ticket_issued"] is False
    assert float(stage4["dyn_ood_holdout"]["dyn_mse"]) <= 0.015
