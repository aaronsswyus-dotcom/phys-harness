# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Unit tests for FlywheelController zero-leakage and fast-slow escalation protocol."""

from __future__ import annotations

import json

import pytest

from phys_harness.flywheel import FlywheelController


def test_reflow_pool_enforces_zero_holdout_leakage() -> None:
    ctrl = FlywheelController(
        track_name="track2_world_model_ood",
        sealed_holdout_ids=["holdout_001", "holdout_002"],
        patience=2,
    )

    added = ctrl.add_reflow_samples(["ood_101", "ood_102", "ood_101"])
    assert added == ["ood_101", "ood_102"]
    assert ctrl.reflow_pool == ["ood_101", "ood_102"]

    with pytest.raises(ValueError, match="Zero-leakage violation"):
        ctrl.add_reflow_samples(["ood_103", "holdout_002"])

    # Pool must remain uncontaminated after rejected addition.
    assert ctrl.reflow_pool == ["ood_101", "ood_102"]


def test_observation_or_collapse_ood_does_not_trigger_escalation() -> None:
    ctrl = FlywheelController(
        track_name="track2_world_model_ood",
        sealed_holdout_ids=["holdout_001"],
        patience=2,
        min_gain=1e-4,
    )
    ctrl.add_reflow_samples(["ood_obs_01", "ood_obs_02"])

    # Drive outer loop into saturation (cycle 1 sets best, cycles 2 & 3 make no gain).
    assert ctrl.record_cycle(1, train_score=0.92, id_score=0.91) is False
    assert ctrl.record_cycle(2, train_score=0.92, id_score=0.91) is False
    assert ctrl.record_cycle(3, train_score=0.92, id_score=0.91) is True

    # Case 1: Safety / contract gate has not reached 100% -> leave to outer loop.
    ticket_unsafe = ctrl.evaluate_escalation(
        cycle=3,
        safety_pass_rate=0.85,
        erank_ratio=0.90,
        min_erank_ratio=0.60,
        ood_core_error=0.45,
        max_tolerated_ood_error=0.10,
    )
    assert ticket_unsafe is None

    # Case 2: Safety passes, but latent eRank is collapsed -> observation/front-end OOD -> None.
    ticket_collapsed = ctrl.evaluate_escalation(
        cycle=3,
        safety_pass_rate=1.0,
        erank_ratio=0.35,
        min_erank_ratio=0.60,
        ood_core_error=0.45,
        max_tolerated_ood_error=0.10,
    )
    assert ticket_collapsed is None

    # Case 3: Everything healthy and OOD error already below tolerance -> no escalation needed.
    ticket_ok_error = ctrl.evaluate_escalation(
        cycle=3,
        safety_pass_rate=1.0,
        erank_ratio=0.88,
        min_erank_ratio=0.60,
        ood_core_error=0.05,
        max_tolerated_ood_error=0.10,
    )
    assert ticket_ok_error is None


def test_dynamics_ood_with_saturated_healthy_outer_loop_issues_escalation_ticket() -> None:
    ctrl = FlywheelController(
        track_name="track2_world_model_ood",
        sealed_holdout_ids=["holdout_A", "holdout_B"],
        patience=2,
        min_gain=1e-4,
    )
    ctrl.add_reflow_samples(["ood_dyn_01", "ood_dyn_02", "ood_dyn_03"])

    # Before saturation, escalation must NOT fire.
    ctrl.record_cycle(1, train_score=0.93, id_score=0.92)
    assert (
        ctrl.evaluate_escalation(
            cycle=1,
            safety_pass_rate=1.0,
            erank_ratio=0.85,
            min_erank_ratio=0.60,
            ood_core_error=0.55,
            max_tolerated_ood_error=0.10,
        )
        is None
    )

    # Two consecutive stagnant cycles -> saturated.
    ctrl.record_cycle(2, train_score=0.93001, id_score=0.92)
    assert ctrl.record_cycle(3, train_score=0.93002, id_score=0.92) is True

    # Hold-out leak passed directly to evaluate_escalation must still raise ValueError.
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        ctrl.evaluate_escalation(
            cycle=3,
            safety_pass_rate=1.0,
            erank_ratio=0.85,
            min_erank_ratio=0.60,
            ood_core_error=0.55,
            max_tolerated_ood_error=0.10,
            cleaned_ood_sample_ids=["ood_dyn_01", "holdout_A"],
        )

    # All 4 escalation criteria satisfied -> issues structured EscalationTicket.
    ticket = ctrl.evaluate_escalation(
        cycle=3,
        safety_pass_rate=1.0,
        erank_ratio=0.85,
        min_erank_ratio=0.60,
        ood_core_error=0.55,
        max_tolerated_ood_error=0.10,
        diagnostics_extra={"gravity_shift_detected": True},
    )
    assert ticket is not None
    assert ticket.track_name == "track2_world_model_ood"
    assert ticket.cycle == 3
    assert ticket.saturation_rounds == 2
    assert ticket.cleaned_ood_sample_ids == ["ood_dyn_01", "ood_dyn_02", "ood_dyn_03"]
    assert ticket.diagnostics_summary["erank_ratio"] == pytest.approx(0.85)
    assert ticket.diagnostics_summary["ood_core_error"] == pytest.approx(0.55)
    assert ticket.diagnostics_summary["gravity_shift_detected"] is True

    parsed = json.loads(ticket.to_json())
    assert parsed["track_name"] == "track2_world_model_ood"
    assert parsed["cleaned_ood_sample_ids"] == ["ood_dyn_01", "ood_dyn_02", "ood_dyn_03"]
