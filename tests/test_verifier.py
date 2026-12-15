# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Unit tests for TwoStageHardGateVerifier and protocol data contracts."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest

from phys_harness.protocol import (
    EscalationTicket,
    FrozenModelAdapter,
    GateCheckResult,
)
from phys_harness.verifier import TwoStageHardGateVerifier


class DummyPhysicsVerifier(TwoStageHardGateVerifier):
    """Simple verifier used to test two-stage scoring and batch aggregation."""

    def check_sample(
        self,
        sample: dict[str, Any],
        prediction: dict[str, Any],
    ) -> tuple[list[GateCheckResult], float, dict[str, float]]:
        if prediction.get("raise_error"):
            raise RuntimeError("simulated harness crash")
        gates = [
            GateCheckResult(
                name=f"gate_{idx}",
                passed=bool(flag),
                value=1.0 if flag else 0.0,
                threshold=1.0,
            )
            for idx, flag in enumerate(prediction["gate_flags"])
        ]
        return gates, float(prediction["raw_subscore"]), {"err": float(prediction.get("err", 0.0))}


class DummyFrozenAdapter(FrozenModelAdapter):
    """Minimal FrozenModelAdapter backed by an in-memory numpy array."""

    def __init__(self, weights: np.ndarray) -> None:
        self._weights = weights

    @property
    def model_id(self) -> str:
        return "dummy-jepa-cpu-v0"

    def predict(self, inputs: np.ndarray, **kwargs: Any) -> np.ndarray:
        return inputs @ self._weights

    def weight_fingerprint(self) -> str:
        return self.sha256_from_chunks([self._weights.tobytes()])


def test_all_gates_pass_score_in_090_to_100() -> None:
    verifier = DummyPhysicsVerifier()
    gates = [
        GateCheckResult(name="so3_ortho", passed=True),
        GateCheckResult(name="reproj_err", passed=True),
        GateCheckResult(name="finite_output", passed=True),
    ]

    passed_low, score_low, sub_low = verifier.compute_two_stage_score(gates, 0.0)
    assert passed_low is True
    assert score_low == pytest.approx(0.90)
    assert sub_low == pytest.approx(0.0)

    passed_mid, score_mid, sub_mid = verifier.compute_two_stage_score(gates, 0.65)
    assert passed_mid is True
    assert 0.90 <= score_mid <= 1.00
    assert score_mid == pytest.approx(0.965)
    assert sub_mid == pytest.approx(0.65)

    passed_high, score_high, _ = verifier.compute_two_stage_score(gates, 1.5)
    assert passed_high is True
    assert score_high == pytest.approx(1.00)

    # Non-finite raw subscore clamps cleanly to 0.0 -> score 0.90.
    passed_nan, score_nan, sub_nan = verifier.compute_two_stage_score(gates, math.nan)
    assert passed_nan is True
    assert sub_nan == pytest.approx(0.0)
    assert score_nan == pytest.approx(0.90)


def test_any_failed_gate_strictly_capped_at_020() -> None:
    verifier = DummyPhysicsVerifier()
    # 9 of 10 gates pass + raw_subscore = 1.0 (or even >1.0) must still be <= 0.20.
    gates = [GateCheckResult(name=f"g{i}", passed=(i < 9)) for i in range(10)]
    passed, score, _ = verifier.compute_two_stage_score(gates, 1.0)
    assert passed is False
    assert score <= 0.20
    assert score == pytest.approx(0.20 * 0.9 * 1.0)

    # Even with oversized raw_subscore=999.0, clamp prevents exceeding 0.20.
    passed2, score2, _ = verifier.compute_two_stage_score(gates, 999.0)
    assert passed2 is False
    assert score2 <= 0.20
    assert score2 == pytest.approx(0.18)

    # Zero passed gates -> score 0.0.
    all_fail = [GateCheckResult(name="g0", passed=False), GateCheckResult(name="g1", passed=False)]
    passed3, score3, _ = verifier.compute_two_stage_score(all_fail, 1.0)
    assert passed3 is False
    assert score3 == pytest.approx(0.0)


def test_evaluate_batch_aggregates_report_and_handles_exceptions() -> None:
    verifier = DummyPhysicsVerifier()
    samples = [{"sample_id": "s1"}, {"sample_id": "s2"}, {"sample_id": "s3"}]
    predictions = [
        {"gate_flags": [True, True], "raw_subscore": 0.5, "err": 0.1},
        {"gate_flags": [True, False], "raw_subscore": 1.0, "err": 2.5},
        {"raise_error": True},
    ]

    report = verifier.evaluate_batch(
        split_name="id_holdout",
        samples=samples,
        predictions=predictions,
        extra_metrics={"seed": 42},
    )

    assert report.split_name == "id_holdout"
    assert report.total_count == 3
    assert report.pass_count == 1
    assert report.pass_rate == pytest.approx(1 / 3)
    assert report.sample_results[0].score == pytest.approx(0.95)
    assert report.sample_results[1].score == pytest.approx(0.10)
    assert report.sample_results[2].score == pytest.approx(0.0)
    assert report.sample_results[2].error is not None
    assert report.mean_score == pytest.approx((0.95 + 0.10 + 0.0) / 3)
    assert report.raw_mean_score == pytest.approx((0.5 + 1.0 + 0.0) / 3)
    assert report.extra_metrics["seed"] == 42


def test_frozen_model_adapter_sha256_tamper_detection() -> None:
    weights = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    adapter = DummyFrozenAdapter(weights)
    baseline_fp = adapter.weight_fingerprint()

    assert len(baseline_fp) == 64
    assert adapter.verify_frozen(baseline_fp) is True

    # Mutating a single weight must invalidate the frozen fingerprint.
    weights[0, 0] = 1.0001
    assert adapter.verify_frozen(baseline_fp) is False


def test_escalation_ticket_serialization() -> None:
    ticket = EscalationTicket(
        track_name="track2_world_model_ood",
        cycle=5,
        reason="Dynamics shift persists after outer-loop saturation.",
        saturation_rounds=3,
        diagnostics_summary={"erank_ratio": 0.85, "ood_error": 0.42},
        cleaned_ood_sample_ids=["ood_001", "ood_002"],
        recommended_action="Run slow-loop fine-tuning.",
    )
    payload = json.loads(ticket.to_json())
    assert payload["track_name"] == "track2_world_model_ood"
    assert payload["cycle"] == 5
    assert payload["cleaned_ood_sample_ids"] == ["ood_001", "ood_002"]
    assert payload == ticket.to_dict()
