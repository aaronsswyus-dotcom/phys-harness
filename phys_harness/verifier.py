# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Two-stage serial physical hard-gate verifier base class."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np

from phys_harness.protocol import EvalReport, EvalSampleResult, GateCheckResult


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp a numeric score into [low, high], mapping non-finite values to low."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return low
    if not math.isfinite(numeric):
        return low
    return max(low, min(high, numeric))


class TwoStageHardGateVerifier(ABC):
    """Base verifier enforcing strict two-stage physical hard-gate scoring.

    Scoring contract:
      - If ALL hard gates pass:
            score = 0.90 + 0.10 * clamp(raw_weighted_subscore, 0.0, 1.0)
      - If ANY hard gate fails:
            score = min(
                0.20,
                0.20 * (passed_gates / total_gates) * clamp(raw_weighted_subscore, 0.0, 1.0),
            )

    This eliminates reward hacking where a candidate violates hard physical
    constraints yet still obtains a high aggregate score via partial credit.
    """

    PASS_BASE: float = 0.90
    PASS_SPAN: float = 0.10
    FAIL_CAP: float = 0.20

    @abstractmethod
    def check_sample(
        self,
        sample: Any,
        prediction: Any,
    ) -> tuple[Sequence[GateCheckResult], float, dict[str, float]]:
        """Evaluate hard gates and raw subscore for a single sample.

        Returns:
            A 3-tuple of:
              - gate_results: sequence of GateCheckResult entries.
              - raw_weighted_subscore: continuous quality subscore (clamped to [0, 1]).
              - metrics: optional diagnostic scalar metrics for this sample.
        """

    @classmethod
    def compute_two_stage_score(
        cls,
        gate_results: Sequence[GateCheckResult],
        raw_weighted_subscore: float,
    ) -> tuple[bool, float, float]:
        """Apply the two-stage scoring formula to gate outcomes and raw subscore."""
        clamped_sub = clamp(raw_weighted_subscore, 0.0, 1.0)
        total_gates = len(gate_results)
        if total_gates == 0:
            return True, cls.PASS_BASE + cls.PASS_SPAN * clamped_sub, clamped_sub

        passed_gates = sum(1 for gate in gate_results if gate.passed)
        if passed_gates == total_gates:
            score = cls.PASS_BASE + cls.PASS_SPAN * clamped_sub
            return True, score, clamped_sub

        gate_ratio = passed_gates / total_gates
        score = min(cls.FAIL_CAP, cls.FAIL_CAP * gate_ratio * clamped_sub)
        return False, score, clamped_sub

    def evaluate_sample(
        self,
        sample_id: str,
        sample: Any,
        prediction: Any,
        *,
        catch_exceptions: bool = True,
    ) -> EvalSampleResult:
        """Evaluate one sample and wrap the outcome into an EvalSampleResult."""
        try:
            gate_results, raw_subscore, metrics = self.check_sample(sample, prediction)
            gate_list = list(gate_results)
            passed, score, clamped_sub = self.compute_two_stage_score(gate_list, raw_subscore)
            return EvalSampleResult(
                sample_id=sample_id,
                passed=passed,
                score=score,
                raw_subscore=clamped_sub,
                gate_results=gate_list,
                metrics=dict(metrics),
                error=None,
            )
        except Exception as exc:  # noqa: BLE001
            if not catch_exceptions:
                raise
            return EvalSampleResult(
                sample_id=sample_id,
                passed=False,
                score=0.0,
                raw_subscore=0.0,
                gate_results=[
                    GateCheckResult(
                        name="runtime_exception",
                        passed=False,
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                ],
                metrics={},
                error=f"{type(exc).__name__}: {exc}",
            )

    @staticmethod
    def _infer_sample_id(sample: Any, index: int) -> str:
        if isinstance(sample, dict):
            for key in ("sample_id", "id", "token"):
                if key in sample and sample[key] is not None:
                    return str(sample[key])
        for attr in ("sample_id", "id", "token"):
            val = getattr(sample, attr, None)
            if val is not None:
                return str(val)
        return f"sample_{index}"

    def evaluate_batch(
        self,
        split_name: str,
        samples: Sequence[Any],
        predictions: Sequence[Any],
        *,
        sample_ids: Sequence[str] | None = None,
        extra_metrics: dict[str, Any] | None = None,
        catch_exceptions: bool = True,
    ) -> EvalReport:
        """Evaluate a batch of samples and aggregate them into a standard EvalReport."""
        if len(samples) != len(predictions):
            raise ValueError(
                f"Length mismatch: got {len(samples)} samples and {len(predictions)} predictions."
            )
        if sample_ids is not None and len(sample_ids) != len(samples):
            raise ValueError(
                f"Length mismatch: got {len(sample_ids)} sample_ids for {len(samples)} samples."
            )

        results: list[EvalSampleResult] = []
        for idx, (sample, prediction) in enumerate(zip(samples, predictions, strict=True)):
            sid = (
                str(sample_ids[idx])
                if sample_ids is not None
                else self._infer_sample_id(sample, idx)
            )
            results.append(
                self.evaluate_sample(
                    sample_id=sid,
                    sample=sample,
                    prediction=prediction,
                    catch_exceptions=catch_exceptions,
                )
            )

        total_count = len(results)
        pass_count = sum(1 for item in results if item.passed)
        if total_count > 0:
            mean_score = float(np.mean([item.score for item in results]))
            raw_mean_score = float(np.mean([item.raw_subscore for item in results]))
        else:
            mean_score = 0.0
            raw_mean_score = 0.0

        return EvalReport(
            split_name=split_name,
            pass_count=pass_count,
            total_count=total_count,
            mean_score=mean_score,
            raw_mean_score=raw_mean_score,
            sample_results=results,
            extra_metrics=dict(extra_metrics or {}),
        )
