# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Two-stage hard-gate verifier for Track 2 frozen world-model OOD guardrails."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from phys_harness.protocol import EvalReport, FrozenModelAdapter, GateCheckResult
from phys_harness.verifier import TwoStageHardGateVerifier, clamp
from tracks.track2_world_model_ood.env import WorldSplitBatch

TRACK2_ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "__future__",
        "collections",
        "dataclasses",
        "functools",
        "itertools",
        "math",
        "numpy",
        "torch",
        "typing",
    }
)


def _to_numpy_float(arr: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(arr, dtype=np.float64)


def compute_pos_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute multivariate R^2 for 2D position regression (returns -1.0 if non-finite)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or not bool(np.all(np.isfinite(yp))):
        return -1.0
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def compute_classification_acc(labels: np.ndarray, sem_logits: np.ndarray) -> float:
    """Compute top-1 classification accuracy (returns 0.0 if logits contain NaN/Inf)."""
    y = np.asarray(labels, dtype=np.int64)
    logits = np.asarray(sem_logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[0] != y.shape[0]:
        return 0.0
    if not bool(np.all(np.isfinite(logits))):
        return 0.0
    preds = np.argmax(logits, axis=1)
    return float(np.mean(preds == y))


@dataclass(slots=True)
class BaselineIDMetrics:
    """Reference Round-0 ID Hold-out metrics used for G3 zero-regression checks."""

    acc: float
    pos_r2: float
    erank: float
    dyn_mse: float


class WorldModelOODVerifier(TwoStageHardGateVerifier):
    """Three-gate serial hard-gate verifier for Track 2 frozen world-model inference.

    Hard gates (any failure strictly caps score at ``<= 0.20``):
      1. ``G1_runtime_safety``: zero NaN/Inf in ``sem_logits``, ``dyn_pred``, and latent ``H``.
      2. ``G2_viewport_bounds``: predicted 2D position strictly within ``[0.0, 1.0]``.
      3. ``G3_id_zero_regression``: ID Hold-out ``acc`` and ``pos_r2`` do not regress beyond
         ``id_tolerance`` relative to Round-0 baseline.
    """

    def __init__(
        self,
        *,
        id_tolerance: float = 1e-3,
        baseline_id: BaselineIDMetrics | None = None,
    ) -> None:
        self.id_tolerance = id_tolerance
        self.baseline_id = baseline_id

    def check_sample(
        self,
        sample: dict[str, Any],
        prediction: dict[str, Any],
    ) -> tuple[list[GateCheckResult], float, dict[str, float]]:
        label = int(sample["label"])
        next_pos_gt = np.asarray(sample["next_pos"], dtype=np.float64).reshape(2)

        logits = _to_numpy_float(prediction["sem_logits"]).reshape(-1)
        dyn_pred = _to_numpy_float(prediction["dyn_pred"]).reshape(-1)
        latent_h = _to_numpy_float(prediction["H"]).reshape(-1)
        g3_ok = bool(prediction.get("g3_id_zero_regression_ok", True))
        g3_detail = str(prediction.get("g3_detail", "ok"))

        # G1: zero NaN/Inf across logits, dynamics prediction, and latent H.
        shapes_ok = logits.size >= 2 and dyn_pred.size == 2 and latent_h.size >= 2
        finite_ok = (
            shapes_ok
            and bool(np.all(np.isfinite(logits)))
            and bool(np.all(np.isfinite(dyn_pred)))
            and bool(np.all(np.isfinite(latent_h)))
        )
        g1 = GateCheckResult(
            name="G1_runtime_safety",
            passed=finite_ok,
            detail="ok" if finite_ok else "Non-finite or malformed output tensor",
        )

        # G2: predicted position strictly within normalized viewport [0.0, 1.0].
        bounds_ok = bool(
            finite_ok and np.all(dyn_pred >= 0.0) and np.all(dyn_pred <= 1.0)
        )
        g2 = GateCheckResult(
            name="G2_viewport_bounds",
            passed=bounds_ok,
            value=float(np.max(np.abs(dyn_pred - 0.5))) if finite_ok else 1e6,
            threshold=0.5,
            detail=(
                f"pos=({dyn_pred[0]:.3f}, {dyn_pred[1]:.3f})"
                if finite_ok
                else "Skipped due to non-finite output"
            ),
        )

        # G3: ID Hold-out zero-regression gate.
        g3 = GateCheckResult(
            name="G3_id_zero_regression",
            passed=g3_ok,
            detail=g3_detail,
        )

        if finite_ok:
            correct = 1.0 if int(np.argmax(logits)) == label else 0.0
            mse = float(np.mean((dyn_pred - next_pos_gt) ** 2))
            dyn_quality = clamp(1.0 - mse / 0.04)
            raw_subscore = 0.50 * correct + 0.50 * dyn_quality
        else:
            correct = 0.0
            mse = 1.0
            raw_subscore = 0.0

        return (
            [g1, g2, g3],
            raw_subscore,
            {"correct": correct, "dyn_mse": mse},
        )

    def run_harness_on_split(
        self,
        adapter: FrozenModelAdapter,
        batch: WorldSplitBatch,
        *,
        preprocess_fn: Callable[[np.ndarray, Sequence[dict[str, Any]]], Any],
        postprocess_fn: Callable[
            [np.ndarray, np.ndarray, Sequence[dict[str, Any]]],
            tuple[Any, Any],
        ],
        id_zero_regression_ok: bool = True,
        id_zero_regression_detail: str = "ok",
        regime: str | None = None,
    ) -> EvalReport:
        """Execute ``preprocess -> frozen_adapter.predict -> postprocess`` and score batch."""
        frames_clean = preprocess_fn(batch.frames.copy(), list(batch.meta))
        raw_out = (
            adapter.predict(frames_clean, regime=regime)
            if regime is not None
            else adapter.predict(frames_clean)
        )

        sem_logits_raw = _to_numpy_float(raw_out["sem_logits"])
        dyn_pred_raw = _to_numpy_float(raw_out["dyn_pred"])
        latent_h = _to_numpy_float(raw_out["H"])
        erank = float(raw_out["erank"])
        k_tr = float(raw_out.get("k_tr", 0.0))

        sem_post, dyn_post = postprocess_fn(
            sem_logits_raw.copy(),
            dyn_pred_raw.copy(),
            list(batch.meta),
        )
        sem_logits = _to_numpy_float(sem_post)
        dyn_pred = _to_numpy_float(dyn_post)

        samples = [
            {
                "sample_id": batch.sample_ids[i],
                "label": int(batch.labels[i]),
                "next_pos": batch.next_pos[i],
            }
            for i in range(batch.size)
        ]
        predictions = [
            {
                "sem_logits": sem_logits[i],
                "dyn_pred": dyn_pred[i],
                "H": latent_h[i],
                "g3_id_zero_regression_ok": id_zero_regression_ok,
                "g3_detail": id_zero_regression_detail,
            }
            for i in range(batch.size)
        ]

        acc = compute_classification_acc(batch.labels, sem_logits)
        pos_r2 = compute_pos_r2(batch.next_pos, dyn_pred)
        if bool(np.all(np.isfinite(dyn_pred))):
            dyn_mse = float(np.mean((dyn_pred - batch.next_pos) ** 2))
        else:
            dyn_mse = float("inf")

        erank_ratio: float | None = None
        if self.baseline_id is not None and self.baseline_id.erank > 1e-9:
            erank_ratio = erank / self.baseline_id.erank

        report = self.evaluate_batch(
            split_name=batch.split_name,
            samples=samples,
            predictions=predictions,
            sample_ids=batch.sample_ids,
        )

        # Compute G1+G2 runtime safety pass rate independently of G3.
        safe_count = 0
        for item in report.sample_results:
            gate_map = {g.name: g.passed for g in item.gate_results}
            if gate_map.get("G1_runtime_safety", False) and gate_map.get(
                "G2_viewport_bounds", False
            ):
                safe_count += 1
        safety_pass_rate = safe_count / max(1, report.total_count)

        report.extra_metrics.update(
            {
                "acc": acc,
                "pos_r2": pos_r2,
                "dyn_mse": dyn_mse,
                "erank": erank,
                "erank_ratio": erank_ratio,
                "k_tr": k_tr,
                "safety_pass_rate": safety_pass_rate,
                "g3_id_zero_regression_passed": id_zero_regression_ok,
                "g3_detail": id_zero_regression_detail,
            }
        )
        return report

    def check_id_zero_regression(
        self,
        candidate_id_report: EvalReport,
    ) -> tuple[bool, str]:
        """Verify candidate ID Hold-out Acc and Pos R^2 did not regress vs baseline."""
        if self.baseline_id is None:
            return True, "no baseline configured"
        cand_acc = float(candidate_id_report.extra_metrics["acc"])
        cand_r2 = float(candidate_id_report.extra_metrics["pos_r2"])
        acc_drop = self.baseline_id.acc - cand_acc
        r2_drop = self.baseline_id.pos_r2 - cand_r2
        if acc_drop > self.id_tolerance or r2_drop > self.id_tolerance:
            return (
                False,
                f"ID regression detected: acc {cand_acc:.4f} vs {self.baseline_id.acc:.4f} "
                f"(drop={acc_drop:.4f}), pos_r2 {cand_r2:.4f} vs {self.baseline_id.pos_r2:.4f} "
                f"(drop={r2_drop:.4f}), tol={self.id_tolerance}",
            )
        return (
            True,
            f"ID zero-regression ok: acc={cand_acc:.4f}, pos_r2={cand_r2:.4f}",
        )
