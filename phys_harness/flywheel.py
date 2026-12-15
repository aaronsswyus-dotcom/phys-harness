# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Static saturation detector, zero-leakage OOD reflow, and fast-slow escalation protocol."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from phys_harness.protocol import EscalationTicket


@dataclass(slots=True)
class CycleObservation:
    """Recorded metrics for a single outer-loop evolution cycle."""

    cycle: int
    train_score: float
    id_score: float


class FlywheelController:
    """Manages OOD zero-leakage reflow, saturation detection, and slow-loop escalation."""

    def __init__(
        self,
        track_name: str,
        *,
        sealed_holdout_ids: Iterable[str] = (),
        patience: int = 3,
        min_gain: float = 1e-4,
        perfect_train_score: float = 0.9999,
    ) -> None:
        if patience < 1:
            raise ValueError("patience must be >= 1.")
        self.track_name = track_name
        self._sealed_holdout_ids: frozenset[str] = frozenset(
            str(sid) for sid in sealed_holdout_ids
        )
        self.patience = patience
        self.min_gain = min_gain
        self.perfect_train_score = perfect_train_score

        self._reflow_pool: list[str] = []
        self._reflow_set: set[str] = set()
        self._history: list[CycleObservation] = []
        self._best_tracked_score: float | None = None
        self._no_gain_streak: int = 0

    @property
    def sealed_holdout_ids(self) -> frozenset[str]:
        """Immutable set of sealed hold-out sample IDs forbidden from reflow."""
        return self._sealed_holdout_ids

    @property
    def reflow_pool(self) -> list[str]:
        """Current ordered list of leak-checked reflow sample IDs."""
        return list(self._reflow_pool)

    @property
    def saturation_rounds(self) -> int:
        """Current count of consecutive cycles without significant score gain."""
        return self._no_gain_streak

    @property
    def history(self) -> list[CycleObservation]:
        """Recorded cycle score history."""
        return list(self._history)

    def _assert_no_holdout_leakage(self, sample_ids: Iterable[str]) -> list[str]:
        normalized = [str(sid) for sid in sample_ids]
        leaked = sorted(set(normalized).intersection(self._sealed_holdout_ids))
        if leaked:
            raise ValueError(
                f"Zero-leakage violation: hold-out sample IDs cannot enter reflow or "
                f"escalation pools: {leaked}"
            )
        return normalized

    def add_reflow_samples(self, sample_ids: Iterable[str]) -> list[str]:
        """Add cleaned OOD sample IDs to the reflow pool after zero-leakage validation.

        Raises:
            ValueError: If any sample ID overlaps ``sealed_holdout_ids``.
        """
        validated = self._assert_no_holdout_leakage(sample_ids)
        added: list[str] = []
        for sid in validated:
            if sid not in self._reflow_set:
                self._reflow_set.add(sid)
                self._reflow_pool.append(sid)
                added.append(sid)
        return added

    def record_cycle(self, cycle: int, *, train_score: float, id_score: float) -> bool:
        """Record a cycle's scores and return whether the outer loop is now saturated."""
        self._history.append(
            CycleObservation(cycle=cycle, train_score=train_score, id_score=id_score)
        )
        if self._best_tracked_score is None:
            self._best_tracked_score = train_score
            self._no_gain_streak = 0
        elif train_score > self._best_tracked_score + self.min_gain:
            self._best_tracked_score = train_score
            self._no_gain_streak = 0
        else:
            self._no_gain_streak += 1
        return self.is_saturated()

    def is_saturated(self, *, latest_train_score: float | None = None) -> bool:
        """Return True if Train reached perfection or patience rounds passed with no gain."""
        score_to_check = latest_train_score
        if score_to_check is None and self._history:
            score_to_check = self._history[-1].train_score
        if score_to_check is not None and score_to_check >= self.perfect_train_score:
            return True
        return self._no_gain_streak >= self.patience

    def evaluate_escalation(
        self,
        *,
        cycle: int,
        safety_pass_rate: float,
        ood_core_error: float,
        max_tolerated_ood_error: float,
        cleaned_ood_sample_ids: Sequence[str] | None = None,
        erank_ratio: float | None = None,
        min_erank_ratio: float = 0.5,
        min_safety_pass_rate: float = 1.0,
        diagnostics_extra: dict[str, Any] | None = None,
        recommended_action: str = (
            "Trigger slow-loop inner world-model update using cleaned OOD dynamics samples."
        ),
    ) -> EscalationTicket | None:
        """Decide whether to escalate from fast outer-loop harness RSI to slow inner retraining.

        Issues an ``EscalationTicket`` ONLY when ALL four criteria hold:
          1. Outer loop is saturated (patience rounds without gain or Train perfection).
          2. Deterministic safety / contract gates pass completely (``safety_pass_rate >= min``).
          3. If latent health ``erank_ratio`` is provided, representation is not collapsed
             (``erank_ratio >= min_erank_ratio``).
          4. Target OOD core dynamics error remains above ``max_tolerated_ood_error``.

        Returns ``None`` if outer-loop harness repair is still appropriate (e.g., safety
        gates failing or front-end representation collapse) or if OOD error is acceptable.
        """
        candidate_ood_ids = (
            self._assert_no_holdout_leakage(cleaned_ood_sample_ids)
            if cleaned_ood_sample_ids is not None
            else list(self._reflow_pool)
        )

        # Criterion 1: Outer loop must be saturated.
        if not self.is_saturated():
            return None

        # Criterion 2: Deterministic safety / contract hard gates must pass.
        if safety_pass_rate < min_safety_pass_rate:
            return None

        # Criterion 3: Representation must not exhibit front-end collapse.
        if erank_ratio is not None and erank_ratio < min_erank_ratio:
            return None

        # Criterion 4: Core OOD dynamics error must still exceed tolerance.
        if ood_core_error <= max_tolerated_ood_error:
            return None

        diagnostics: dict[str, Any] = {
            "safety_pass_rate": safety_pass_rate,
            "min_safety_pass_rate": min_safety_pass_rate,
            "ood_core_error": ood_core_error,
            "max_tolerated_ood_error": max_tolerated_ood_error,
            "erank_ratio": erank_ratio,
            "min_erank_ratio": min_erank_ratio,
            "best_train_score": self._best_tracked_score,
            "history_length": len(self._history),
        }
        if diagnostics_extra:
            diagnostics.update(diagnostics_extra)

        reason = (
            f"Outer-loop harness saturated (no_gain_streak={self._no_gain_streak}) "
            f"with safety_pass_rate={safety_pass_rate:.3f}"
            + (
                f", healthy erank_ratio={erank_ratio:.3f} >= {min_erank_ratio:.3f}"
                if erank_ratio is not None
                else ""
            )
            + f", yet OOD core error {ood_core_error:.4f} exceeds tolerance "
            f"{max_tolerated_ood_error:.4f}."
        )

        return EscalationTicket(
            track_name=self.track_name,
            cycle=cycle,
            reason=reason,
            saturation_rounds=self._no_gain_streak,
            diagnostics_summary=diagnostics,
            cleaned_ood_sample_ids=candidate_ood_ids,
            recommended_action=recommended_action,
        )
