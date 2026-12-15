# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Clean-room slow-loop weight evolution executor and atomic SHA-256 refreeze gate."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from phys_harness.protocol import EscalationTicket, FrozenModelAdapter


@dataclass(slots=True)
class WeightGateDecision:
    """Read-only acceptance verdict for a candidate slow-loop weight update."""

    accepted: bool
    reason: str
    id_metrics: dict[str, Any] = field(default_factory=dict)
    ood_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class WeightTransitionRecord:
    """Tamper-evident audit ledger entry for a single slow-loop weight transition."""

    track_name: str
    strategy_name: str
    ticket_cycle: int
    source_sha256: str
    candidate_sha256: str
    final_active_sha256: str
    accepted: bool
    rejection_reason: str
    pool2_sample_count: int
    pool0_replay_count: int
    id_metrics_before: dict[str, Any]
    id_metrics_after: dict[str, Any]
    ood_metrics_before: dict[str, Any]
    ood_metrics_after: dict[str, Any]
    train_steps: int
    elapsed_seconds: float
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Serialize transition record to a JSON-compatible dictionary."""
        return {
            "track_name": self.track_name,
            "strategy_name": self.strategy_name,
            "ticket_cycle": self.ticket_cycle,
            "source_sha256": self.source_sha256,
            "candidate_sha256": self.candidate_sha256,
            "final_active_sha256": self.final_active_sha256,
            "accepted": self.accepted,
            "rejection_reason": self.rejection_reason,
            "pool2_sample_count": self.pool2_sample_count,
            "pool0_replay_count": self.pool0_replay_count,
            "id_metrics_before": dict(self.id_metrics_before),
            "id_metrics_after": dict(self.id_metrics_after),
            "ood_metrics_before": dict(self.ood_metrics_before),
            "ood_metrics_after": dict(self.ood_metrics_after),
            "train_steps": self.train_steps,
            "elapsed_seconds": self.elapsed_seconds,
            "created_at_utc": self.created_at_utc,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize transition record to a formatted UTF-8 JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


class SlowLoopExecutor(ABC):
    """Abstract transaction manager for gated slow-loop inner world-model updates.

    Enforces four invariants on every inner-loop weight update:
      1. **Zero-Leakage Provenance**: ``ticket.cleaned_ood_sample_ids`` must be non-empty
         and strictly disjoint from all sealed Hold-out IDs (``Pool 1`` & ``Pool 3``).
      2. **Transactional Snapshot**: captures a deep weight snapshot before gradient steps.
      3. **Read-Only WeightGate**: re-freezes candidate weights (``eval()`` +
         ``requires_grad_(False)``) and validates ID zero-regression + OOD diagnostics.
      4. **Atomic Rollback or SHA-256 Re-Freeze**: rejected updates are bit-exactly
         rolled back to ``source_sha256``; accepted updates lock in ``sha256_v2``.
    """

    @staticmethod
    def validate_ticket_zero_leakage(
        ticket: EscalationTicket,
        forbidden_holdout_ids: Iterable[str],
    ) -> list[str]:
        """Validate that ticket OOD sample IDs are non-empty and free of hold-out leakage.

        Raises:
            ValueError: If ``cleaned_ood_sample_ids`` is empty or overlaps
                ``forbidden_holdout_ids``.
        """
        cleaned_ids = [str(sid) for sid in ticket.cleaned_ood_sample_ids]
        if not cleaned_ids:
            raise ValueError(
                "Zero-leakage check failed: EscalationTicket.cleaned_ood_sample_ids is empty."
            )
        forbidden = frozenset(str(sid) for sid in forbidden_holdout_ids)
        leaked = sorted(set(cleaned_ids).intersection(forbidden))
        if leaked:
            raise ValueError(
                "Zero-leakage violation: EscalationTicket contains sealed Hold-out sample IDs "
                f"forbidden from slow-loop training: {leaked}"
            )
        return cleaned_ids

    @abstractmethod
    def snapshot_adapter(self, adapter: FrozenModelAdapter) -> Any:
        """Capture an isolated deep copy of all adapter weights and runtime state."""

    @abstractmethod
    def restore_adapter(self, adapter: FrozenModelAdapter, snapshot: Any) -> None:
        """Atomically restore adapter weights and runtime state from ``snapshot``."""

    @abstractmethod
    def freeze_adapter(self, adapter: FrozenModelAdapter) -> str:
        """Set ``eval()``, disable gradients on all parameters, and return SHA-256 digest."""

    @abstractmethod
    def measure_baseline_metrics(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        context: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Measure read-only (id_metrics_before, ood_metrics_before) prior to weight update."""

    @abstractmethod
    def apply_weight_update(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        validated_ood_ids: list[str],
        context: dict[str, Any],
    ) -> dict[str, int]:
        """Perform inner-loop training strictly on validated Pool-2 IDs (+ optional Pool-0).

        Returns:
            Dictionary containing ``pool2_sample_count``, ``pool0_replay_count``, and
            ``train_steps``.
        """

    @abstractmethod
    def evaluate_weight_gate(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        baseline_id_metrics: dict[str, Any],
        baseline_ood_metrics: dict[str, Any],
        context: dict[str, Any],
    ) -> WeightGateDecision:
        """Evaluate frozen candidate weights against read-only ID zero-regression & OOD gates."""

    def execute_update(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        forbidden_holdout_ids: Iterable[str],
        context: dict[str, Any] | None = None,
    ) -> WeightTransitionRecord:
        """Run one transactional slow-loop update with hard-gate validation & atomic rollback."""
        validated_ood_ids = self.validate_ticket_zero_leakage(ticket, forbidden_holdout_ids)
        ctx = dict(context or {})

        t0 = time.perf_counter()
        source_sha256 = self.freeze_adapter(adapter)
        snapshot = self.snapshot_adapter(adapter)

        id_before, ood_before = self.measure_baseline_metrics(
            adapter,
            ticket,
            strategy_name=strategy_name,
            context=ctx,
        )

        train_stats = self.apply_weight_update(
            adapter,
            ticket,
            strategy_name=strategy_name,
            validated_ood_ids=validated_ood_ids,
            context=ctx,
        )

        # Re-freeze candidate strictly before read-only gate evaluation.
        candidate_sha256 = self.freeze_adapter(adapter)

        gate = self.evaluate_weight_gate(
            adapter,
            ticket,
            strategy_name=strategy_name,
            baseline_id_metrics=id_before,
            baseline_ood_metrics=ood_before,
            context=ctx,
        )

        if gate.accepted:
            final_active_sha256 = candidate_sha256
            rejection_reason = ""
            if not adapter.verify_frozen(final_active_sha256):
                raise RuntimeError(
                    "SlowLoopExecutor invariant violated: accepted adapter failed SHA-256 check."
                )
        else:
            self.restore_adapter(adapter, snapshot)
            final_active_sha256 = self.freeze_adapter(adapter)
            rejection_reason = gate.reason
            if final_active_sha256 != source_sha256:
                raise RuntimeError(
                    "Atomic weight rollback failed: restored fingerprint "
                    f"'{final_active_sha256}' != source '{source_sha256}'."
                )

        elapsed_s = round(time.perf_counter() - t0, 3)
        return WeightTransitionRecord(
            track_name=ticket.track_name,
            strategy_name=strategy_name,
            ticket_cycle=ticket.cycle,
            source_sha256=source_sha256,
            candidate_sha256=candidate_sha256,
            final_active_sha256=final_active_sha256,
            accepted=gate.accepted,
            rejection_reason=rejection_reason,
            pool2_sample_count=int(train_stats.get("pool2_sample_count", len(validated_ood_ids))),
            pool0_replay_count=int(train_stats.get("pool0_replay_count", 0)),
            id_metrics_before=id_before,
            id_metrics_after=gate.id_metrics,
            ood_metrics_before=ood_before,
            ood_metrics_after=gate.ood_metrics,
            train_steps=int(train_stats.get("train_steps", 0)),
            elapsed_seconds=elapsed_s,
        )
