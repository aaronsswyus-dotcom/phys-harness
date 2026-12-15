# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Blind Dual-RSI router (Harness RSI <-> JEPA RSI) and evolvable slow-loop protocol."""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from phys_harness.audit import AuditResult, HarnessAuditor
from phys_harness.intent_adapter import LatentTelemetry
from phys_harness.protocol import EscalationTicket, FrozenModelAdapter
from phys_harness.slow_loop import SlowLoopExecutor, WeightTransitionRecord


@dataclass(slots=True)
class RouterCalibrationProfile:
    """Dimensionless calibration baseline eliminating domain-specific absolute thresholds."""

    supply_demand_min_ratio: float = 1.0
    id_innovation_p95: float = 1.0
    innovation_alert_multiplier: float = 2.0
    guarded_fallback_multiplier: float = 1.5
    escalation_persistence_steps: int = 3
    bayes_sigma: float = 1.0
    bayes_weight_floor: float = 1e-4

    def __post_init__(self) -> None:
        if self.supply_demand_min_ratio <= 0.0:
            raise ValueError("supply_demand_min_ratio must be > 0.")
        if self.id_innovation_p95 <= 0.0:
            raise ValueError("id_innovation_p95 must be > 0.")
        if self.innovation_alert_multiplier <= 0.0:
            raise ValueError("innovation_alert_multiplier must be > 0.")
        if self.guarded_fallback_multiplier <= 0.0:
            raise ValueError("guarded_fallback_multiplier must be > 0.")
        if self.escalation_persistence_steps < 1:
            raise ValueError("escalation_persistence_steps must be >= 1.")
        if self.bayes_sigma <= 0.0:
            raise ValueError("bayes_sigma must be > 0.")
        if not (0.0 <= self.bayes_weight_floor < 0.5):
            raise ValueError("bayes_weight_floor must be in [0.0, 0.5).")

    @classmethod
    def from_id_innovations(
        cls,
        id_innovations: Sequence[float],
        **kwargs: Any,
    ) -> RouterCalibrationProfile:
        """Calibrate ``id_innovation_p95`` from a read-only in-distribution residual stream."""
        arr = np.asarray(id_innovations, dtype=np.float64)
        finite = arr[np.isfinite(arr) & (arr >= 0.0)]
        if finite.size == 0:
            raise ValueError("id_innovations must contain at least one finite non-negative value.")
        p95 = max(float(np.percentile(finite, 95.0)), 1e-8)
        return cls(id_innovation_p95=p95, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "supply_demand_min_ratio": float(self.supply_demand_min_ratio),
            "id_innovation_p95": float(self.id_innovation_p95),
            "innovation_alert_multiplier": float(self.innovation_alert_multiplier),
            "guarded_fallback_multiplier": float(self.guarded_fallback_multiplier),
            "escalation_persistence_steps": int(self.escalation_persistence_steps),
            "bayes_sigma": float(self.bayes_sigma),
            "bayes_weight_floor": float(self.bayes_weight_floor),
        }


@dataclass(slots=True)
class HarnessRepairTicket:
    """Ticket dispatched to outer-loop Harness RSI when latent supply-demand degrades."""

    track_name: str
    step: int
    trigger_reason: str
    supply_demand_ratio: float
    recent_telemetry_summary: dict[str, Any]
    affected_sample_ids: list[str]
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_name": self.track_name,
            "step": int(self.step),
            "trigger_reason": self.trigger_reason,
            "supply_demand_ratio": float(self.supply_demand_ratio),
            "recent_telemetry_summary": dict(self.recent_telemetry_summary),
            "affected_sample_ids": list(self.affected_sample_ids),
            "created_at_utc": self.created_at_utc,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


@dataclass(slots=True)
class RoutingDecision:
    """Per-step blind decision produced by ``BlindDualRSIRouter``."""

    execution_mode: str
    active_branch_weights: dict[str, float]
    harness_ticket: HarnessRepairTicket | None = None
    escalation_ticket: EscalationTicket | None = None
    normalized_innovation: float = 0.0
    supply_demand_ratio: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_mode": self.execution_mode,
            "active_branch_weights": dict(self.active_branch_weights),
            "harness_ticket": self.harness_ticket.to_dict() if self.harness_ticket else None,
            "escalation_ticket": (
                self.escalation_ticket.to_dict() if self.escalation_ticket else None
            ),
            "normalized_innovation": float(self.normalized_innovation),
            "supply_demand_ratio": float(self.supply_demand_ratio),
        }


class BlindDualRSIRouter:
    """Prior-free, domain-agnostic router coordinating Harness RSI and JEPA RSI.

    Operates strictly on normalized dimensionless telemetry without requiring explicit
    external regime labels:
      1. ``k_supply / q_demand < supply_demand_min_ratio`` -> dispatches
         ``HarnessRepairTicket`` to outer-loop Harness RSI (never falsely escalates).
      2. Healthy supply + ``normalized_innovation > guarded_fallback_multiplier`` ->
         switches ``execution_mode`` to ``'guarded'`` local verification immediately.
      3. Healthy supply + ``normalized_innovation > innovation_alert_multiplier`` for
         ``escalation_persistence_steps`` consecutive steps -> dispatches
         ``EscalationTicket`` to inner-loop JEPA RSI.
      4. Optional multi-branch innovation vector -> updates blind Bayesian hypothesis
         weights ``w_t^(m) \\propto w_{t-1}^(m) * exp(-r_norm_t^(m) / (2 * sigma^2))``.
    """

    def __init__(
        self,
        track_name: str,
        *,
        calibration: RouterCalibrationProfile | None = None,
        sealed_holdout_ids: Iterable[str] = (),
        branch_names: Sequence[str] = (),
        max_recent_window: int = 16,
    ) -> None:
        self.track_name = track_name
        self.calibration = calibration or RouterCalibrationProfile()
        self._sealed_holdout_ids: frozenset[str] = frozenset(
            str(sid) for sid in sealed_holdout_ids
        )
        self._step_count: int = 0
        self._persistent_alert_streak: int = 0
        self._recent: deque[dict[str, float]] = deque(maxlen=max(1, max_recent_window))
        self._repair_ids: list[str] = []
        self._repair_id_set: set[str] = set()
        self._escalation_ids: list[str] = []
        self._escalation_id_set: set[str] = set()

        self._branch_weights: dict[str, float] = {}
        if branch_names:
            w = 1.0 / len(branch_names)
            self._branch_weights = {str(name): w for name in branch_names}

    @property
    def active_branch_weights(self) -> dict[str, float]:
        return dict(self._branch_weights)

    @property
    def persistent_alert_streak(self) -> int:
        return self._persistent_alert_streak

    def reset_state(self) -> None:
        """Reset streaming counters and re-uniformize Bayesian branch weights."""
        self._step_count = 0
        self._persistent_alert_streak = 0
        self._recent.clear()
        self._repair_ids.clear()
        self._repair_id_set.clear()
        self._escalation_ids.clear()
        self._escalation_id_set.clear()
        if self._branch_weights:
            w = 1.0 / len(self._branch_weights)
            self._branch_weights = {k: w for k in self._branch_weights}

    def _assert_not_sealed(self, sample_id: str | None) -> str | None:
        if sample_id is None:
            return None
        sid = str(sample_id)
        if sid in self._sealed_holdout_ids:
            raise ValueError(
                f"Zero-leakage violation: sealed Hold-out sample ID '{sid}' "
                "cannot enter BlindDualRSIRouter ticket queues."
            )
        return sid

    def _update_branch_weights(self, branch_innovations: dict[str, float]) -> dict[str, float]:
        if not branch_innovations:
            return dict(self._branch_weights)

        names = list(branch_innovations.keys())
        if not self._branch_weights:
            init_w = 1.0 / len(names)
            self._branch_weights = {n: init_w for n in names}
        else:
            for n in names:
                if n not in self._branch_weights:
                    self._branch_weights[n] = self.calibration.bayes_weight_floor

        scale = max(self.calibration.id_innovation_p95, 1e-8)
        denom = 2.0 * (self.calibration.bayes_sigma ** 2)
        floor = self.calibration.bayes_weight_floor

        log_scores: dict[str, float] = {}
        for name, prior_w in self._branch_weights.items():
            raw_r = float(branch_innovations.get(name, self.calibration.id_innovation_p95))
            if not math.isfinite(raw_r):
                raw_r = 1e6 * scale
            r_norm = max(0.0, raw_r) / scale
            log_scores[name] = math.log(max(prior_w, floor)) - (r_norm / denom)

        max_log = max(log_scores.values())
        unnorm = {name: math.exp(val - max_log) for name, val in log_scores.items()}
        total = sum(unnorm.values())
        if total <= 0.0 or not math.isfinite(total):
            eq = 1.0 / len(self._branch_weights)
            self._branch_weights = {name: eq for name in self._branch_weights}
            return dict(self._branch_weights)

        # Normalize, apply non-zero floor for agility on future regime shifts, and re-normalize.
        floored = {name: max(val / total, floor) for name, val in unnorm.items()}
        floored_sum = sum(floored.values())
        self._branch_weights = {name: val / floored_sum for name, val in floored.items()}
        return dict(self._branch_weights)

    def _summarize_recent(self) -> dict[str, Any]:
        if not self._recent:
            return {"window_steps": 0}
        ratios = [item["sd_ratio"] for item in self._recent]
        innovs = [item["norm_innovation"] for item in self._recent]
        return {
            "window_steps": len(self._recent),
            "mean_supply_demand_ratio": round(float(np.mean(ratios)), 6),
            "min_supply_demand_ratio": round(float(np.min(ratios)), 6),
            "mean_normalized_innovation": round(float(np.mean(innovs)), 6),
            "max_normalized_innovation": round(float(np.max(innovs)), 6),
        }

    def step(
        self,
        telemetry: LatentTelemetry,
        *,
        sample_id: str | None = None,
        branch_innovations: dict[str, float] | None = None,
    ) -> RoutingDecision:
        """Process one step of dimensionless telemetry and emit a blind routing decision."""
        sid = self._assert_not_sealed(sample_id)
        self._step_count += 1

        sd_ratio = telemetry.supply_demand_ratio
        p95 = max(self.calibration.id_innovation_p95, 1e-8)
        raw_innov = float(telemetry.latent_innovation)
        norm_innov = raw_innov / p95 if math.isfinite(raw_innov) else float("inf")

        self._recent.append({"sd_ratio": sd_ratio, "norm_innovation": norm_innov})
        weights = (
            self._update_branch_weights(branch_innovations)
            if branch_innovations is not None
            else dict(self._branch_weights)
        )

        # 1. Supply-demand collapse -> outer-loop Harness RSI (never falsely escalate).
        if (not math.isfinite(sd_ratio)) or sd_ratio < self.calibration.supply_demand_min_ratio:
            self._persistent_alert_streak = 0
            if sid is not None and sid not in self._repair_id_set:
                self._repair_id_set.add(sid)
                self._repair_ids.append(sid)
            repair_ticket = HarnessRepairTicket(
                track_name=self.track_name,
                step=self._step_count,
                trigger_reason=(
                    f"Latent supply-demand ratio {sd_ratio:.4f} fell below minimum threshold "
                    f"{self.calibration.supply_demand_min_ratio:.4f} "
                    f"(k_supply={telemetry.k_supply:.4f}, q_demand={telemetry.q_demand:.4f})."
                ),
                supply_demand_ratio=sd_ratio,
                recent_telemetry_summary=self._summarize_recent(),
                affected_sample_ids=list(self._repair_ids),
            )
            return RoutingDecision(
                execution_mode="guarded",
                active_branch_weights=weights,
                harness_ticket=repair_ticket,
                escalation_ticket=None,
                normalized_innovation=norm_innov,
                supply_demand_ratio=sd_ratio,
            )

        # 2. Healthy representation -> immediate guarded fallback on elevated innovation.
        mode = (
            "guarded"
            if norm_innov > self.calibration.guarded_fallback_multiplier
            else "direct"
        )

        # 3. Persistent normalized innovation -> inner-loop JEPA RSI EscalationTicket.
        escalation_ticket: EscalationTicket | None = None
        if norm_innov > self.calibration.innovation_alert_multiplier:
            self._persistent_alert_streak += 1
            if sid is not None and sid not in self._escalation_id_set:
                self._escalation_id_set.add(sid)
                self._escalation_ids.append(sid)
            if self._persistent_alert_streak >= self.calibration.escalation_persistence_steps:
                escalation_ticket = EscalationTicket(
                    track_name=self.track_name,
                    cycle=self._step_count,
                    reason=(
                        f"Healthy supply-demand ratio ({sd_ratio:.4f} >= "
                        f"{self.calibration.supply_demand_min_ratio:.4f}) with persistent "
                        f"normalized innovation {norm_innov:.4f}x > "
                        f"{self.calibration.innovation_alert_multiplier:.2f}x for "
                        f"{self._persistent_alert_streak} consecutive steps."
                    ),
                    saturation_rounds=self._persistent_alert_streak,
                    diagnostics_summary={
                        "supply_demand_ratio": sd_ratio,
                        "normalized_innovation": norm_innov,
                        "raw_latent_innovation": raw_innov,
                        "id_innovation_p95": self.calibration.id_innovation_p95,
                        "active_branch_weights": weights,
                        **self._summarize_recent(),
                    },
                    cleaned_ood_sample_ids=list(self._escalation_ids),
                    recommended_action=(
                        "Escalate to slow-loop JEPA RSI (EvolvableSlowLoopExecutor) using "
                        "leak-checked persistent OOD innovation samples."
                    ),
                )
        else:
            self._persistent_alert_streak = 0

        return RoutingDecision(
            execution_mode=mode,
            active_branch_weights=weights,
            harness_ticket=None,
            escalation_ticket=escalation_ticket,
            normalized_innovation=norm_innov,
            supply_demand_ratio=sd_ratio,
        )


@dataclass(slots=True)
class SlowLoopRecipe:
    """Evolvable slow-loop adaptation recipe consumed by JEPA RSI."""

    recipe_id: str
    strategy_name: str
    hyperparams: dict[str, Any] = field(default_factory=dict)
    adapter_module_path: Path | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "strategy_name": self.strategy_name,
            "hyperparams": dict(self.hyperparams),
            "adapter_module_path": (
                str(self.adapter_module_path) if self.adapter_module_path is not None else None
            ),
            "description": self.description,
        }


class EvolvableSlowLoopExecutor(SlowLoopExecutor):
    """JEPA RSI slow-loop executor supporting AST-audited evolvable adaptation recipes.

    Extends ``SlowLoopExecutor`` so that when an initial recipe is rejected by
    ``WeightGate`` (and atomically rolled back to ``source_sha256``), JEPA RSI can
    iterate through evolved ``SlowLoopRecipe`` candidates until a compliant update is
    accepted, re-frozen, and recorded in an immutable ``WeightTransitionRecord`` ledger.
    """

    def __init__(self, *, auditor: HarnessAuditor | None = None) -> None:
        self.auditor = auditor or HarnessAuditor()

    def audit_recipe(
        self,
        recipe: SlowLoopRecipe,
        *,
        protected_sample_ids: Iterable[str] = (),
    ) -> AuditResult:
        """Audit optional custom adaptation module code via ``HarnessAuditor``."""
        if recipe.adapter_module_path is None:
            return AuditResult(passed=True, violations=[])
        path = Path(recipe.adapter_module_path)
        if not path.is_file():
            return AuditResult(
                passed=False,
                violations=[f"Recipe adapter module not found: {path}"],
            )
        source = path.read_text(encoding="utf-8")
        return self.auditor.audit_source(source, protected_sample_ids=protected_sample_ids)

    def execute_recipe(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        recipe: SlowLoopRecipe,
        forbidden_holdout_ids: Iterable[str],
        context: dict[str, Any] | None = None,
    ) -> WeightTransitionRecord:
        """Execute a single ``SlowLoopRecipe`` with zero-leakage and AST audit enforcement."""
        forbidden_list = [str(sid) for sid in forbidden_holdout_ids]
        validated_ids = self.validate_ticket_zero_leakage(ticket, forbidden_list)

        audit_res = self.audit_recipe(recipe, protected_sample_ids=forbidden_list)
        if not audit_res.passed:
            source_sha = self.freeze_adapter(adapter)
            return WeightTransitionRecord(
                track_name=ticket.track_name,
                strategy_name=f"{recipe.strategy_name}:{recipe.recipe_id}",
                ticket_cycle=ticket.cycle,
                source_sha256=source_sha,
                candidate_sha256=source_sha,
                final_active_sha256=source_sha,
                accepted=False,
                rejection_reason=f"Recipe AST audit failed: {audit_res.violations}",
                pool2_sample_count=len(validated_ids),
                pool0_replay_count=0,
                id_metrics_before={},
                id_metrics_after={},
                ood_metrics_before={},
                ood_metrics_after={},
                train_steps=0,
                elapsed_seconds=0.0,
            )

        merged_ctx = dict(context or {})
        merged_ctx["recipe"] = recipe
        merged_ctx["hyperparams"] = dict(recipe.hyperparams)
        return self.execute_update(
            adapter,
            ticket,
            strategy_name=recipe.strategy_name,
            forbidden_holdout_ids=forbidden_list,
            context=merged_ctx,
        )

    def evolve_until_accepted(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        recipes: Sequence[SlowLoopRecipe],
        forbidden_holdout_ids: Iterable[str],
        context: dict[str, Any] | None = None,
    ) -> list[WeightTransitionRecord]:
        """Try candidate ``SlowLoopRecipe`` iterations in order, rolling back rejected attempts."""
        if not recipes:
            raise ValueError("recipes must contain at least one SlowLoopRecipe.")

        records: list[WeightTransitionRecord] = []
        for recipe in recipes:
            rec = self.execute_recipe(
                adapter,
                ticket,
                recipe=recipe,
                forbidden_holdout_ids=forbidden_holdout_ids,
                context=context,
            )
            records.append(rec)
            if rec.accepted:
                break
        return records
