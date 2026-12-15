# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Domain-agnostic SUN-JEPA intent-action adapter protocol and causal history validation."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from phys_harness.protocol import FrozenModelAdapter

VALID_EXECUTION_MODES: frozenset[str] = frozenset({"direct", "guarded"})


def _serialize_payload(value: Any) -> Any:
    """Convert arbitrary tensor/array payloads into compact JSON-friendly structures."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        if value.size <= 32:
            return value.tolist()
        return {
            "type": "ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    # Duck-type PyTorch or JAX arrays without importing heavy frameworks in the kernel.
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return _serialize_payload(value.detach().cpu().numpy())
    if isinstance(value, dict):
        return {str(k): _serialize_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_payload(item) for item in value]
    return repr(value)


@dataclass(slots=True)
class IntentStepContext:
    """Domain-agnostic runtime context for one intent-conditioned control step.

    The kernel deliberately avoids hardcoding any slot concatenation layout (e.g.
    fixed 4-slot vectors or 2D coordinates); concrete adapters define how ``latent_z``,
    ``intent_m``, and variable-length ``action_history`` are combined internally.
    """

    latent_z: Any
    intent_m: Any
    action_history: Sequence[Any] = ()
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize step context to a JSON-compatible dictionary."""
        return {
            "latent_z": _serialize_payload(self.latent_z),
            "intent_m": _serialize_payload(self.intent_m),
            "action_history_len": len(self.action_history),
            "action_history": [_serialize_payload(a) for a in self.action_history],
            "meta": _serialize_payload(self.meta),
        }


@dataclass(slots=True)
class LatentTelemetry:
    """Dimensionless latent supply-demand and forward innovation telemetry."""

    k_supply: float
    q_demand: float
    latent_innovation: float
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def supply_demand_ratio(self) -> float:
        """Compute k_supply / max(q_demand, 1e-8) safely."""
        return float(self.k_supply) / max(float(self.q_demand), 1e-8)

    def to_dict(self) -> dict[str, Any]:
        """Serialize latent telemetry to a JSON-compatible dictionary."""
        return {
            "k_supply": float(self.k_supply),
            "q_demand": float(self.q_demand),
            "supply_demand_ratio": self.supply_demand_ratio,
            "latent_innovation": float(self.latent_innovation),
            "extra": _serialize_payload(self.extra),
        }


@dataclass(slots=True)
class PolicyStepOutput:
    """Standardized action and telemetry output from Direct or Guarded inference."""

    action: Any
    mode: str
    predicted_next_latent: Any
    telemetry: LatentTelemetry
    candidate_count: int = 1
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in VALID_EXECUTION_MODES:
            raise ValueError(
                f"Invalid execution mode '{self.mode}'. Expected one of "
                f"{sorted(VALID_EXECUTION_MODES)}."
            )
        if self.candidate_count < 1:
            raise ValueError("candidate_count must be >= 1.")
        if self.latency_ms < 0.0:
            raise ValueError("latency_ms must be >= 0.0.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy step output to a JSON-compatible dictionary."""
        return {
            "action": _serialize_payload(self.action),
            "mode": self.mode,
            "predicted_next_latent": _serialize_payload(self.predicted_next_latent),
            "telemetry": self.telemetry.to_dict(),
            "candidate_count": int(self.candidate_count),
            "latency_ms": float(self.latency_ms),
        }


def validate_causal_history(
    step_idx: int,
    history_indices: Sequence[int],
    *,
    target_index: int | None = None,
    history_action_ids: Sequence[str] | None = None,
    target_action_id: str | None = None,
    require_monotonic: bool = True,
) -> None:
    """Enforce strict causal-history invariants (CLEAR-LeWM / INTACT audit standard).

    Invariants enforced:
      1. ``step_idx`` must be a non-negative integer.
      2. Every history index ``idx`` must satisfy ``0 <= idx < step_idx`` (strictly earlier
         than the current step — blocks current-step and future action leakage).
      3. No duplicate indices are permitted in ``history_indices`` (blocks repeated injection).
      4. If ``require_monotonic`` is True, indices must be strictly increasing.
      5. Neither ``target_index`` nor ``target_action_id`` may appear in the history window.

    Raises:
        ValueError: On any causal leakage or illegal duplicate injection violation.
    """
    if isinstance(step_idx, bool) or not isinstance(step_idx, int) or step_idx < 0:
        raise ValueError(f"step_idx must be a non-negative integer, got {step_idx!r}.")

    seen: set[int] = set()
    prev: int | None = None
    for idx in history_indices:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise ValueError(f"Causal history index must be int, got {idx!r}.")
        if idx < 0:
            raise ValueError(f"Causal history index cannot be negative: {idx}.")
        if idx >= step_idx:
            raise ValueError(
                f"Causal leakage violation: history index {idx} is not strictly earlier "
                f"than current step_idx={step_idx}."
            )
        if idx in seen:
            raise ValueError(
                f"Causal leakage violation: duplicate history index {idx} injected into window."
            )
        if require_monotonic and prev is not None and idx <= prev:
            raise ValueError(
                f"Causal history must be strictly increasing: got {idx} after {prev}."
            )
        seen.add(idx)
        prev = idx

    if target_index is not None and target_index in seen:
        raise ValueError(
            f"Causal leakage violation: target action index {target_index} "
            "illegally injected into action_history."
        )

    if history_action_ids is not None:
        if len(history_action_ids) != len(history_indices):
            raise ValueError(
                f"Length mismatch: {len(history_action_ids)} history_action_ids vs "
                f"{len(history_indices)} history_indices."
            )
        if target_action_id is not None and str(target_action_id) in {
            str(aid) for aid in history_action_ids
        }:
            raise ValueError(
                f"Causal leakage violation: target action ID '{target_action_id}' "
                "illegally injected into action_history."
            )


class IntentPolicyAdapter(FrozenModelAdapter):
    """Domain-agnostic adapter for frozen SUN-JEPA / INTACT intent-conditioned world models.

    Concrete plugins (manipulation, locomotion, autonomous driving, aerial control, or
    any future SUN-JEPA variant) implement the five abstract primitives below while
    inheriting SHA-256 weight-immutability verification from ``FrozenModelAdapter``.
    """

    @abstractmethod
    def encode_observation(
        self,
        raw_obs: Any,
        meta: dict[str, Any] | None = None,
    ) -> tuple[Any, LatentTelemetry]:
        """Encode a raw observation into ``(latent_z, LatentTelemetry)``."""

    @abstractmethod
    def build_intent(
        self,
        current_latent: Any,
        goal_spec: Any,
        meta: dict[str, Any] | None = None,
    ) -> Any:
        """Construct an abstract intent representation ``intent_m`` from current state & goal."""

    @abstractmethod
    def predict_direct(self, ctx: IntentStepContext) -> PolicyStepOutput:
        """Fast zero-search direct policy inference (``mode='direct'``)."""

    @abstractmethod
    def predict_guarded(
        self,
        ctx: IntentStepContext,
        num_candidates: int = 64,
    ) -> PolicyStepOutput:
        """Forward-predictor verified local search fallback (``mode='guarded'``)."""

    @abstractmethod
    def predict_next_latent(self, latent_z: Any, action: Any) -> Any:
        """Predict one-step forward latent state ``z_hat_{t+1}`` given ``(z_t, action)``."""

    def predict(self, inputs: Any, **kwargs: Any) -> PolicyStepOutput:
        """Default ``FrozenModelAdapter.predict`` dispatch for ``IntentStepContext`` inputs."""
        if not isinstance(inputs, IntentStepContext):
            raise TypeError(
                "IntentPolicyAdapter.predict expects an IntentStepContext unless overridden "
                f"by a subclass; got {type(inputs).__name__}."
            )
        mode = str(kwargs.get("mode", "direct"))
        if mode == "guarded":
            num_candidates = int(kwargs.get("num_candidates", 64))
            return self.predict_guarded(inputs, num_candidates=num_candidates)
        if mode == "direct":
            return self.predict_direct(inputs)
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'direct' or 'guarded'.")
