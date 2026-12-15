# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Core data contracts and frozen world-model adapter interface for phys_harness."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class GateCheckResult:
    """Outcome of a single deterministic physical or contract hard gate."""

    name: str
    passed: bool
    value: float | None = None
    threshold: float | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize gate check result to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(slots=True)
class EvalSampleResult:
    """Evaluation output for a single sample under two-stage hard-gate scoring."""

    sample_id: str
    passed: bool
    score: float
    raw_subscore: float
    gate_results: list[GateCheckResult] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize sample result to a JSON-compatible dictionary."""
        return {
            "sample_id": self.sample_id,
            "passed": self.passed,
            "score": self.score,
            "raw_subscore": self.raw_subscore,
            "gate_results": [gate.to_dict() for gate in self.gate_results],
            "metrics": dict(self.metrics),
            "error": self.error,
        }


@dataclass(slots=True)
class EvalReport:
    """Aggregated evaluation report across a dataset split."""

    split_name: str
    pass_count: int
    total_count: int
    mean_score: float
    raw_mean_score: float
    sample_results: list[EvalSampleResult] = field(default_factory=list)
    extra_metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        """Fraction of samples that passed all hard gates."""
        if self.total_count <= 0:
            return 0.0
        return self.pass_count / self.total_count

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation report to a JSON-compatible dictionary."""
        return {
            "split_name": self.split_name,
            "pass_count": self.pass_count,
            "total_count": self.total_count,
            "pass_rate": self.pass_rate,
            "mean_score": self.mean_score,
            "raw_mean_score": self.raw_mean_score,
            "sample_results": [item.to_dict() for item in self.sample_results],
            "extra_metrics": dict(self.extra_metrics),
        }


@dataclass(slots=True)
class EscalationTicket:
    """Structured escalation ticket raised from fast outer loop to slow inner loop."""

    track_name: str
    cycle: int
    reason: str
    saturation_rounds: int
    diagnostics_summary: dict[str, Any]
    cleaned_ood_sample_ids: list[str]
    recommended_action: str
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Convert ticket to a plain dictionary."""
        return {
            "track_name": self.track_name,
            "cycle": self.cycle,
            "reason": self.reason,
            "saturation_rounds": self.saturation_rounds,
            "diagnostics_summary": dict(self.diagnostics_summary),
            "cleaned_ood_sample_ids": list(self.cleaned_ood_sample_ids),
            "recommended_action": self.recommended_action,
            "created_at_utc": self.created_at_utc,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize ticket to a formatted UTF-8 JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


class FrozenModelAdapter(ABC):
    """Abstract adapter for an immutable inner-loop world model or perception backbone.

    Implementations may wrap either:
      - lightweight local CPU models (e.g., frozen JEPA+SADL checkpoints), or
      - remote cloud GPU pretrained backbones (e.g., ViT / V-JEPA inference endpoints).

    The SHA-256 weight fingerprint guarantees that outer-loop harness evolution
    never silently mutates inner-loop weights.
    """

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Unique human-readable identifier for this frozen model instance."""

    @abstractmethod
    def predict(self, inputs: Any, **kwargs: Any) -> Any:
        """Run read-only inference on the provided inputs."""

    @abstractmethod
    def weight_fingerprint(self) -> str:
        """Return the 64-character lowercase hex SHA-256 fingerprint of model weights."""

    def verify_frozen(self, expected_fingerprint: str) -> bool:
        """Verify that current weights match the expected SHA-256 digest."""
        actual = self.weight_fingerprint().strip().lower()
        expected = expected_fingerprint.strip().lower()
        return len(actual) == 64 and actual == expected

    @staticmethod
    def sha256_from_chunks(chunks: Iterable[bytes]) -> str:
        """Compute a SHA-256 hex digest from an iterable of raw byte chunks."""
        hasher = hashlib.sha256()
        for chunk in chunks:
            hasher.update(chunk)
        return hasher.hexdigest()

    @staticmethod
    def sha256_from_file(path: Path | str, chunk_size: int = 65536) -> str:
        """Compute a SHA-256 hex digest for a local weight file."""
        file_path = Path(path)
        hasher = hashlib.sha256()
        with file_path.open("rb") as handle:
            while True:
                block = handle.read(chunk_size)
                if not block:
                    break
                hasher.update(block)
        return hasher.hexdigest()
