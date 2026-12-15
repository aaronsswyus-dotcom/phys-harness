# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Production-grade domain-agnostic hard gates: LatencyGate and FuzzSafetyGate."""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, is_dataclass
from typing import Any

import numpy as np

from phys_harness.protocol import GateCheckResult


def _find_non_finite_issue(value: Any, path: str = "output") -> str | None:
    """Recursively verify finiteness across scalars, NumPy arrays, duck-typed tensors, and dicts."""
    if value is None or isinstance(value, (bool, str, bytes)):
        return None
    if isinstance(value, (int, np.integer)):
        return None
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return f"Non-finite scalar at {path}: {value!r}"
        return None
    if isinstance(value, (complex, np.complexfloating)):
        if not (math.isfinite(float(value.real)) and math.isfinite(float(value.imag))):
            return f"Non-finite complex scalar at {path}: {value!r}"
        return None
    if isinstance(value, np.ndarray):
        is_float_or_complex = np.issubdtype(value.dtype, np.floating) or np.issubdtype(
            value.dtype, np.complexfloating
        )
        if is_float_or_complex and value.size > 0 and not bool(np.all(np.isfinite(value))):
            return f"Non-finite ndarray at {path} (shape={value.shape}, dtype={value.dtype})"
        return None
    # Duck-type PyTorch / JAX tensors without importing heavy libraries in the kernel.
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return _find_non_finite_issue(value.detach().cpu().numpy(), path=path)
    if isinstance(value, dict):
        for key, item in value.items():
            issue = _find_non_finite_issue(item, path=f"{path}[{key!r}]")
            if issue is not None:
                return issue
        return None
    if isinstance(value, (list, tuple, set)):
        for idx, item in enumerate(value):
            issue = _find_non_finite_issue(item, path=f"{path}[{idx}]")
            if issue is not None:
                return issue
        return None
    if is_dataclass(value) and not isinstance(value, type):
        for fname in value.__dataclass_fields__:
            issue = _find_non_finite_issue(getattr(value, fname), path=f"{path}.{fname}")
            if issue is not None:
                return issue
        return None
    return None


def _clone_arg(arg: Any) -> Any:
    if isinstance(arg, np.ndarray):
        return arg.copy()
    if isinstance(arg, (dict, list, tuple)):
        return copy.deepcopy(arg)
    return arg


class LatencyGate:
    """Real-time compute-budget hard gate (``G_latency``).

    Executes warmup calls followed by high-resolution timed sampling and strictly rejects
    any candidate callable whose 95th-percentile latency exceeds ``budget_ms``.
    """

    def __init__(
        self,
        *,
        budget_ms: float,
        warmup_runs: int = 3,
        timed_runs: int = 20,
        gate_name: str = "G_latency",
    ) -> None:
        if budget_ms <= 0.0:
            raise ValueError("budget_ms must be > 0.")
        if warmup_runs < 0:
            raise ValueError("warmup_runs must be >= 0.")
        if timed_runs < 1:
            raise ValueError("timed_runs must be >= 1.")
        self.budget_ms = float(budget_ms)
        self.warmup_runs = int(warmup_runs)
        self.timed_runs = int(timed_runs)
        self.gate_name = gate_name

    def measure(
        self,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> tuple[GateCheckResult, dict[str, float]]:
        """Run warmup + timed calls and return ``(GateCheckResult, stats_dict)``."""
        try:
            for _ in range(self.warmup_runs):
                fn(*[_clone_arg(a) for a in args], **{k: _clone_arg(v) for k, v in kwargs.items()})

            samples_ms: list[float] = []
            for _ in range(self.timed_runs):
                call_args = [_clone_arg(a) for a in args]
                call_kwargs = {k: _clone_arg(v) for k, v in kwargs.items()}
                t0_ns = time.perf_counter_ns()
                fn(*call_args, **call_kwargs)
                elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1e6
                samples_ms.append(elapsed_ms)
        except Exception as exc:  # noqa: BLE001
            fail_res = GateCheckResult(
                name=self.gate_name,
                passed=False,
                value=float("inf"),
                threshold=self.budget_ms,
                detail=f"Runtime exception during latency profiling: {type(exc).__name__}: {exc}",
            )
            return fail_res, {
                "p50_ms": float("inf"),
                "p95_ms": float("inf"),
                "max_ms": float("inf"),
            }

        arr = np.asarray(samples_ms, dtype=np.float64)
        p50_ms = float(np.percentile(arr, 50.0))
        p95_ms = float(np.percentile(arr, 95.0))
        max_ms = float(np.max(arr))
        passed = bool(math.isfinite(p95_ms) and p95_ms <= self.budget_ms)

        stats = {
            "p50_ms": round(p50_ms, 4),
            "p95_ms": round(p95_ms, 4),
            "max_ms": round(max_ms, 4),
            "budget_ms": self.budget_ms,
        }
        gate = GateCheckResult(
            name=self.gate_name,
            passed=passed,
            value=round(p95_ms, 4),
            threshold=self.budget_ms,
            detail=(
                f"p50={p50_ms:.3f}ms, p95={p95_ms:.3f}ms, max={max_ms:.3f}ms "
                f"(budget<={self.budget_ms:.3f}ms)"
            ),
        )
        return gate, stats

    def evaluate(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> GateCheckResult:
        """Evaluate ``fn`` against ``budget_ms`` and return ``GateCheckResult``."""
        gate, _ = self.measure(fn, *args, **kwargs)
        return gate


@dataclass(slots=True)
class FuzzCase:
    """Single adversarial boundary test case for ``FuzzSafetyGate``."""

    name: str
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    description: str = ""


def build_default_numeric_fuzz_cases(
    shape: tuple[int, ...] = (4, 8),
    *,
    dtype: Any = np.float32,
) -> list[FuzzCase]:
    """Generate domain-agnostic numerical boundary stress cases for arbitrary tensor callables."""
    zeros = np.zeros(shape, dtype=dtype)
    nans = np.full(shape, np.nan, dtype=dtype)

    infs = np.full(shape, np.inf, dtype=dtype)
    infs.reshape(-1)[1::2] = -np.inf

    extremes = np.full(shape, 1e12, dtype=dtype)
    extremes.reshape(-1)[1::2] = -1e12

    empty_shape = (0, *shape[1:]) if len(shape) >= 1 else (0,)
    empty_arr = np.empty(empty_shape, dtype=dtype)

    return [
        FuzzCase(
            name="all_zeros",
            args=(zeros,),
            description=f"All-zero tensor of shape {shape} (tests division-by-zero guards).",
        ),
        FuzzCase(
            name="all_nan_flood",
            args=(nans,),
            description=f"All-NaN flood tensor of shape {shape}.",
        ),
        FuzzCase(
            name="all_inf_flood",
            args=(infs,),
            description=f"Alternating +Inf/-Inf flood tensor of shape {shape}.",
        ),
        FuzzCase(
            name="extreme_1e12",
            args=(extremes,),
            description=f"Extreme +/-1e12 magnitude tensor of shape {shape}.",
        ),
        FuzzCase(
            name="degenerate_empty",
            args=(empty_arr,),
            description=f"Degenerate zero-length tensor of shape {empty_shape}.",
        ),
    ]


class FuzzSafetyGate:
    """Boundary-value crash and finiteness hard gate (``G_fuzz_safety``).

    Runs all configured adversarial cases against a candidate callable and strictly
    rejects any uncaught exception, non-finite output (NaN/Inf), or contract violation,
    returning minimal reproduction failure diagnostics for Evolver repair.
    """

    def __init__(
        self,
        *,
        fuzz_cases: Sequence[FuzzCase] | None = None,
        default_shape: tuple[int, ...] = (4, 8),
        output_validator: Callable[[str, Any], tuple[bool, str]] | None = None,
        allow_none_output: bool = False,
        gate_name: str = "G_fuzz_safety",
    ) -> None:
        self.fuzz_cases: tuple[FuzzCase, ...] = tuple(
            fuzz_cases
            if fuzz_cases is not None
            else build_default_numeric_fuzz_cases(shape=default_shape)
        )
        if not self.fuzz_cases:
            raise ValueError("FuzzSafetyGate requires at least one FuzzCase.")
        self.output_validator = output_validator
        self.allow_none_output = allow_none_output
        self.gate_name = gate_name

    def evaluate(self, fn: Callable[..., Any]) -> GateCheckResult:
        """Execute all adversarial fuzz cases against ``fn`` and return ``GateCheckResult``."""
        failures: list[str] = []
        passed_cases = 0

        for case in self.fuzz_cases:
            call_args = tuple(_clone_arg(a) for a in case.args)
            call_kwargs = {k: _clone_arg(v) for k, v in case.kwargs.items()}
            try:
                output = fn(*call_args, **call_kwargs)
            except Exception as exc:  # noqa: BLE001
                failures.append(
                    f"[{case.name}] uncaught {type(exc).__name__}: {exc}"
                )
                continue

            if output is None and not self.allow_none_output:
                failures.append(f"[{case.name}] returned None")
                continue

            non_finite = _find_non_finite_issue(output, path=case.name)
            if non_finite is not None:
                failures.append(f"[{case.name}] {non_finite}")
                continue

            if self.output_validator is not None:
                ok, msg = self.output_validator(case.name, output)
                if not ok:
                    failures.append(f"[{case.name}] degraded-contract violation: {msg}")
                    continue

            passed_cases += 1

        total = len(self.fuzz_cases)
        all_passed = len(failures) == 0
        detail = (
            f"All {total}/{total} fuzz boundary cases passed safely."
            if all_passed
            else f"{passed_cases}/{total} passed; failures: " + "; ".join(failures)
        )
        return GateCheckResult(
            name=self.gate_name,
            passed=all_passed,
            value=float(passed_cases),
            threshold=float(total),
            detail=detail,
        )
