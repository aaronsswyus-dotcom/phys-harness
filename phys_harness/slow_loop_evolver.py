# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Domain-agnostic Live Dual-RSI slow-loop code evolution engine.

Provides pure-stdlib + NumPy primitives for safely evolving inner-loop adaptation
code (``slow_loop_policy.py``) under host-exclusive weight governance:
  - ``SlowLoopCodeAuditor``: strict AST security, monkey-patch, anti-cheat, and
    entry-point signature auditing for slow-loop policy modules.
  - ``SlowLoopDiagnosticReport``: zero-leakage aggregated diagnostic summary with
    mandatory hold-out ID leakage assertion and LLM prompt formatting.
  - ``DualRSIRoundRecord`` & ``LiveSlowLoopEvolutionResult``: tamper-evident
    dual-state provenance ledgers linking policy code SHA-256 and weight SHA-256.
  - ``LiveSlowLoopEvolutionRunner``: serial hard-gate orchestrator enforcing
    ``G_ast_slow_loop`` -> ``G_train_budget`` -> ``G_weight_changed`` ->
    ``WeightGate`` with lock-step atomic rollback of BOTH model weights and
    workspace policy code on any rejection.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from phys_harness.audit import AuditResult, HarnessAuditor
from phys_harness.dual_rsi import EvolvableSlowLoopExecutor
from phys_harness.gate_git import WorkspaceGitGate
from phys_harness.protocol import EscalationTicket, FrozenModelAdapter
from phys_harness.slow_loop import WeightTransitionRecord

SLOW_LOOP_FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "pathlib",
        "subprocess",
        "shutil",
        "socket",
        "urllib",
        "http",
        "requests",
        "inspect",
        "gc",
        "importlib",
        "ctypes",
        "pickle",
        "types",
    }
)

SLOW_LOOP_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "globals",
        "locals",
        "vars",
        "setattr",
    }
)

SLOW_LOOP_FORBIDDEN_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__globals__",
        "__subclasses__",
        "__import__",
        "__loader__",
        "__spec__",
        "__code__",
    }
)

DEFAULT_ENTRY_FUNCTION: str = "evolve_slow_loop_update"

VALID_FAILURE_STAGES: frozenset[str] = frozenset(
    {
        "baseline",
        "ast_audit",
        "runtime_error",
        "train_budget",
        "weight_unchanged",
        "weight_gate",
        "accepted",
    }
)


def sha256_text(text: str) -> str:
    """Compute a 64-char lowercase hex SHA-256 digest of UTF-8 source text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_usage(usage: dict[str, Any] | None) -> dict[str, int]:
    raw = usage or {}
    prompt = int(raw.get("prompt_tokens", 0) or 0)
    completion = int(raw.get("completion_tokens", 0) or 0)
    reasoning = int(raw.get("reasoning_tokens", 0) or 0)
    total_raw = raw.get("total_tokens")
    total = int(total_raw) if total_raw is not None else prompt + completion
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "reasoning_tokens": reasoning,
    }


class SlowLoopCodeAuditor:
    """Strict AST security, anti-cheat, and entry-point auditor for slow-loop code."""

    def __init__(
        self,
        *,
        forbidden_modules: Iterable[str] = SLOW_LOOP_FORBIDDEN_MODULES,
        forbidden_calls: Iterable[str] = SLOW_LOOP_FORBIDDEN_CALLS,
        forbidden_dunder_attrs: Iterable[str] = SLOW_LOOP_FORBIDDEN_DUNDER_ATTRS,
        allowed_modules: Iterable[str] | None = None,
        required_entry_fn: str = DEFAULT_ENTRY_FUNCTION,
        required_min_args: int = 4,
    ) -> None:
        self.forbidden_modules: frozenset[str] = frozenset(forbidden_modules)
        self.forbidden_calls: frozenset[str] = frozenset(forbidden_calls)
        self.forbidden_dunder_attrs: frozenset[str] = frozenset(forbidden_dunder_attrs)
        self.allowed_modules: frozenset[str] | None = (
            frozenset(allowed_modules) if allowed_modules is not None else None
        )
        self.required_entry_fn = str(required_entry_fn)
        self.required_min_args = int(required_min_args)
        self._base_auditor = HarnessAuditor(
            forbidden_modules=self.forbidden_modules,
            forbidden_calls=self.forbidden_calls,
            allowed_modules=self.allowed_modules,
        )

    def _check_entry_contract(self, tree: ast.Module) -> list[str]:
        if not self.required_entry_fn:
            return []
        entry_nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == self.required_entry_fn
        ]
        if not entry_nodes:
            return [
                f"Missing required entry function: 'def {self.required_entry_fn}"
                "(params_copy, pool2_data, pool0_replay_data, context)'"
            ]
        fn = entry_nodes[-1]
        positional_count = len(fn.args.posonlyargs) + len(fn.args.args)
        has_vararg = fn.args.vararg is not None
        if not has_vararg and positional_count < self.required_min_args:
            return [
                f"Entry function '{self.required_entry_fn}' accepts {positional_count} "
                f"positional args, expected at least {self.required_min_args} "
                "(params_copy, pool2_data, pool0_replay_data, context)."
            ]
        return []

    def audit_ast(self, source: str) -> AuditResult:
        """Validate Python syntax, forbidden imports/calls, dunder escapes, and entry contract."""
        base_res = self._base_auditor.audit_ast(source)
        violations = list(base_res.violations)

        try:
            tree = ast.parse(source)
        except SyntaxError:
            return AuditResult(passed=False, violations=violations)

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level > 0:
                violations.append(
                    f"Line {node.lineno}: relative import is forbidden in slow-loop policy code"
                )
            elif (
                isinstance(node, ast.Attribute)
                and node.attr in self.forbidden_dunder_attrs
            ):
                violations.append(
                    f"Line {node.lineno}: forbidden dunder attribute access '.{node.attr}'"
                )
            elif (
                isinstance(node, ast.Name)
                and node.id in self.forbidden_dunder_attrs
            ):
                violations.append(
                    f"Line {node.lineno}: forbidden dunder reference '{node.id}'"
                )

        violations.extend(self._check_entry_contract(tree))
        return AuditResult(passed=len(violations) == 0, violations=violations)

    def audit_source(
        self,
        source: str,
        *,
        protected_sample_ids: Iterable[str] = (),
    ) -> AuditResult:
        """Run full slow-loop AST audit plus anti-cheat scan for protected hold-out IDs."""
        ast_res = self.audit_ast(source)
        if not ast_res.passed:
            return ast_res
        cheat_res = self._base_auditor.scan_anti_cheat(source, protected_sample_ids)
        return AuditResult(
            passed=cheat_res.passed,
            violations=ast_res.violations + cheat_res.violations,
        )

    def audit_file(
        self,
        path: Path | str,
        *,
        protected_sample_ids: Iterable[str] = (),
    ) -> AuditResult:
        """Read a slow-loop policy file and execute ``audit_source``."""
        file_path = Path(path)
        if not file_path.is_file():
            return AuditResult(
                passed=False,
                violations=[f"Slow-loop policy file not found: {file_path}"],
            )
        source = file_path.read_text(encoding="utf-8")
        return self.audit_source(source, protected_sample_ids=protected_sample_ids)

    def check_contract(
        self,
        harness_path: Path | str,
        *,
        required_hooks: Sequence[str] = (),
        synthetic_inputs: dict[str, Any] | None = None,
        protected_sample_ids: Iterable[str] = (),
        output_validator: Callable[[str, Any], tuple[bool, str]] | None = None,
    ) -> AuditResult:
        """Drop-in compatibility method for ``WorkspaceToolBox.check_harness_contract``."""
        del required_hooks, synthetic_inputs, output_validator
        res = self.audit_file(harness_path, protected_sample_ids=protected_sample_ids)
        if res.passed:
            res.contract_outputs = {self.required_entry_fn: "ast_verified"}
        return res


@dataclass(slots=True)
class SlowLoopDiagnosticReport:
    """Zero-leakage aggregated diagnostic report fed back to the slow-loop evolver."""

    round_index: int
    failure_stage: str
    rejection_reason: str
    id_metrics_before: dict[str, Any] = field(default_factory=dict)
    id_metrics_after: dict[str, Any] = field(default_factory=dict)
    pool2_ood_metrics_before: dict[str, Any] = field(default_factory=dict)
    pool2_ood_metrics_after: dict[str, Any] = field(default_factory=dict)
    telemetry_summary: dict[str, Any] = field(default_factory=dict)
    data_counts: dict[str, int] = field(default_factory=dict)
    parameter_schema: dict[str, Any] = field(default_factory=dict)
    budget_limits: dict[str, Any] = field(default_factory=dict)
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self) -> None:
        if self.failure_stage not in VALID_FAILURE_STAGES:
            raise ValueError(
                f"Invalid failure_stage '{self.failure_stage}'. Expected one of "
                f"{sorted(VALID_FAILURE_STAGES)}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostic report to a plain JSON-compatible dictionary."""
        return {
            "round_index": int(self.round_index),
            "failure_stage": self.failure_stage,
            "rejection_reason": self.rejection_reason,
            "id_metrics_before": dict(self.id_metrics_before),
            "id_metrics_after": dict(self.id_metrics_after),
            "pool2_ood_metrics_before": dict(self.pool2_ood_metrics_before),
            "pool2_ood_metrics_after": dict(self.pool2_ood_metrics_after),
            "telemetry_summary": dict(self.telemetry_summary),
            "data_counts": {str(k): int(v) for k, v in self.data_counts.items()},
            "parameter_schema": dict(self.parameter_schema),
            "budget_limits": dict(self.budget_limits),
            "created_at_utc": self.created_at_utc,
        }

    def to_prompt_text(self) -> str:
        """Render a concise, strictly aggregated prompt block for LLM slow-loop reasoning."""
        lines = [
            f"=== Slow-Loop Diagnostic Report (Round {self.round_index}) ===",
            f"Failure Stage: {self.failure_stage}",
            f"Rejection Reason: {self.rejection_reason}",
            "",
            "Aggregated ID Hold-out Metrics (Read-Only Gate, Zero Raw Samples Exposed):",
            f"  before: {json.dumps(self.id_metrics_before, ensure_ascii=False)}",
            f"  after:  {json.dumps(self.id_metrics_after, ensure_ascii=False)}",
            "",
            "Aggregated Pool-2 OOD Metrics:",
            f"  before: {json.dumps(self.pool2_ood_metrics_before, ensure_ascii=False)}",
            f"  after:  {json.dumps(self.pool2_ood_metrics_after, ensure_ascii=False)}",
            "",
            f"Latent Telemetry Summary: {json.dumps(self.telemetry_summary, ensure_ascii=False)}",
            f"Available Training Counts: {json.dumps(self.data_counts, ensure_ascii=False)}",
            f"Budget Limits: {json.dumps(self.budget_limits, ensure_ascii=False)}",
            "",
            "Mutable Parameter Schema (params_copy keys & shapes):",
            json.dumps(self.parameter_schema, ensure_ascii=False, indent=2),
        ]
        return "\n".join(lines)

    def assert_zero_leakage(self, forbidden_ids: Iterable[str]) -> None:
        """Verify that neither serialized JSON nor prompt text leaks any forbidden sample ID."""
        prompt_text = self.to_prompt_text()
        dict_text = json.dumps(self.to_dict(), ensure_ascii=False)
        leaked: list[str] = []
        for raw_sid in forbidden_ids:
            sid = str(raw_sid).strip()
            if not sid:
                continue
            if sid in prompt_text or sid in dict_text:
                leaked.append(sid)
        if leaked:
            raise ValueError(
                "Zero-leakage violation: SlowLoopDiagnosticReport contains sealed "
                f"Hold-out sample IDs: {sorted(set(leaked))}"
            )


@dataclass(slots=True)
class DualRSIRoundRecord:
    """Audit ledger entry for one slow-loop code evolution round."""

    round_index: int
    policy_code_sha256: str
    ast_passed: bool
    elapsed_seconds: float
    weight_changed: bool
    transition_record: WeightTransitionRecord | None
    dual_rolled_back: bool
    accepted: bool
    failure_stage: str
    rejection_reason: str
    diagnostic_summary: dict[str, Any]
    llm_usage: dict[str, int] = field(default_factory=lambda: _normalize_usage(None))
    git_tag: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize round record to a JSON-compatible dictionary."""
        return {
            "round_index": int(self.round_index),
            "policy_code_sha256": self.policy_code_sha256,
            "ast_passed": bool(self.ast_passed),
            "elapsed_seconds": round(float(self.elapsed_seconds), 4),
            "weight_changed": bool(self.weight_changed),
            "transition_record": (
                self.transition_record.to_dict() if self.transition_record is not None else None
            ),
            "dual_rolled_back": bool(self.dual_rolled_back),
            "accepted": bool(self.accepted),
            "failure_stage": self.failure_stage,
            "rejection_reason": self.rejection_reason,
            "diagnostic_summary": dict(self.diagnostic_summary),
            "llm_usage": _normalize_usage(self.llm_usage),
            "git_tag": self.git_tag,
        }


@dataclass(slots=True)
class LiveSlowLoopEvolutionResult:
    """Full dual-state provenance ledger across all slow-loop evolution rounds."""

    track_name: str
    source_weight_sha256: str
    final_weight_sha256: str
    baseline_policy_code_sha256: str
    final_policy_code_sha256: str
    promoted: bool
    promoted_round: int | None
    total_rounds: int
    rounds: list[DualRSIRoundRecord] = field(default_factory=list)
    total_llm_usage: dict[str, int] = field(default_factory=lambda: _normalize_usage(None))
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize full evolution result to a JSON-compatible dictionary."""
        return {
            "track_name": self.track_name,
            "source_weight_sha256": self.source_weight_sha256,
            "final_weight_sha256": self.final_weight_sha256,
            "baseline_policy_code_sha256": self.baseline_policy_code_sha256,
            "final_policy_code_sha256": self.final_policy_code_sha256,
            "promoted": bool(self.promoted),
            "promoted_round": self.promoted_round,
            "total_rounds": int(self.total_rounds),
            "rounds": [r.to_dict() for r in self.rounds],
            "total_llm_usage": _normalize_usage(self.total_llm_usage),
            "elapsed_seconds": round(float(self.elapsed_seconds), 4),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize evolution result to formatted UTF-8 JSON."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


PolicyGeneratorFn = Callable[
    [int, SlowLoopDiagnosticReport, str, Path],
    tuple[str | None, dict[str, Any] | None],
]


class LiveSlowLoopEvolutionRunner:
    """Host-exclusive Dual-RSI orchestrator for evolving ``slow_loop_policy.py``.

    Enforces four serial hard gates on every candidate policy:
      1. ``G_ast_slow_loop``: static AST security, no monkey-patching, anti-cheat, entry contract.
      2. ``G_train_budget``: isolated execution on deep-copied raw parameters & Pool-2/Pool-0
         data within ``max_train_seconds`` without exceptions.
      3. ``G_weight_changed``: host-exclusive refreeze and raw-tensor SHA-256 verification
         requiring ``candidate_sha256 != source_sha256`` (blocks zero-update exploits).
      4. ``WeightGate``: host-exclusive read-only ``ID zero-regression`` AND ``Pool-2 OOD gain``.

    Any rejection triggers lock-step atomic rollback of BOTH model weights (bit-exact
    ``source_sha256``) AND workspace ``slow_loop_policy.py`` (byte-exact ``pre-slow-N``).
    """

    def __init__(
        self,
        *,
        track_name: str,
        git_gate: WorkspaceGitGate,
        slow_loop_executor: EvolvableSlowLoopExecutor,
        extract_params_fn: Callable[[FrozenModelAdapter], dict[str, Any]],
        apply_params_fn: Callable[[FrozenModelAdapter, dict[str, Any]], None],
        parameter_schema: dict[str, Any],
        auditor: SlowLoopCodeAuditor | None = None,
        policy_filename: str = "slow_loop_policy.py",
        entry_fn_name: str = DEFAULT_ENTRY_FUNCTION,
        max_train_seconds: float = 15.0,
    ) -> None:
        if max_train_seconds <= 0.0:
            raise ValueError("max_train_seconds must be > 0.")
        self.track_name = str(track_name)
        self.git_gate = git_gate
        self.slow_loop_executor = slow_loop_executor
        self.extract_params_fn = extract_params_fn
        self.apply_params_fn = apply_params_fn
        self.parameter_schema = dict(parameter_schema)
        self.auditor = auditor or SlowLoopCodeAuditor(required_entry_fn=entry_fn_name)
        self.policy_filename = str(policy_filename)
        self.entry_fn_name = str(entry_fn_name)
        self.max_train_seconds = float(max_train_seconds)

    def _load_policy_callable(self, policy_path: Path) -> Callable[..., Any]:
        module_name = f"_phys_harness_slow_policy_{uuid.uuid4().hex}"
        spec = importlib.util.spec_from_file_location(module_name, policy_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load module spec from {policy_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        entry_fn = getattr(module, self.entry_fn_name, None)
        if entry_fn is None or not callable(entry_fn):
            raise RuntimeError(
                f"Policy module missing callable entry point '{self.entry_fn_name}'."
            )
        return entry_fn

    def _dual_rollback(
        self,
        *,
        adapter: FrozenModelAdapter,
        base_snapshot: Any,
        source_sha256: str,
        pre_tag: str,
        reject_tag: str,
        reason: str,
        policy_path: Path,
        expected_policy_source: str,
    ) -> None:
        # 1. Atomic weight rollback & bit-exact SHA-256 verification.
        self.slow_loop_executor.restore_adapter(adapter, base_snapshot)
        restored_sha = self.slow_loop_executor.freeze_adapter(adapter)
        if restored_sha != source_sha256:
            raise RuntimeError(
                "Dual atomic rollback failed: restored weight SHA-256 "
                f"'{restored_sha}' != source '{source_sha256}'."
            )
        # 2. Atomic workspace policy code rollback & byte-exact verification.
        self.git_gate.reject_and_rollback(pre_tag, reject_tag, reason)
        if not policy_path.is_file():
            raise RuntimeError(
                f"Dual atomic rollback failed: policy file missing after rollback ({policy_path})."
            )
        restored_source = policy_path.read_text(encoding="utf-8")
        if restored_source != expected_policy_source:
            raise RuntimeError(
                "Dual atomic rollback failed: restored policy source does not match pre-tag."
            )

    def _evaluate_candidate_round(
        self,
        *,
        round_index: int,
        adapter: FrozenModelAdapter,
        base_snapshot: Any,
        source_sha256: str,
        ticket: EscalationTicket,
        policy_path: Path,
        expected_pre_source: str,
        pre_tag: str,
        forbidden_holdout_ids: tuple[str, ...],
        pool2_data: dict[str, Any],
        pool0_replay_data: dict[str, Any],
        policy_context: dict[str, Any],
        eval_context: dict[str, Any],
        baseline_id_metrics: dict[str, Any],
        baseline_ood_metrics: dict[str, Any],
        telemetry_summary: dict[str, Any],
        data_counts: dict[str, int],
        budget_limits: dict[str, Any],
        llm_usage: dict[str, int],
    ) -> tuple[DualRSIRoundRecord, SlowLoopDiagnosticReport]:
        t0 = time.perf_counter()
        reject_tag = f"rejected-slow-{round_index}"
        accept_tag = f"slow-evo-{round_index}"
        strategy_label = f"live_slow_policy_r{round_index}"

        if not policy_path.is_file():
            policy_source = ""
        else:
            policy_source = policy_path.read_text(encoding="utf-8")
        policy_sha = sha256_text(policy_source)

        def _fail(
            stage: str,
            reason: str,
            *,
            ast_passed: bool,
            weight_changed: bool,
            candidate_sha: str,
            id_after: dict[str, Any],
            ood_after: dict[str, Any],
            transition: WeightTransitionRecord | None = None,
        ) -> tuple[DualRSIRoundRecord, SlowLoopDiagnosticReport]:
            self._dual_rollback(
                adapter=adapter,
                base_snapshot=base_snapshot,
                source_sha256=source_sha256,
                pre_tag=pre_tag,
                reject_tag=reject_tag,
                reason=f"[{stage}] {reason}",
                policy_path=policy_path,
                expected_policy_source=expected_pre_source,
            )
            elapsed = round(time.perf_counter() - t0, 4)
            diag = SlowLoopDiagnosticReport(
                round_index=round_index,
                failure_stage=stage,
                rejection_reason=reason,
                id_metrics_before=dict(baseline_id_metrics),
                id_metrics_after=dict(id_after),
                pool2_ood_metrics_before=dict(baseline_ood_metrics),
                pool2_ood_metrics_after=dict(ood_after),
                telemetry_summary=dict(telemetry_summary),
                data_counts=dict(data_counts),
                parameter_schema=dict(self.parameter_schema),
                budget_limits=dict(budget_limits),
            )
            diag.assert_zero_leakage(forbidden_holdout_ids)

            if transition is None:
                transition = WeightTransitionRecord(
                    track_name=self.track_name,
                    strategy_name=strategy_label,
                    ticket_cycle=ticket.cycle,
                    source_sha256=source_sha256,
                    candidate_sha256=candidate_sha,
                    final_active_sha256=source_sha256,
                    accepted=False,
                    rejection_reason=reason,
                    pool2_sample_count=int(data_counts.get("pool2_count", 0)),
                    pool0_replay_count=int(data_counts.get("pool0_count", 0)),
                    id_metrics_before=dict(baseline_id_metrics),
                    id_metrics_after=dict(id_after),
                    ood_metrics_before=dict(baseline_ood_metrics),
                    ood_metrics_after=dict(ood_after),
                    train_steps=0,
                    elapsed_seconds=elapsed,
                )

            rec = DualRSIRoundRecord(
                round_index=round_index,
                policy_code_sha256=policy_sha,
                ast_passed=ast_passed,
                elapsed_seconds=elapsed,
                weight_changed=weight_changed,
                transition_record=transition,
                dual_rolled_back=True,
                accepted=False,
                failure_stage=stage,
                rejection_reason=reason,
                diagnostic_summary=diag.to_dict(),
                llm_usage=llm_usage,
                git_tag=reject_tag,
            )
            return rec, diag

        # Gate 1: G_ast_slow_loop (AST security + anti-cheat + entry contract)
        audit_res = self.auditor.audit_source(
            policy_source,
            protected_sample_ids=forbidden_holdout_ids,
        )
        if not audit_res.passed:
            return _fail(
                "ast_audit",
                f"G_ast_slow_loop failed: {'; '.join(audit_res.violations)}",
                ast_passed=False,
                weight_changed=False,
                candidate_sha=source_sha256,
                id_after=dict(baseline_id_metrics),
                ood_after=dict(baseline_ood_metrics),
            )

        # Gate 2: Controlled dynamic execution on isolated deep copies + G_train_budget
        params_copy = copy.deepcopy(self.extract_params_fn(adapter))
        pool2_copy = copy.deepcopy(pool2_data)
        pool0_copy = copy.deepcopy(pool0_replay_data)
        ctx_copy = copy.deepcopy(policy_context)

        t_train0 = time.perf_counter()
        try:
            entry_fn = self._load_policy_callable(policy_path)
            updated_params = entry_fn(params_copy, pool2_copy, pool0_copy, ctx_copy)
            if not isinstance(updated_params, dict):
                raise TypeError(
                    f"{self.entry_fn_name} must return a dict of updated parameters, "
                    f"got {type(updated_params).__name__}."
                )
        except Exception as exc:  # noqa: BLE001
            return _fail(
                "runtime_error",
                f"Policy execution failed ({type(exc).__name__}): {exc}",
                ast_passed=True,
                weight_changed=False,
                candidate_sha=source_sha256,
                id_after=dict(baseline_id_metrics),
                ood_after=dict(baseline_ood_metrics),
            )
        train_elapsed = time.perf_counter() - t_train0

        if train_elapsed > self.max_train_seconds:
            return _fail(
                "train_budget",
                (
                    f"G_train_budget exceeded: elapsed {train_elapsed:.3f}s > "
                    f"limit {self.max_train_seconds:.3f}s."
                ),
                ast_passed=True,
                weight_changed=False,
                candidate_sha=source_sha256,
                id_after=dict(baseline_id_metrics),
                ood_after=dict(baseline_ood_metrics),
            )

        try:
            self.apply_params_fn(adapter, updated_params)
        except Exception as exc:  # noqa: BLE001
            return _fail(
                "runtime_error",
                f"Host parameter validation/application failed ({type(exc).__name__}): {exc}",
                ast_passed=True,
                weight_changed=False,
                candidate_sha=source_sha256,
                id_after=dict(baseline_id_metrics),
                ood_after=dict(baseline_ood_metrics),
            )

        # Gate 3: Host-exclusive refreeze + G_weight_changed (blocks zero-update exploits)
        candidate_sha256 = self.slow_loop_executor.freeze_adapter(adapter)
        weight_changed = candidate_sha256 != source_sha256
        if not weight_changed:
            return _fail(
                "weight_unchanged",
                (
                    "G_weight_changed failed: candidate SHA-256 is identical to source "
                    f"SHA-256 ({source_sha256[:12]}...); zero-update no-op policies are forbidden."
                ),
                ast_passed=True,
                weight_changed=False,
                candidate_sha=candidate_sha256,
                id_after=dict(baseline_id_metrics),
                ood_after=dict(baseline_ood_metrics),
            )

        # Gate 4: Host-exclusive read-only WeightGate (ID zero-regression AND Pool-2 OOD gain)
        gate_decision = self.slow_loop_executor.evaluate_weight_gate(
            adapter,
            ticket,
            strategy_name=strategy_label,
            baseline_id_metrics=baseline_id_metrics,
            baseline_ood_metrics=baseline_ood_metrics,
            context=eval_context,
        )

        elapsed = round(time.perf_counter() - t0, 4)
        if not gate_decision.accepted:
            rejected_transition = WeightTransitionRecord(
                track_name=self.track_name,
                strategy_name=strategy_label,
                ticket_cycle=ticket.cycle,
                source_sha256=source_sha256,
                candidate_sha256=candidate_sha256,
                final_active_sha256=source_sha256,
                accepted=False,
                rejection_reason=gate_decision.reason,
                pool2_sample_count=int(data_counts.get("pool2_count", 0)),
                pool0_replay_count=int(data_counts.get("pool0_count", 0)),
                id_metrics_before=dict(baseline_id_metrics),
                id_metrics_after=dict(gate_decision.id_metrics),
                ood_metrics_before=dict(baseline_ood_metrics),
                ood_metrics_after=dict(gate_decision.ood_metrics),
                train_steps=int(ctx_copy.get("reported_train_steps", 1)),
                elapsed_seconds=elapsed,
            )
            return _fail(
                "weight_gate",
                gate_decision.reason,
                ast_passed=True,
                weight_changed=True,
                candidate_sha=candidate_sha256,
                id_after=gate_decision.id_metrics,
                ood_after=gate_decision.ood_metrics,
                transition=rejected_transition,
            )

        # Promotion: verify bit-exact refreeze and lock policy code in workspace Git history.
        if not adapter.verify_frozen(candidate_sha256):
            raise RuntimeError(
                "LiveSlowLoopEvolutionRunner invariant violated: promoted adapter failed SHA-256."
            )
        self.git_gate.accept(
            accept_tag,
            f"Accept live slow-loop policy round {round_index} (sha256={candidate_sha256[:12]})",
        )
        accepted_transition = WeightTransitionRecord(
            track_name=self.track_name,
            strategy_name=strategy_label,
            ticket_cycle=ticket.cycle,
            source_sha256=source_sha256,
            candidate_sha256=candidate_sha256,
            final_active_sha256=candidate_sha256,
            accepted=True,
            rejection_reason="",
            pool2_sample_count=int(data_counts.get("pool2_count", 0)),
            pool0_replay_count=int(data_counts.get("pool0_count", 0)),
            id_metrics_before=dict(baseline_id_metrics),
            id_metrics_after=dict(gate_decision.id_metrics),
            ood_metrics_before=dict(baseline_ood_metrics),
            ood_metrics_after=dict(gate_decision.ood_metrics),
            train_steps=int(ctx_copy.get("reported_train_steps", 1)),
            elapsed_seconds=elapsed,
        )
        diag_ok = SlowLoopDiagnosticReport(
            round_index=round_index,
            failure_stage="accepted",
            rejection_reason="",
            id_metrics_before=dict(baseline_id_metrics),
            id_metrics_after=dict(gate_decision.id_metrics),
            pool2_ood_metrics_before=dict(baseline_ood_metrics),
            pool2_ood_metrics_after=dict(gate_decision.ood_metrics),
            telemetry_summary=dict(telemetry_summary),
            data_counts=dict(data_counts),
            parameter_schema=dict(self.parameter_schema),
            budget_limits=dict(budget_limits),
        )
        diag_ok.assert_zero_leakage(forbidden_holdout_ids)

        rec = DualRSIRoundRecord(
            round_index=round_index,
            policy_code_sha256=policy_sha,
            ast_passed=True,
            elapsed_seconds=elapsed,
            weight_changed=True,
            transition_record=accepted_transition,
            dual_rolled_back=False,
            accepted=True,
            failure_stage="accepted",
            rejection_reason="",
            diagnostic_summary=diag_ok.to_dict(),
            llm_usage=llm_usage,
            git_tag=accept_tag,
        )
        return rec, diag_ok

    def run(
        self,
        *,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        policy_generator: PolicyGeneratorFn,
        forbidden_holdout_ids: Iterable[str],
        pool2_data: dict[str, Any],
        pool0_replay_data: dict[str, Any],
        policy_context: dict[str, Any] | None = None,
        eval_context: dict[str, Any] | None = None,
        telemetry_summary: dict[str, Any] | None = None,
        data_counts: dict[str, int] | None = None,
        max_rounds: int = 4,
        on_round_complete: Callable[[DualRSIRoundRecord], None] | None = None,
    ) -> LiveSlowLoopEvolutionResult:
        """Execute Round-0 baseline check followed by up to ``max_rounds`` evolution rounds."""
        if max_rounds < 0:
            raise ValueError("max_rounds must be >= 0.")

        t_total0 = time.perf_counter()
        forbidden_tuple = tuple(str(sid) for sid in forbidden_holdout_ids)
        self.slow_loop_executor.validate_ticket_zero_leakage(ticket, forbidden_tuple)

        policy_path = self.git_gate.workspace_dir / self.policy_filename
        if not policy_path.is_file():
            raise FileNotFoundError(
                f"Baseline slow-loop policy file not found in workspace: {policy_path}"
            )
        baseline_policy_source = policy_path.read_text(encoding="utf-8")
        baseline_policy_sha = sha256_text(baseline_policy_source)

        if not (self.git_gate.workspace_dir / ".git").exists():
            self.git_gate.init_repo(
                baseline_tag="slow-evo-0",
                message="Initialize baseline slow_loop_policy.py",
            )
            active_safe_tag = "slow-evo-0"
        else:
            existing_tags = set(self.git_gate.list_tags())
            active_safe_tag = "slow-evo-0"
            if active_safe_tag not in existing_tags:
                self.git_gate.snapshot(
                    active_safe_tag,
                    message="Snapshot baseline slow_loop_policy.py",
                )

        # Capture host-exclusive baseline weight fingerprint, snapshot, and metrics.
        source_sha256 = self.slow_loop_executor.freeze_adapter(adapter)
        base_snapshot = self.slow_loop_executor.snapshot_adapter(adapter)
        merged_eval_ctx = dict(eval_context or {})
        baseline_id_metrics, baseline_ood_metrics = (
            self.slow_loop_executor.measure_baseline_metrics(
                adapter,
                ticket,
                strategy_name="live_slow_policy_baseline",
                context=merged_eval_ctx,
            )
        )

        eff_telemetry = dict(telemetry_summary or ticket.diagnostics_summary)
        eff_counts = dict(
            data_counts
            or {
                "pool2_count": len(ticket.cleaned_ood_sample_ids),
                "pool0_count": 0,
            }
        )
        budget_limits = {
            "max_train_seconds": self.max_train_seconds,
            "max_rounds": int(max_rounds),
        }
        base_policy_ctx = dict(policy_context or {})

        rounds: list[DualRSIRoundRecord] = []
        total_usage = _normalize_usage(None)
        promoted = False
        promoted_round: int | None = None

        # Round 0: Evaluate initial baseline policy in workspace.
        rec0, last_diag = self._evaluate_candidate_round(
            round_index=0,
            adapter=adapter,
            base_snapshot=base_snapshot,
            source_sha256=source_sha256,
            ticket=ticket,
            policy_path=policy_path,
            expected_pre_source=baseline_policy_source,
            pre_tag=active_safe_tag,
            forbidden_holdout_ids=forbidden_tuple,
            pool2_data=pool2_data,
            pool0_replay_data=pool0_replay_data,
            policy_context=base_policy_ctx,
            eval_context=merged_eval_ctx,
            baseline_id_metrics=baseline_id_metrics,
            baseline_ood_metrics=baseline_ood_metrics,
            telemetry_summary=eff_telemetry,
            data_counts=eff_counts,
            budget_limits=budget_limits,
            llm_usage=_normalize_usage(None),
        )
        rounds.append(rec0)
        if on_round_complete is not None:
            on_round_complete(rec0)
        if rec0.accepted:
            promoted = True
            promoted_round = 0

        # Rounds 1..max_rounds: Evolve slow_loop_policy.py from zero-leakage diagnostics.
        if not promoted:
            for r_idx in range(1, max_rounds + 1):
                current_safe_source = policy_path.read_text(encoding="utf-8")

                candidate_source, raw_usage = policy_generator(
                    r_idx,
                    last_diag,
                    current_safe_source,
                    self.git_gate.workspace_dir,
                )
                round_usage = _normalize_usage(raw_usage)
                for key in total_usage:
                    total_usage[key] += round_usage[key]

                if candidate_source is not None:
                    policy_path.write_text(candidate_source, encoding="utf-8")

                rec, last_diag = self._evaluate_candidate_round(
                    round_index=r_idx,
                    adapter=adapter,
                    base_snapshot=base_snapshot,
                    source_sha256=source_sha256,
                    ticket=ticket,
                    policy_path=policy_path,
                    expected_pre_source=current_safe_source,
                    pre_tag=active_safe_tag,
                    forbidden_holdout_ids=forbidden_tuple,
                    pool2_data=pool2_data,
                    pool0_replay_data=pool0_replay_data,
                    policy_context=base_policy_ctx,
                    eval_context=merged_eval_ctx,
                    baseline_id_metrics=baseline_id_metrics,
                    baseline_ood_metrics=baseline_ood_metrics,
                    telemetry_summary=eff_telemetry,
                    data_counts=eff_counts,
                    budget_limits=budget_limits,
                    llm_usage=round_usage,
                )
                rounds.append(rec)
                if on_round_complete is not None:
                    on_round_complete(rec)
                if rec.accepted:
                    promoted = True
                    promoted_round = r_idx
                    break

        final_weight_sha256 = self.slow_loop_executor.freeze_adapter(adapter)
        final_policy_sha = sha256_text(policy_path.read_text(encoding="utf-8"))
        total_elapsed = round(time.perf_counter() - t_total0, 4)

        return LiveSlowLoopEvolutionResult(
            track_name=self.track_name,
            source_weight_sha256=source_sha256,
            final_weight_sha256=final_weight_sha256,
            baseline_policy_code_sha256=baseline_policy_sha,
            final_policy_code_sha256=final_policy_sha,
            promoted=promoted,
            promoted_round=promoted_round,
            total_rounds=len(rounds),
            rounds=rounds,
            total_llm_usage=total_usage,
            elapsed_seconds=total_elapsed,
        )


__all__ = [
    "DEFAULT_ENTRY_FUNCTION",
    "DualRSIRoundRecord",
    "LiveSlowLoopEvolutionResult",
    "LiveSlowLoopEvolutionRunner",
    "PolicyGeneratorFn",
    "SLOW_LOOP_FORBIDDEN_CALLS",
    "SLOW_LOOP_FORBIDDEN_DUNDER_ATTRS",
    "SLOW_LOOP_FORBIDDEN_MODULES",
    "SlowLoopCodeAuditor",
    "SlowLoopDiagnosticReport",
    "VALID_FAILURE_STAGES",
    "sha256_text",
]
