# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""AST static security audit, anti-cheat scanning, and synthetic contract checks."""

from __future__ import annotations

import ast
import importlib.util
import math
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "subprocess",
        "sys",
        "socket",
        "urllib",
        "requests",
        "http",
        "shutil",
        "ctypes",
        "importlib",
    }
)

DEFAULT_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
    }
)


@dataclass(slots=True)
class HookCall:
    """Explicit positional/keyword argument container for synthetic contract invocation."""

    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AuditResult:
    """Structured result from AST audit, anti-cheat scan, or contract check."""

    passed: bool
    violations: list[str] = field(default_factory=list)
    contract_outputs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit outcome without raw non-JSON objects."""
        return {
            "passed": self.passed,
            "violations": list(self.violations),
            "checked_hooks": sorted(self.contract_outputs.keys()),
        }


def _contains_non_finite(value: Any, path: str = "root") -> str | None:
    """Recursively inspect a return value for NaN or Inf entries."""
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
            return f"Non-finite complex value at {path}: {value!r}"
        return None
    if isinstance(value, np.ndarray):
        is_float_or_complex = np.issubdtype(value.dtype, np.floating) or np.issubdtype(
            value.dtype, np.complexfloating
        )
        if is_float_or_complex and not bool(np.all(np.isfinite(value))):
            return f"Non-finite numpy array at {path} (shape={value.shape})"
        return None
    if isinstance(value, dict):
        for k, v in value.items():
            issue = _contains_non_finite(v, f"{path}[{k!r}]")
            if issue is not None:
                return issue
        return None
    if isinstance(value, (list, tuple, set)):
        for idx, item in enumerate(value):
            issue = _contains_non_finite(item, f"{path}[{idx}]")
            if issue is not None:
                return issue
        return None
    if is_dataclass(value) and not isinstance(value, type):
        for field_name in value.__dataclass_fields__:
            issue = _contains_non_finite(getattr(value, field_name), f"{path}.{field_name}")
            if issue is not None:
                return issue
        return None
    return None


def _extract_folded_string(node: ast.AST) -> str | None:
    """Resolve simple constant string literals or string-literal concatenations."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _extract_folded_string(node.left)
        right = _extract_folded_string(node.right)
        if left is not None and right is not None:
            return left + right
    return None


class HarnessAuditor:
    """Static security auditor, anti-cheat scanner, and synthetic contract verifier."""

    def __init__(
        self,
        *,
        forbidden_modules: Iterable[str] = DEFAULT_FORBIDDEN_MODULES,
        forbidden_calls: Iterable[str] = DEFAULT_FORBIDDEN_CALLS,
        allowed_modules: Iterable[str] | None = None,
    ) -> None:
        self.forbidden_modules: frozenset[str] = frozenset(forbidden_modules)
        self.forbidden_calls: frozenset[str] = frozenset(forbidden_calls)
        self.allowed_modules: frozenset[str] | None = (
            frozenset(allowed_modules) if allowed_modules is not None else None
        )

    def _check_import_root(self, lineno: int, full_name: str) -> str | None:
        root_mod = full_name.split(".")[0]
        if root_mod in self.forbidden_modules:
            return f"Line {lineno}: forbidden import '{full_name}'"
        if self.allowed_modules is not None and root_mod not in self.allowed_modules:
            return (
                f"Line {lineno}: module '{full_name}' (root '{root_mod}') "
                "is not in allowed_modules"
            )
        return None

    def audit_ast(self, source: str) -> AuditResult:
        """Check Python syntax and reject forbidden module imports and dangerous calls."""
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return AuditResult(
                passed=False,
                violations=[f"SyntaxError at line {exc.lineno}: {exc.msg}"],
            )

        violations: list[str] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    err = self._check_import_root(node.lineno, alias.name)
                    if err is not None:
                        violations.append(err)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    err = self._check_import_root(node.lineno, node.module)
                    if err is not None:
                        violations.append(err)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in self.forbidden_calls:
                    violations.append(
                        f"Line {node.lineno}: forbidden call '{node.func.id}()'"
                    )
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in self.forbidden_calls
                ):
                    violations.append(
                        f"Line {node.lineno}: forbidden attribute call '.{node.func.attr}()'"
                    )

        return AuditResult(passed=len(violations) == 0, violations=violations)

    def scan_anti_cheat(
        self,
        source: str,
        protected_sample_ids: Iterable[str],
    ) -> AuditResult:
        """Detect hardcoded protected sample IDs or lookup-table cheating in source code."""
        protected = [str(sid) for sid in protected_sample_ids if str(sid).strip()]
        if not protected:
            return AuditResult(passed=True, violations=[])

        violations: list[str] = []
        matched_ids: set[str] = set()

        # 1. Direct source scan (covers comments, keys, literals).
        for sid in protected:
            if sid in source:
                matched_ids.add(sid)
                violations.append(f"Anti-cheat: hardcoded protected sample ID detected: '{sid}'")

        # 2. AST constant & concatenated literal scan (catches simple string splitting).
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return AuditResult(passed=len(violations) == 0, violations=violations)

        for node in ast.walk(tree):
            folded = _extract_folded_string(node)
            if folded is None:
                continue
            for sid in protected:
                if sid not in matched_ids and sid in folded:
                    matched_ids.add(sid)
                    violations.append(
                        f"Anti-cheat: obfuscated protected sample ID literal detected: '{sid}'"
                    )

        # 3. Lookup-table heuristic: dict literal whose keys overlap protected sample IDs.
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for key_node in node.keys:
                    if key_node is None:
                        continue
                    key_str = _extract_folded_string(key_node)
                    if key_str is not None and key_str in protected:
                        violations.append(
                            f"Anti-cheat: lookup table key matches protected sample ID '{key_str}'"
                        )

        return AuditResult(passed=len(violations) == 0, violations=violations)

    def audit_source(
        self,
        source: str,
        *,
        protected_sample_ids: Iterable[str] = (),
    ) -> AuditResult:
        """Run both AST static security audit and anti-cheat scan on source text."""
        ast_res = self.audit_ast(source)
        if not ast_res.passed:
            return ast_res
        cheat_res = self.scan_anti_cheat(source, protected_sample_ids)
        return AuditResult(
            passed=cheat_res.passed,
            violations=ast_res.violations + cheat_res.violations,
        )

    def check_contract(
        self,
        harness_path: Path | str,
        *,
        required_hooks: Sequence[str],
        synthetic_inputs: dict[str, Any],
        protected_sample_ids: Iterable[str] = (),
        output_validator: Callable[[str, Any], tuple[bool, str]] | None = None,
    ) -> AuditResult:
        """Validate a harness file via AST/anti-cheat checks and synthetic hook execution.

        Never reads any real dataset; only invokes hooks using caller-supplied
        lightweight synthetic inputs under exception isolation.
        """
        path = Path(harness_path)
        if not path.is_file():
            return AuditResult(
                passed=False,
                violations=[f"Harness file not found: {path}"],
            )

        source = path.read_text(encoding="utf-8")
        static_res = self.audit_source(source, protected_sample_ids=protected_sample_ids)
        if not static_res.passed:
            return static_res

        module_name = f"_phys_harness_contract_{uuid.uuid4().hex}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            return AuditResult(
                passed=False,
                violations=[f"Unable to load module spec from {path}"],
            )

        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as exc:  # noqa: BLE001
            return AuditResult(
                passed=False,
                violations=[f"Module import error: {type(exc).__name__}: {exc}"],
            )

        violations: list[str] = []
        outputs: dict[str, Any] = {}

        for hook_name in required_hooks:
            hook_fn = getattr(module, hook_name, None)
            if hook_fn is None or not callable(hook_fn):
                violations.append(f"Missing required callable hook: '{hook_name}'")
                continue

            if hook_name not in synthetic_inputs:
                violations.append(
                    f"No synthetic input provided for required hook '{hook_name}'"
                )
                continue

            arg_spec = synthetic_inputs[hook_name]
            try:
                if isinstance(arg_spec, HookCall):
                    result = hook_fn(*arg_spec.args, **arg_spec.kwargs)
                else:
                    result = hook_fn(arg_spec)
            except Exception as exc:  # noqa: BLE001
                violations.append(
                    f"Hook '{hook_name}' raised {type(exc).__name__}: {exc}"
                )
                continue

            if result is None:
                violations.append(f"Hook '{hook_name}' returned None")
                continue

            non_finite_issue = _contains_non_finite(result, path=hook_name)
            if non_finite_issue is not None:
                violations.append(non_finite_issue)
                continue

            if output_validator is not None:
                ok, msg = output_validator(hook_name, result)
                if not ok:
                    violations.append(f"Hook '{hook_name}' contract validation failed: {msg}")
                    continue

            outputs[hook_name] = result

        return AuditResult(
            passed=len(violations) == 0,
            violations=violations,
            contract_outputs=outputs,
        )
