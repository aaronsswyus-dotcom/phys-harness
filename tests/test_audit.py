# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Unit tests for HarnessAuditor (AST safety, anti-cheat, synthetic contract)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phys_harness.audit import HarnessAuditor


@pytest.mark.parametrize(
    "bad_source",
    [
        "import os\nx = 1\n",
        "from subprocess import run\n",
        "import sys\n",
        "import socket\n",
        "import urllib.request\n",
        "import requests\n",
        "from http.client import HTTPConnection\n",
        "import shutil\n",
        "import ctypes\n",
        "import importlib\n",
        "x = eval('1 + 1')\n",
        "exec('a = 1')\n",
        "compile('1', '<x>', 'eval')\n",
        "__import__('math')\n",
        "f = open('secret.txt')\n",
    ],
)
def test_ast_audit_blocks_dangerous_imports_and_calls(bad_source: str) -> None:
    auditor = HarnessAuditor()
    result = auditor.audit_ast(bad_source)
    assert result.passed is False
    assert len(result.violations) >= 1


def test_ast_audit_rejects_syntax_error_and_accepts_clean_math_code() -> None:
    auditor = HarnessAuditor()
    bad_syntax = "def broken(:\n    return 1\n"
    res_bad = auditor.audit_ast(bad_syntax)
    assert res_bad.passed is False
    assert any("SyntaxError" in msg for msg in res_bad.violations)

    clean_source = (
        "import math\n"
        "import numpy as np\n"
        "def run_harness(sample):\n"
        "    return {'y': float(np.mean(sample['x'])) + math.sin(0.0)}\n"
    )
    res_ok = auditor.audit_ast(clean_source)
    assert res_ok.passed is True
    assert res_ok.violations == []


def test_anti_cheat_blocks_hardcoded_and_obfuscated_sample_ids() -> None:
    auditor = HarnessAuditor()
    protected = ["holdout_scene_001", "train_token_999"]

    direct_cheat = (
        "def run_harness(sample):\n"
        "    if sample['id'] == 'holdout_scene_001':\n"
        "        return {'y': 42.0}\n"
        "    return {'y': 0.0}\n"
    )
    res_direct = auditor.scan_anti_cheat(direct_cheat, protected)
    assert res_direct.passed is False
    assert any("holdout_scene_001" in v for v in res_direct.violations)

    obfuscated_cheat = (
        "def run_harness(sample):\n"
        "    table = {'train_token_' + '999': 1.23}\n"
        "    return {'y': table.get(sample['id'], 0.0)}\n"
    )
    res_obf = auditor.scan_anti_cheat(obfuscated_cheat, protected)
    assert res_obf.passed is False
    assert any("train_token_999" in v for v in res_obf.violations)

    clean = "def run_harness(sample):\n    return {'y': float(sample['x']) * 2.0}\n"
    res_clean = auditor.scan_anti_cheat(clean, protected)
    assert res_clean.passed is True


def test_check_contract_valid_and_invalid_harnesses(tmp_path: Path) -> None:
    auditor = HarnessAuditor()
    synthetic = {"predict_step": {"vec": np.array([1.0, 2.0, 3.0], dtype=np.float64)}}

    # 1. Valid harness passes cleanly.
    valid_path = tmp_path / "valid_harness.py"
    valid_path.write_text(
        "import numpy as np\n"
        "def predict_step(sample):\n"
        "    arr = np.asarray(sample['vec'], dtype=np.float64)\n"
        "    return {'norm': float(np.linalg.norm(arr)), 'scaled': arr * 0.5}\n",
        encoding="utf-8",
    )
    res_ok = auditor.check_contract(
        valid_path,
        required_hooks=["predict_step"],
        synthetic_inputs=synthetic,
        output_validator=lambda _name, out: (
            isinstance(out, dict) and "norm" in out,
            "must return dict with 'norm'",
        ),
    )
    assert res_ok.passed is True
    assert "predict_step" in res_ok.contract_outputs

    # 2. Missing hook fails.
    missing_path = tmp_path / "missing_hook.py"
    missing_path.write_text("def other_fn(sample):\n    return {'norm': 1.0}\n", encoding="utf-8")
    res_missing = auditor.check_contract(
        missing_path,
        required_hooks=["predict_step"],
        synthetic_inputs=synthetic,
    )
    assert res_missing.passed is False
    assert any("Missing required callable hook" in v for v in res_missing.violations)

    # 3. NaN / Inf output fails.
    nan_path = tmp_path / "nan_harness.py"
    nan_path.write_text(
        "import numpy as np\n"
        "def predict_step(sample):\n"
        "    return {'norm': float('nan'), 'scaled': np.array([np.inf])}\n",
        encoding="utf-8",
    )
    res_nan = auditor.check_contract(
        nan_path,
        required_hooks=["predict_step"],
        synthetic_inputs=synthetic,
    )
    assert res_nan.passed is False
    assert any("Non-finite" in v for v in res_nan.violations)

    # 4. Unsafe harness is blocked statically BEFORE execution (side-effect file never created).
    marker = tmp_path / "should_not_exist.txt"
    unsafe_path = tmp_path / "unsafe_harness.py"
    unsafe_path.write_text(
        f"open({str(marker)!r}, 'w').write('pwned')\n"
        "def predict_step(sample):\n"
        "    return {'norm': 1.0}\n",
        encoding="utf-8",
    )
    res_unsafe = auditor.check_contract(
        unsafe_path,
        required_hooks=["predict_step"],
        synthetic_inputs=synthetic,
    )
    assert res_unsafe.passed is False
    assert not marker.exists()
