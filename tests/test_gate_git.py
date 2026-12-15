# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Unit tests for zero-regression gate and history-preserving WorkspaceGitGate."""

from __future__ import annotations

from pathlib import Path

from phys_harness.gate_git import WorkspaceGitGate, should_accept_candidate
from phys_harness.protocol import EvalReport


def _make_report(split: str, pass_count: int, total: int, mean_score: float) -> EvalReport:
    return EvalReport(
        split_name=split,
        pass_count=pass_count,
        total_count=total,
        mean_score=mean_score,
        raw_mean_score=mean_score,
    )


def test_should_accept_candidate_rejects_pass_drop_even_if_mean_rises() -> None:
    best_id = _make_report("id_holdout", pass_count=9, total=10, mean_score=0.840)
    # One fewer sample passed, even though mean_score edged up slightly!
    regressed_id = _make_report("id_holdout", pass_count=8, total=10, mean_score=0.845)

    decision = should_accept_candidate(regressed_id, best_id)
    assert decision.accepted is False
    assert bool(decision) is False
    assert "pass_count regressed" in decision.reason


def test_should_accept_candidate_tolerance_and_train_non_regression() -> None:
    best_id = _make_report("id_holdout", pass_count=9, total=10, mean_score=0.920000)
    within_tol_id = _make_report("id_holdout", pass_count=9, total=10, mean_score=0.9199995)
    below_tol_id = _make_report("id_holdout", pass_count=9, total=10, mean_score=0.919990)

    assert should_accept_candidate(within_tol_id, best_id, tolerance=1e-6).accepted is True
    assert should_accept_candidate(below_tol_id, best_id, tolerance=1e-6).accepted is False

    best_train = _make_report("train", pass_count=20, total=20, mean_score=0.95)
    bad_train = _make_report("train", pass_count=19, total=20, mean_score=0.94)
    decision = should_accept_candidate(
        within_tol_id,
        best_id,
        candidate_train_report=bad_train,
        best_train_report=best_train,
        require_train_non_regression=True,
    )
    assert decision.accepted is False
    assert "Train pass_count regressed" in decision.reason


def test_workspace_git_gate_accept_and_history_preserving_rollback(tmp_path: Path) -> None:
    workspace = tmp_path / "evo_workspace"
    workspace.mkdir()
    harness = workspace / "harness.py"
    helper = workspace / "helper.py"

    harness.write_text("VERSION = 'v0'\n", encoding="utf-8")
    helper.write_text("KEEP = True\n", encoding="utf-8")

    gate = WorkspaceGitGate(workspace)
    gate.init_repo()
    assert "evo-0" in gate.list_tags()
    assert gate.status_short() == ""

    # Cycle 1: snapshot -> improve -> accept.
    gate.snapshot("pre-evo-1")
    harness.write_text("VERSION = 'v1-good'\n", encoding="utf-8")
    gate.accept("evo-1", "Accepted cycle 1 improvement")
    assert "pre-evo-1" in gate.list_tags()
    assert "evo-1" in gate.list_tags()
    assert harness.read_text(encoding="utf-8") == "VERSION = 'v1-good'\n"

    # Cycle 2: snapshot -> regressive edits (modify, delete, and add stray file) -> rollback.
    gate.snapshot("pre-evo-2")
    harness.write_text("VERSION = 'v2-regressed-broken'\n", encoding="utf-8")
    helper.unlink()
    stray = workspace / "stray_candidate_file.py"
    stray.write_text("STRAY = 123\n", encoding="utf-8")

    gate.reject_and_rollback(
        pre_tag="pre-evo-2",
        reject_tag="rejected-evo-2",
        reason="ID hold-out pass_count dropped from 10 to 8",
    )

    # 1. Working tree must be 100% restored to pre-evo-2 and clean.
    assert harness.read_text(encoding="utf-8") == "VERSION = 'v1-good'\n"
    assert helper.exists()
    assert helper.read_text(encoding="utf-8") == "KEEP = True\n"
    assert not stray.exists()
    assert gate.status_short() == ""

    # 2. Rejected candidate commit & tag must remain permanently auditable.
    tags = gate.list_tags()
    assert "rejected-evo-2" in tags
    rejected_content = gate.show_file_at_tag("rejected-evo-2", "harness.py")
    assert "v2-regressed-broken" in rejected_content
    stray_at_reject = gate.show_file_at_tag("rejected-evo-2", "stray_candidate_file.py")
    assert "STRAY = 123" in stray_at_reject
