# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Zero-regression gating and history-preserving atomic Git rollback."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from phys_harness.protocol import EvalReport


@dataclass(slots=True)
class GateDecision:
    """Decision returned by the zero-regression candidate acceptance gate."""

    accepted: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.accepted


def should_accept_candidate(
    candidate_id_report: EvalReport,
    best_id_report: EvalReport,
    *,
    tolerance: float = 1e-6,
    candidate_train_report: EvalReport | None = None,
    best_train_report: EvalReport | None = None,
    require_train_non_regression: bool = False,
    require_strict_improvement: bool = False,
) -> GateDecision:
    """Enforce zero-regression acceptance criteria on ID hold-out and optional Train splits.

    Mandatory ID hold-out rules:
      1. ``candidate_id_report.pass_count >= best_id_report.pass_count``
      2. ``candidate_id_report.mean_score >= best_id_report.mean_score - tolerance``

    Optional Train rules (when ``require_train_non_regression=True``):
      3. ``candidate_train_report.pass_count >= best_train_report.pass_count``
      4. ``candidate_train_report.mean_score >= best_train_report.mean_score - tolerance``
    """
    details: dict[str, Any] = {
        "id_pass_delta": candidate_id_report.pass_count - best_id_report.pass_count,
        "id_score_delta": candidate_id_report.mean_score - best_id_report.mean_score,
        "tolerance": tolerance,
    }

    if candidate_id_report.pass_count < best_id_report.pass_count:
        return GateDecision(
            accepted=False,
            reason=(
                f"ID hold-out pass_count regressed: "
                f"{candidate_id_report.pass_count} < {best_id_report.pass_count}"
            ),
            details=details,
        )

    if candidate_id_report.mean_score < best_id_report.mean_score - tolerance:
        return GateDecision(
            accepted=False,
            reason=(
                f"ID hold-out mean_score regressed beyond tolerance {tolerance}: "
                f"{candidate_id_report.mean_score:.6f} < {best_id_report.mean_score:.6f}"
            ),
            details=details,
        )

    if require_train_non_regression:
        if candidate_train_report is None or best_train_report is None:
            raise ValueError(
                "candidate_train_report and best_train_report are required when "
                "require_train_non_regression=True."
            )
        details["train_pass_delta"] = (
            candidate_train_report.pass_count - best_train_report.pass_count
        )
        details["train_score_delta"] = (
            candidate_train_report.mean_score - best_train_report.mean_score
        )
        if candidate_train_report.pass_count < best_train_report.pass_count:
            return GateDecision(
                accepted=False,
                reason=(
                    f"Train pass_count regressed: "
                    f"{candidate_train_report.pass_count} < {best_train_report.pass_count}"
                ),
                details=details,
            )
        if candidate_train_report.mean_score < best_train_report.mean_score - tolerance:
            return GateDecision(
                accepted=False,
                reason=(
                    f"Train mean_score regressed beyond tolerance {tolerance}: "
                    f"{candidate_train_report.mean_score:.6f} < "
                    f"{best_train_report.mean_score:.6f}"
                ),
                details=details,
            )

    if require_strict_improvement:
        id_improved = (
            candidate_id_report.pass_count > best_id_report.pass_count
            or candidate_id_report.mean_score > best_id_report.mean_score + tolerance
        )
        train_improved = False
        if candidate_train_report is not None and best_train_report is not None:
            train_improved = (
                candidate_train_report.pass_count > best_train_report.pass_count
                or candidate_train_report.mean_score > best_train_report.mean_score + tolerance
            )
        if not (id_improved or train_improved):
            return GateDecision(
                accepted=False,
                reason="Candidate showed no strict improvement over baseline.",
                details=details,
            )

    return GateDecision(
        accepted=True,
        reason="Candidate satisfied zero-regression acceptance gate.",
        details=details,
    )


class GitGateError(RuntimeError):
    """Raised when an underlying workspace Git operation fails."""


class WorkspaceGitGate:
    """Pure-Python, Windows UTF-8 safe Git audit and atomic rollback controller.

    Preserves full commit and tag audit history:
      - ``evo-0``: initial baseline tag
      - ``pre-evo-N``: snapshot immediately before candidate cycle N
      - ``evo-N``: accepted candidate promotion tag
      - ``rejected-evo-N``: preserved commit tag for a rejected candidate,
        followed by a rollback commit restoring the tree 100% back to ``pre-evo-N``.
    """

    def __init__(
        self,
        workspace_dir: Path | str,
        *,
        author_name: str = "phys-harness-bot",
        author_email: str = "bot@phys-harness.local",
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.author_name = author_name
        self.author_email = author_email

    def _run_git(self, *args: str) -> str:
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        proc = subprocess.run(
            ["git", "-c", "core.quotepath=false", *args],
            cwd=str(self.workspace_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            stderr = proc.stderr.strip()
            stdout = proc.stdout.strip()
            detail = stderr or stdout or f"exit code {proc.returncode}"
            raise GitGateError(f"git {' '.join(args)} failed: {detail}")
        return proc.stdout.strip()

    def init_repo(
        self,
        *,
        baseline_tag: str = "evo-0",
        message: str = "Initialize baseline workspace",
    ) -> str:
        """Initialize a Git repository in workspace_dir and tag baseline ``evo-0``."""
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._run_git("init")
        self._run_git("config", "user.name", self.author_name)
        self._run_git("config", "user.email", self.author_email)
        self._run_git("add", "-A")
        self._run_git("commit", "--allow-empty", "-m", message)
        self._run_git("tag", baseline_tag)
        return self.rev_parse("HEAD")

    def snapshot(self, tag: str, *, message: str | None = None) -> str:
        """Record pre-evolution workspace state under ``tag`` (e.g. ``pre-evo-1``)."""
        if self.status_short():
            commit_msg = message or f"Snapshot before {tag}"
            self._run_git("add", "-A")
            self._run_git("commit", "-m", commit_msg)
        self._run_git("tag", tag)
        return self.rev_parse(tag)

    def accept(self, tag: str, message: str) -> str:
        """Commit accepted workspace changes and tag them with ``tag`` (e.g. ``evo-1``)."""
        self._run_git("add", "-A")
        self._run_git("commit", "--allow-empty", "-m", message)
        self._run_git("tag", tag)
        return self.rev_parse(tag)

    def reject_and_rollback(
        self,
        pre_tag: str,
        reject_tag: str,
        reason: str,
    ) -> str:
        """Preserve failed candidate under ``reject_tag`` and atomically restore ``pre_tag``.

        After this call:
          1. ``reject_tag`` permanently points to the failed candidate commit.
          2. Both the Git index and working directory are restored 100% to ``pre_tag``
             (including removing newly added files and restoring deleted/modified files).
          3. A clean rollback commit is recorded on top of ``reject_tag``.
        """
        # Confirm pre_tag exists before altering history.
        self.rev_parse(pre_tag)

        # 1. Commit and tag the failed candidate for permanent auditability.
        self._run_git("add", "-A")
        self._run_git(
            "commit",
            "--allow-empty",
            "-m",
            f"Rejected candidate ({reject_tag}): {reason}",
        )
        self._run_git("tag", reject_tag)

        # 2. Restore index and working tree byte-for-byte to pre_tag.
        self._run_git("read-tree", "--reset", "-u", pre_tag)
        self._run_git("clean", "-fd")

        # 3. Record rollback commit so HEAD tree == pre_tag tree cleanly.
        self._run_git(
            "commit",
            "--allow-empty",
            "-m",
            f"Rollback to {pre_tag} after {reject_tag}: {reason}",
        )
        return self.rev_parse("HEAD")

    def rev_parse(self, ref: str) -> str:
        """Resolve a Git ref or tag to its full commit SHA."""
        return self._run_git("rev-parse", ref)

    def list_tags(self) -> list[str]:
        """Return all tags in the workspace repository."""
        out = self._run_git("tag", "--list")
        if not out:
            return []
        return [line.strip() for line in out.splitlines() if line.strip()]

    def status_short(self) -> str:
        """Return ``git status --porcelain`` output."""
        return self._run_git("status", "--porcelain")

    def show_file_at_tag(self, tag: str, rel_path: str) -> str:
        """Read a UTF-8 file's content as recorded at a specific Git tag."""
        posix_path = rel_path.replace("\\", "/")
        return self._run_git("show", f"{tag}:{posix_path}")
