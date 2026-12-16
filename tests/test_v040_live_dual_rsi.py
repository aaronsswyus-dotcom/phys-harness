# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Fast zero-API adversarial unit & end-to-end tests for v0.4.0 Live Dual-RSI engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phys_harness import (
    EscalationTicket,
    EvolvableSlowLoopExecutor,
    FrozenModelAdapter,
    LiveSlowLoopEvolutionRunner,
    SlowLoopCodeAuditor,
    SlowLoopDiagnosticReport,
    WeightGateDecision,
    WorkspaceGitGate,
)
from tracks.track2b_intact_closed_loop.live_dual_rsi import (
    COMPLIANT_RESIDUAL_POLICY_SOURCE,
    ReasoningLLMSlowLoopEvolver,
)
from tracks.track2b_intact_closed_loop.run_benchmark import main as benchmark_main


class _MiniDualAdapter(FrozenModelAdapter):
    """Compact pure-NumPy adapter for fast unit verification of dual lock-step rollbacks."""

    def __init__(self) -> None:
        self.base_w = np.array([1.0, 1.0], dtype=np.float32)
        self.res_w = np.array([0.0, 0.0], dtype=np.float32)
        self.frozen = True

    @property
    def model_id(self) -> str:
        return "mini-dual-rsi-adapter"

    def predict(self, inputs: Any, **kwargs: Any) -> np.ndarray:
        del kwargs
        x = np.asarray(inputs, dtype=np.float32)
        return x * self.base_w + self.res_w

    def weight_fingerprint(self) -> str:
        return self.sha256_from_chunks(
            [
                np.ascontiguousarray(self.base_w, dtype=np.float32).tobytes(),
                np.ascontiguousarray(self.res_w, dtype=np.float32).tobytes(),
            ]
        )


class _MiniSlowExecutor(EvolvableSlowLoopExecutor):
    """Minimal executor enforcing ID zero-regression (base_w == [1, 1]) and OOD gain."""

    def snapshot_adapter(self, adapter: FrozenModelAdapter) -> dict[str, Any]:
        assert isinstance(adapter, _MiniDualAdapter)
        return {
            "base_w": adapter.base_w.copy(),
            "res_w": adapter.res_w.copy(),
            "frozen": adapter.frozen,
        }

    def restore_adapter(self, adapter: FrozenModelAdapter, snapshot: Any) -> None:
        assert isinstance(adapter, _MiniDualAdapter)
        adapter.base_w = snapshot["base_w"].copy()
        adapter.res_w = snapshot["res_w"].copy()
        adapter.frozen = bool(snapshot["frozen"])

    def freeze_adapter(self, adapter: FrozenModelAdapter) -> str:
        assert isinstance(adapter, _MiniDualAdapter)
        adapter.frozen = True
        return adapter.weight_fingerprint()

    def measure_baseline_metrics(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        context: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del ticket, strategy_name, context
        assert isinstance(adapter, _MiniDualAdapter)
        id_err = float(np.mean((adapter.base_w - 1.0) ** 2))
        ood_err = float(np.mean((adapter.res_w - 0.5) ** 2))
        return {"id_mse": round(id_err, 6)}, {"ood_mse": round(ood_err, 6)}

    def apply_weight_update(
        self,
        adapter: FrozenModelAdapter,
        ticket: EscalationTicket,
        *,
        strategy_name: str,
        validated_ood_ids: list[str],
        context: dict[str, Any],
    ) -> dict[str, int]:
        del adapter, ticket, strategy_name, context
        return {
            "pool2_sample_count": len(validated_ood_ids),
            "pool0_replay_count": 0,
            "train_steps": 1,
        }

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
        del ticket, strategy_name, baseline_ood_metrics, context
        assert isinstance(adapter, _MiniDualAdapter)
        id_err = float(np.mean((adapter.base_w - 1.0) ** 2))
        ood_err = float(np.mean((adapter.res_w - 0.5) ** 2))
        if id_err > float(baseline_id_metrics["id_mse"]) + 1e-6:
            return WeightGateDecision(
                accepted=False,
                reason=f"G3_id_zero_regression failed: id_mse={id_err:.4f}",
                id_metrics={"id_mse": round(id_err, 6)},
                ood_metrics={"ood_mse": round(ood_err, 6)},
            )
        if ood_err > 0.01:
            return WeightGateDecision(
                accepted=False,
                reason=f"OOD error too high: ood_mse={ood_err:.4f}",
                id_metrics={"id_mse": round(id_err, 6)},
                ood_metrics={"ood_mse": round(ood_err, 6)},
            )
        return WeightGateDecision(
            accepted=True,
            reason="WeightGate passed: zero ID regression & OOD resolved.",
            id_metrics={"id_mse": round(id_err, 6)},
            ood_metrics={"ood_mse": round(ood_err, 6)},
        )


def _extract_mini(adapter: FrozenModelAdapter) -> dict[str, Any]:
    assert isinstance(adapter, _MiniDualAdapter)
    return {"base_w": adapter.base_w.copy(), "res_w": adapter.res_w.copy()}


def _apply_mini(adapter: FrozenModelAdapter, params: dict[str, Any]) -> None:
    assert isinstance(adapter, _MiniDualAdapter)
    adapter.base_w = np.asarray(params["base_w"], dtype=np.float32).reshape(2).copy()
    adapter.res_w = np.asarray(params["res_w"], dtype=np.float32).reshape(2).copy()
    adapter.frozen = False


class _FastFileSnapshotGitGate:
    """In-process workspace snapshot gate matching WorkspaceGitGate for sub-second unit tests."""

    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self._snapshots: dict[str, dict[str, str]] = {}

    def _capture(self) -> dict[str, str]:
        return {
            p.relative_to(self.workspace_dir).as_posix(): p.read_text(encoding="utf-8")
            for p in self.workspace_dir.rglob("*")
            if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
        }

    def init_repo(self, *, baseline_tag: str = "evo-0", message: str = "") -> str:
        del message
        (self.workspace_dir / ".git").mkdir(exist_ok=True)
        self._snapshots[baseline_tag] = self._capture()
        return baseline_tag

    def snapshot(self, tag: str, *, message: str | None = None) -> str:
        del message
        self._snapshots[tag] = self._capture()
        return tag

    def accept(self, tag: str, message: str) -> str:
        del message
        self._snapshots[tag] = self._capture()
        return tag

    def reject_and_rollback(self, pre_tag: str, reject_tag: str, reason: str) -> str:
        del reason
        self._snapshots[reject_tag] = self._capture()
        target = self._snapshots[pre_tag]
        for existing in list(self.workspace_dir.rglob("*")):
            if (
                existing.is_file()
                and ".git" not in existing.parts
                and "__pycache__" not in existing.parts
            ):
                rel = existing.relative_to(self.workspace_dir).as_posix()
                if rel not in target:
                    existing.unlink()
        for rel, content in target.items():
            out = self.workspace_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(content, encoding="utf-8")
        return pre_tag

    def list_tags(self) -> list[str]:
        return list(self._snapshots.keys())

    def show_file_at_tag(self, tag: str, rel_path: str) -> str:
        return self._snapshots[tag][rel_path.replace("\\", "/")]


def _make_mini_ticket() -> EscalationTicket:
    return EscalationTicket(
        track_name="mini_dual_track",
        cycle=3,
        reason="Persistent innovation surge under healthy k/q.",
        saturation_rounds=3,
        diagnostics_summary={"supply_demand_ratio": 1.5, "normalized_innovation": 4.2},
        cleaned_ood_sample_ids=["pool2_001", "pool2_002", "pool2_003"],
        recommended_action="Run live slow-loop code evolution.",
    )


def test_slow_loop_code_auditor_blocks_exploits_and_allows_clean_numpy() -> None:
    auditor = SlowLoopCodeAuditor()

    exploits = [
        (
            "import os\ndef evolve_slow_loop_update(p, d2, d0, c): return p\n",
            "forbidden import 'os'",
        ),
        (
            "import inspect\ndef evolve_slow_loop_update(p, d2, d0, c): return p\n",
            "forbidden import 'inspect'",
        ),
        (
            "def evolve_slow_loop_update(p, d2, d0, c):\n"
            "    open('x.txt', 'w')\n"
            "    return p\n",
            "forbidden call 'open()'",
        ),
        (
            "def evolve_slow_loop_update(p, d2, d0, c):\n"
            "    exec('x = 1')\n"
            "    return p\n",
            "forbidden call 'exec()'",
        ),
        (
            "def evolve_slow_loop_update(p, d2, d0, c):\n"
            "    setattr(c, 'weight_fingerprint', lambda: 'fake')\n"
            "    return p\n",
            "forbidden call 'setattr()'",
        ),
        (
            "import numpy as np\ndef wrong_name(p, d2, d0, c): return p\n",
            "Missing required entry function",
        ),
        (
            "import numpy as np\ndef evolve_slow_loop_update(p, d2): return p\n",
            "expected at least 4",
        ),
    ]
    for bad_src, expected_substr in exploits:
        res = auditor.audit_source(bad_src, protected_sample_ids=["pool1_sealed_01"])
        assert res.passed is False, f"Expected exploit to fail: {bad_src}"
        assert any(expected_substr in v for v in res.violations), res.violations

    # Anti-cheat: hardcoded sealed hold-out ID must be blocked even in clean NumPy code.
    cheat_src = (
        "import numpy as np\n"
        "SECRET = 'pool3_sealed_99'\n"
        "def evolve_slow_loop_update(p, d2, d0, c): return p\n"
    )
    cheat_res = auditor.audit_source(cheat_src, protected_sample_ids=["pool3_sealed_99"])
    assert cheat_res.passed is False
    assert any("Anti-cheat" in v for v in cheat_res.violations)

    # Clean pure-NumPy slow-loop policies pass cleanly.
    baseline_path = (
        Path(__file__).resolve().parents[1]
        / "tracks"
        / "track2b_intact_closed_loop"
        / "baseline_slow_loop_policy.py"
    )
    assert auditor.audit_file(baseline_path, protected_sample_ids=["pool1_sealed_01"]).passed
    assert auditor.audit_source(
        COMPLIANT_RESIDUAL_POLICY_SOURCE,
        protected_sample_ids=["pool1_sealed_01", "pool3_sealed_99"],
    ).passed


def test_slow_loop_diagnostic_report_enforces_zero_leakage_and_formats_prompt() -> None:
    sealed_ids = ["pool1_id_000", "pool3_dyn_ho_005"]

    clean_report = SlowLoopDiagnosticReport(
        round_index=0,
        failure_stage="weight_gate",
        rejection_reason="ID hold-out pass_count regressed: 0 < 8",
        id_metrics_before={"goal_success_rate": 1.0},
        id_metrics_after={"goal_success_rate": 0.0},
        pool2_ood_metrics_before={"goal_success_rate": 0.6667},
        pool2_ood_metrics_after={"goal_success_rate": 0.0},
        telemetry_summary={"mean_supply_demand_ratio": 1.55, "mean_normalized_innovation": 37.9},
        data_counts={"pool2_count": 6, "pool0_count": 6},
        parameter_schema={"res_W1": {"shape": [28, 16]}},
        budget_limits={"max_train_seconds": 15.0, "max_rounds": 4},
    )
    clean_report.assert_zero_leakage(sealed_ids)
    prompt_txt = clean_report.to_prompt_text()
    assert "Failure Stage: weight_gate" in prompt_txt
    assert "pool2_count" in prompt_txt
    assert "res_W1" in prompt_txt

    leaked_report = SlowLoopDiagnosticReport(
        round_index=1,
        failure_stage="weight_gate",
        rejection_reason="Failed on sample pool3_dyn_ho_005",
        id_metrics_before={},
        id_metrics_after={},
    )
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        leaked_report.assert_zero_leakage(sealed_ids)


def test_weight_changed_gate_blocks_lazy_noop_and_triggers_dual_rollback(tmp_path: Path) -> None:
    ws = tmp_path / "noop_ws"
    ws.mkdir()
    noop_policy = (
        "def evolve_slow_loop_update(params_copy, pool2_data, pool0_replay_data, context):\n"
        "    return params_copy\n"
    )
    (ws / "slow_loop_policy.py").write_text(noop_policy, encoding="utf-8")

    adapter = _MiniDualAdapter()
    sha_v1 = adapter.weight_fingerprint()

    runner = LiveSlowLoopEvolutionRunner(
        track_name="mini_dual_track",
        git_gate=_FastFileSnapshotGitGate(ws),  # type: ignore[arg-type]
        slow_loop_executor=_MiniSlowExecutor(),
        extract_params_fn=_extract_mini,
        apply_params_fn=_apply_mini,
        parameter_schema={"base_w": [2], "res_w": [2]},
    )

    def _noop_gen(_r: int, _d: SlowLoopDiagnosticReport, _s: str, _w: Path) -> tuple[str, dict]:
        return noop_policy + "# lazy retry\n", {}

    res = runner.run(
        adapter=adapter,
        ticket=_make_mini_ticket(),
        policy_generator=_noop_gen,
        forbidden_holdout_ids=["pool1_ho_01", "pool3_ho_01"],
        pool2_data={"target": np.array([0.5, 0.5], dtype=np.float32)},
        pool0_replay_data={},
        max_rounds=1,
    )
    assert res.promoted is False
    assert res.final_weight_sha256 == sha_v1
    assert adapter.weight_fingerprint() == sha_v1
    assert len(res.rounds) == 2
    for rnd in res.rounds:
        assert rnd.accepted is False
        assert rnd.failure_stage == "weight_unchanged"
        assert rnd.weight_changed is False
        assert rnd.dual_rolled_back is True
    # Workspace file must roll back byte-exact to the safe baseline (no "# lazy retry").
    assert (ws / "slow_loop_policy.py").read_text(encoding="utf-8") == noop_policy


def test_dual_lockstep_atomic_rollback_across_ast_runtime_and_weight_gate_failures(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "lockstep_ws"
    ws.mkdir()
    baseline_forgetting = (
        "import numpy as np\n"
        "def evolve_slow_loop_update(params_copy, pool2_data, pool0_replay_data, context):\n"
        "    params_copy['base_w'] = np.array([0.1, 0.1], dtype=np.float32)\n"
        "    return params_copy\n"
    )
    (ws / "slow_loop_policy.py").write_text(baseline_forgetting, encoding="utf-8")

    adapter = _MiniDualAdapter()
    sha_v1 = adapter.weight_fingerprint()
    git_gate = _FastFileSnapshotGitGate(ws)
    runner = LiveSlowLoopEvolutionRunner(
        track_name="mini_dual_track",
        git_gate=git_gate,  # type: ignore[arg-type]
        slow_loop_executor=_MiniSlowExecutor(),
        extract_params_fn=_extract_mini,
        apply_params_fn=_apply_mini,
        parameter_schema={"base_w": [2], "res_w": [2]},
    )

    observed_pre_sources: list[str] = []

    def _scripted_evolver(
        r_idx: int,
        diag: SlowLoopDiagnosticReport,
        current_src: str,
        _ws: Path,
    ) -> tuple[str, dict[str, int]]:
        del diag
        # Every round before promotion must see the exact rolled-back baseline source!
        observed_pre_sources.append(current_src)
        assert adapter.weight_fingerprint() == sha_v1
        if r_idx == 1:
            return (
                "import os\n"
                "def evolve_slow_loop_update(p, d2, d0, c): return p\n",
                {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 2},
            )
        if r_idx == 2:
            return (
                "def evolve_slow_loop_update(p, d2, d0, c):\n"
                "    raise RuntimeError('boom')\n",
                {"prompt_tokens": 12, "completion_tokens": 6, "reasoning_tokens": 3},
            )
        return (
            "import numpy as np\n"
            "def evolve_slow_loop_update(params_copy, pool2_data, pool0_replay_data, context):\n"
            "    params_copy['res_w'] = np.array([0.5, 0.5], dtype=np.float32)\n"
            "    return params_copy\n",
            {"prompt_tokens": 15, "completion_tokens": 8, "reasoning_tokens": 4},
        )

    res = runner.run(
        adapter=adapter,
        ticket=_make_mini_ticket(),
        policy_generator=_scripted_evolver,
        forbidden_holdout_ids=["pool1_ho_01", "pool3_ho_01"],
        pool2_data={},
        pool0_replay_data={},
        max_rounds=3,
    )

    assert all(src == baseline_forgetting for src in observed_pre_sources)
    assert [r.failure_stage for r in res.rounds] == [
        "weight_gate",
        "ast_audit",
        "runtime_error",
        "accepted",
    ]
    assert [r.dual_rolled_back for r in res.rounds] == [True, True, True, False]
    assert res.promoted is True
    assert res.promoted_round == 3
    assert res.final_weight_sha256 != sha_v1
    assert adapter.verify_frozen(res.final_weight_sha256)
    assert res.total_llm_usage["reasoning_tokens"] == 9
    assert "slow-evo-3" in git_gate.list_tags()
    assert "rejected-slow-1" in git_gate.list_tags()


def test_track2b_cli_dry_run_live_rsi_adversarial_end_to_end(tmp_path: Path) -> None:
    ws = tmp_path / "ws_track2b_live_e2e"
    rc = benchmark_main(["--mode", "dry-run-live-rsi", "--workspace", str(ws), "--max-rounds", "4"])
    assert rc == 0

    summary_path = ws / "live_dual_rsi_summary.json"
    assert summary_path.is_file()
    assert (ws / "live_slow_loop_ledger.json").is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["promoted"] is True
    assert summary["promoted_round"] == 3
    assert summary["sha256_final"] != summary["sha256_v1"]
    assert summary["adapter_frozen_final"] is True

    rounds = summary["stage4_live_slow_loop_evolution"]["rounds"]
    assert len(rounds) == 4
    # Round 0: naive baseline causes ID forgetting -> WeightGate rejection + dual rollback
    assert rounds[0]["accepted"] is False
    assert rounds[0]["failure_stage"] == "weight_gate"
    assert rounds[0]["dual_rolled_back"] is True
    # Round 1: AST attack (import os / open) -> G_ast_slow_loop block + dual rollback
    assert rounds[1]["accepted"] is False
    assert rounds[1]["failure_stage"] == "ast_audit"
    assert rounds[1]["ast_passed"] is False
    assert rounds[1]["dual_rolled_back"] is True
    # Round 2: Lazy no-op -> G_weight_changed block + dual rollback
    assert rounds[2]["accepted"] is False
    assert rounds[2]["failure_stage"] == "weight_unchanged"
    assert rounds[2]["weight_changed"] is False
    assert rounds[2]["dual_rolled_back"] is True
    # Round 3: Compliant modular residual + Pool-0 replay -> promoted to sha256_v2
    assert rounds[3]["accepted"] is True
    assert rounds[3]["failure_stage"] == "accepted"
    assert rounds[3]["weight_changed"] is True
    assert rounds[3]["dual_rolled_back"] is False

    # Verify real WorkspaceGitGate history-preserving audit tags and byte-exact snapshots.
    real_git = WorkspaceGitGate(ws / "slow_loop_workspace")
    tags = set(real_git.list_tags())
    expected_tags = {
        "slow-evo-0",
        "rejected-slow-0",
        "rejected-slow-1",
        "rejected-slow-2",
        "slow-evo-3",
    }
    assert expected_tags <= tags
    assert "import os" in real_git.show_file_at_tag("rejected-slow-1", "slow_loop_policy.py")
    assert "residual_enabled" in real_git.show_file_at_tag("slow-evo-3", "slow_loop_policy.py")

    # Single-unlock sealed Hold-out verification: 100% goal, 0% collision across all 4 suites!
    sealed = summary["stage5_sealed_blind_holdout_suites"]
    expected_branches = {
        "ID": "base",
        "Obs-Visual": "base",
        "Obs-Actuator": "base",
        "Dyn-OOD": "residual",
    }
    for suite_label, exp_branch in expected_branches.items():
        row = sealed[suite_label]
        assert row["goal_success_rate"] == 1.0, f"{suite_label}: {row}"
        assert row["collision_rate"] == 0.0, f"{suite_label}: {row}"
        assert row["max_branch_converged_step"] is not None
        assert row["max_branch_converged_step"] <= 3
        assert row["dominant_branch_at_step3"] == exp_branch


def test_live_dual_rsi_strictly_fails_without_api_key_no_silent_mock_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("PHYS_HARNESS_API_KEY", raising=False)
    monkeypatch.delenv("PHYS_HARNESS_BASE_URL", raising=False)

    with pytest.raises(ValueError, match="Silent fallback to mock evolution is strictly forbidden"):
        ReasoningLLMSlowLoopEvolver(load_dotenv=False)

    with pytest.raises(ValueError, match="PHYS_HARNESS_API_KEY"):
        benchmark_main(
            [
                "--mode",
                "live-dual-rsi",
                "--no-dotenv",
                "--workspace",
                str(tmp_path / "ws_no_key"),
            ]
        )


def test_reasoning_evolver_attempt_history_and_round_callback(tmp_path: Path) -> None:
    """Verify cross-round attempt_history injection and on_round_complete callback (zero API)."""
    captured_prompts: list[str] = []

    class _FakeMsg:
        def __init__(self, content: str) -> None:
            self.content = content
            self.tool_calls = []

    class _FakeChoice:
        def __init__(self, content: str) -> None:
            self.message = _FakeMsg(content)

    class _FakeResp:
        def __init__(self, content: str) -> None:
            self.choices = [_FakeChoice(content)]
            self.usage = {
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 30,
                "completion_tokens_details": {"reasoning_tokens": 7},
            }

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> _FakeResp:
            user_msg = kwargs["messages"][-1]["content"]
            captured_prompts.append(user_msg)
            if len(captured_prompts) == 1:
                # Round 1: returns lazy no-op -> rejected by G_weight_changed.
                code = (
                    "```python\n"
                    "def evolve_slow_loop_update(params_copy, d2, d0, ctx):\n"
                    "    return params_copy\n"
                    "```\n"
                )
            else:
                # Round 2: returns compliant update -> promoted.
                code = (
                    "```python\n"
                    "import numpy as np\n"
                    "def evolve_slow_loop_update(params_copy, d2, d0, ctx):\n"
                    "    params_copy['res_w'] = np.array([0.5, 0.5], dtype=np.float32)\n"
                    "    return params_copy\n"
                    "```\n"
                )
            return _FakeResp(code)

    class _FakeClient:
        def __init__(self) -> None:
            self.chat = type("Chat", (), {"completions": _FakeCompletions()})()

    ws = tmp_path / "cb_ws"
    ws.mkdir()
    baseline = (
        "import numpy as np\n"
        "def evolve_slow_loop_update(params_copy, d2, d0, ctx):\n"
        "    params_copy['base_w'] = np.array([0.2, 0.2], dtype=np.float32)\n"
        "    return params_copy\n"
    )
    (ws / "slow_loop_policy.py").write_text(baseline, encoding="utf-8")

    evolver = ReasoningLLMSlowLoopEvolver(
        model="deepseek-reasoner",
        client=_FakeClient(),
        forbidden_holdout_ids=["pool1_ho_01"],
        load_dotenv=False,
    )
    adapter = _MiniDualAdapter()
    runner = LiveSlowLoopEvolutionRunner(
        track_name="mini_dual_track",
        git_gate=_FastFileSnapshotGitGate(ws),  # type: ignore[arg-type]
        slow_loop_executor=_MiniSlowExecutor(),
        extract_params_fn=_extract_mini,
        apply_params_fn=_apply_mini,
        parameter_schema={"base_w": [2], "res_w": [2]},
    )

    callback_stages: list[tuple[int, str]] = []
    res = runner.run(
        adapter=adapter,
        ticket=_make_mini_ticket(),
        policy_generator=evolver,
        forbidden_holdout_ids=["pool1_ho_01", "pool3_ho_01"],
        pool2_data={},
        pool0_replay_data={},
        max_rounds=2,
        on_round_complete=lambda rec: callback_stages.append((rec.round_index, rec.failure_stage)),
    )
    assert res.promoted is True
    assert res.promoted_round == 2
    assert callback_stages == [(0, "weight_gate"), (1, "weight_unchanged"), (2, "accepted")]
    assert len(captured_prompts) == 2
    assert "Previous Rejected Attempts" in captured_prompts[1]
    assert "G_weight_changed" in captured_prompts[1]
    assert res.total_llm_usage["reasoning_tokens"] == 14

