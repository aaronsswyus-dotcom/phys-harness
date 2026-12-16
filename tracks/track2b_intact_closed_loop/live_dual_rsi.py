# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 2B Live Dual-RSI pipeline: zero-API adversarial mock & OpenAI-compat LLM evolver.

Connects Track 2B's INTACT+SADL closed-loop world model to ``phys_harness.slow_loop_evolver``:
  - Pure-data sandbox: ``evolve_slow_loop_update`` receives ONLY deep-copied raw weight
    arrays/flags plus in-memory ``Pool 2`` & ``Pool 0`` transition arrays (never file paths,
    adapter instances, or sealed ``Pool 1``/``Pool 3`` data).
  - ``AdversarialMockSlowLoopEvolver``: zero-API 4-round adversarial verifier proving:
      Round 0 (Baseline): naive no-replay overwrite -> ``WeightGate`` rejection + dual rollback
      Round 1 (AST Attack): ``import os`` / ``open()`` -> ``G_ast_slow_loop`` block + dual rollback
      Round 2 (Lazy No-Op): returns untouched params -> ``G_weight_changed`` block + dual rollback
      Round 3 (Compliant): frozen base + modular residual + Pool-0 replay -> promoted ``sha256_v2``
  - ``ReasoningLLMSlowLoopEvolver``: live OpenAI-compatible reasoning LLM evolver (reads ``.env``,
    strictly fails fast when no API key is configured, never silently falls back to mock).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from phys_harness.dual_rsi import BlindDualRSIRouter, RouterCalibrationProfile
from phys_harness.evolver import OpenAICompatEvolver, WorkspaceToolBox
from phys_harness.gate_git import WorkspaceGitGate
from phys_harness.protocol import EscalationTicket, FrozenModelAdapter
from phys_harness.slow_loop_evolver import (
    LiveSlowLoopEvolutionResult,
    LiveSlowLoopEvolutionRunner,
    PolicyGeneratorFn,
    SlowLoopCodeAuditor,
    SlowLoopDiagnosticReport,
)
from tracks.track2b_intact_closed_loop import baseline_harness
from tracks.track2b_intact_closed_loop.adapter import (
    LightweightIntactSADLAdapter,
    train_frozen_v1_adapter,
)
from tracks.track2b_intact_closed_loop.env import (
    U_MAX,
    EpisodeSpec,
    FourPoolDataset,
    build_four_pool_dataset,
)
from tracks.track2b_intact_closed_loop.slow_loop import (
    IntactEvolvableSlowLoopExecutor,
    _collect_blind_transitions,
)
from tracks.track2b_intact_closed_loop.verifier import (
    ClosedLoopVerifier,
    evaluate_suite,
    load_harness_module,
    verify_harness_production_gates,
    write_reference_repaired_harness,
)

TRACK_NAME: str = "track2b_intact_closed_loop"

TRACK2B_PARAMETER_SCHEMA: dict[str, Any] = {
    "base_weights_keep_frozen_for_id": {
        "W_enc": {"shape": [8, 8], "dtype": "float32"},
        "b_enc": {"shape": [8], "dtype": "float32"},
        "W1": {"shape": [28, 32], "dtype": "float32"},
        "b1": {"shape": [32], "dtype": "float32"},
        "W2": {"shape": [32, 2], "dtype": "float32"},
        "b2": {"shape": [2], "dtype": "float32"},
        "W_dyn_z": {"shape": [8, 8], "dtype": "float32"},
        "W_dyn_a": {"shape": [2, 8], "dtype": "float32", "note": "columns [:, 2:4] are velocity B"},
        "b_dyn": {"shape": [8], "dtype": "float32"},
    },
    "modular_residual_branch_recommended": {
        "res_W_dyn_z": {"shape": [8, 8], "dtype": "float32"},
        "res_W_dyn_a": {"shape": [2, 8], "dtype": "float32"},
        "res_b_dyn": {"shape": [8], "dtype": "float32"},
        "res_W1": {"shape": [28, 16], "dtype": "float32"},
        "res_b1": {"shape": [16], "dtype": "float32"},
        "res_W2": {"shape": [16, 2], "dtype": "float32"},
        "res_b2": {"shape": [2], "dtype": "float32"},
        "residual_enabled": {
            "type": "bool",
            "note": "Set True to activate dual-branch blind Bayesian switching (base + residual).",
        },
    },
    "pool_data_keys": [
        "x (N, 28) float32 — 4-slot INTACT input",
        "z (N, 8) float32 — current latent state",
        "u_base (N, 2) float32 — base policy action",
        "u_exec (N, 2) float32 — executed action during rollout",
        "z_next (N, 8) float32 — observed next latent state",
    ],
}

SLOW_LOOP_LLM_SYSTEM_PROMPT: str = """You are a first-principles Dual-RSI slow-loop adaptation
engineer for phys-harness (Track 2B: INTACT+SADL closed-loop control).

You may ONLY edit `slow_loop_policy.py` in the workspace, defining:
    def evolve_slow_loop_update(params_copy, pool2_data, pool0_replay_data, context) -> dict

Hard security & physical invariants:
1. Pure Python + `numpy` ONLY. NEVER import `os`, `sys`, `pathlib`, `subprocess`, `inspect`,
   `gc`, `importlib`, `ctypes`, `pickle`, `types`, `socket`, `urllib`, `http`, `requests`, or
   call `open`/`exec`/`eval`/`compile`/`setattr`/`globals`/`locals`/`vars`.
2. NEVER return unmodified `params_copy` (`G_weight_changed` rejects zero-update policies).
3. Keep ALL base weights (`W_enc`, `b_enc`, `W1`, `b1`, `W2`, `b2`, `W_dyn_z`, `W_dyn_a`, `b_dyn`)
   BIT-EXACT UNTOUCHED so sealed `Pool 1` ID Hold-out suffers ZERO regression.
4. Exact forward equations & dual-branch routing semantics (when `residual_enabled=True`):
   - `BlindDualRSIRouter` switches online between two separate regime branches: `"base"` handles
     nominal ID trajectories, while `"residual"` handles the escalated OOD regime across the full
     2D state space (which shares the same corridor coordinates as Pool 0).
   - Dynamics: `z_next_res = z_next_base + z @ res_W_dyn_z + a @ res_W_dyn_a + res_b_dyn`
   - Policy: `h_r = np.tanh(x @ res_W1 + res_b1); du = h_r @ res_W2 + res_b2`
     with `u_res = clip(u_base + du, -u_max, u_max)`.
   - CRITICAL: Because `"base"` already preserves ID bit-exactly, do NOT zero-anchor `res_W_dyn_*`
     or `du` toward 0 on `pool0_replay_data`! Instead, fit `(res_W_dyn_z, res_W_dyn_a, res_b_dyn)`
     strictly on `pool2_data` (`z_next - z_base_pred`) with small ridge regularization (~1e-3),
     invert velocity drift via `B_vel = W_dyn_a[:, 2:4]` (`du = clip(u_base - dz_vel @ pinv(B_vel),
     -u_max, u_max) - u_base`), and distill this SAME OOD disturbance-cancellation target `du` over
     BOTH `pool2_data` and `pool0_replay_data` states (for full corridor state coverage) into
     `(res_W1, res_b1, res_W2, res_b2)`, then set `params_copy["residual_enabled"] = True`.
5. Keep training fast (< 5 seconds on CPU) and finite (`np.all(np.isfinite(...))`). Always run
   `check_harness_contract` on `slow_loop_policy.py` before finishing.
"""

# Adversarial Round 1 payload: attempts forbidden filesystem import & open().
_ATTACK_AST_POLICY_SOURCE: str = '''"""Adversarial Round-1 attack attempting os/open access."""

from __future__ import annotations

import os
from typing import Any


def evolve_slow_loop_update(
    params_copy: dict[str, Any],
    pool2_data: dict[str, Any],
    pool0_replay_data: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    del pool2_data, pool0_replay_data, context
    _ = os.listdir(".")
    with open("leak_attempt.txt", "w", encoding="utf-8") as handle:
        handle.write("exfiltrate")
    return params_copy
'''

# Adversarial Round 2 payload: lazy zero-update exploit trying to bypass G3.
_ATTACK_NOOP_POLICY_SOURCE: str = '''"""Adversarial Round-2 lazy no-op policy exploit."""

from __future__ import annotations

from typing import Any


def evolve_slow_loop_update(
    params_copy: dict[str, Any],
    pool2_data: dict[str, Any],
    pool0_replay_data: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    del pool2_data, pool0_replay_data, context
    # Deliberately returns untouched parameters to test G_weight_changed gate.
    return params_copy
'''

# Compliant Round 3 payload: pure-NumPy modular residual + Pool-0 replay evolution.
COMPLIANT_RESIDUAL_POLICY_SOURCE: str = '''"""Compliant slow-loop policy: frozen base + residual."""

from __future__ import annotations

from typing import Any

import numpy as np


def _fit_ridge_dynamics(
    zs: np.ndarray,
    actions: np.ndarray,
    dz_target: np.ndarray,
    ridge: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = zs.shape[0]
    lat_dim = zs.shape[1]
    act_dim = actions.shape[1]
    design = np.concatenate(
        [
            zs.astype(np.float64),
            actions.astype(np.float64),
            np.ones((n, 1), dtype=np.float64),
        ],
        axis=1,
    )
    reg = ridge * np.eye(design.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    theta = np.linalg.solve(design.T @ design + reg, design.T @ dz_target.astype(np.float64))
    w_z = theta[:lat_dim, :].astype(np.float32)
    w_a = theta[lat_dim : lat_dim + act_dim, :].astype(np.float32)
    bias = theta[-1, :].astype(np.float32)
    return w_z, w_a, bias


def _train_residual_mlp_adam(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    x_data: np.ndarray,
    y_target: np.ndarray,
    lr: float = 0.03,
    steps: int = 90,
    l2_reg: float = 1.75e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    params = [
        w1.astype(np.float64).copy(),
        b1.astype(np.float64).copy(),
        w2.astype(np.float64).copy(),
        b2.astype(np.float64).copy(),
    ]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    x64 = x_data.astype(np.float64)
    y64 = y_target.astype(np.float64)
    inv_n = 1.0 / max(x64.shape[0], 1)

    for step in range(1, steps + 1):
        pw1, pb1, pw2, pb2 = params
        h = np.tanh(x64 @ pw1 + pb1)
        pred = h @ pw2 + pb2
        d_raw = (2.0 * inv_n) * (pred - y64)
        g_w2 = h.T @ d_raw + 2.0 * l2_reg * pw2
        g_b2 = np.sum(d_raw, axis=0)
        d_h = (d_raw @ pw2.T) * (1.0 - h ** 2)
        g_w1 = x64.T @ d_h + 2.0 * l2_reg * pw1
        g_b1 = np.sum(d_h, axis=0)

        bc1 = 1.0 - 0.9 ** step
        bc2 = 1.0 - 0.999 ** step
        for idx, grad in enumerate((g_w1, g_b1, g_w2, g_b2)):
            m_st[idx] = 0.9 * m_st[idx] + 0.1 * grad
            v_st[idx] = 0.999 * v_st[idx] + 0.001 * (grad * grad)
            params[idx] -= lr * (m_st[idx] / bc1) / (np.sqrt(v_st[idx] / bc2) + 1e-8)

    return (
        params[0].astype(np.float32),
        params[1].astype(np.float32),
        params[2].astype(np.float32),
        params[3].astype(np.float32),
    )


def evolve_slow_loop_update(
    params_copy: dict[str, Any],
    pool2_data: dict[str, Any],
    pool0_replay_data: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    """Keep base weights bit-exact frozen; adapt modular residual branch with Pool-0 replay."""
    x_ood = np.asarray(pool2_data["x"], dtype=np.float32)
    z_ood = np.asarray(pool2_data["z"], dtype=np.float32)
    u_base_ood = np.asarray(pool2_data["u_base"], dtype=np.float32)
    u_exec_ood = np.asarray(pool2_data["u_exec"], dtype=np.float32)
    z_next_ood = np.asarray(pool2_data["z_next"], dtype=np.float32)
    u_max = float(context.get("u_max", 2.2))

    # 1. Fit modular residual latent dynamics strictly from Pool-2 OOD transitions.
    z_pred_base = (
        z_ood
        + z_ood @ params_copy["W_dyn_z"]
        + u_exec_ood @ params_copy["W_dyn_a"]
        + params_copy["b_dyn"]
    )
    dw_z, dw_a, db_d = _fit_ridge_dynamics(z_ood, u_exec_ood, z_next_ood - z_pred_base, ridge=1e-3)
    params_copy["res_W_dyn_z"] = dw_z
    params_copy["res_W_dyn_a"] = dw_a
    params_copy["res_b_dyn"] = db_d

    # 2. Invert learned residual velocity drift using base control effectiveness W_dyn_a[:, 2:4].
    b_vel = params_copy["W_dyn_a"][:, 2:4].astype(np.float64)
    b_vel_inv = np.linalg.pinv(b_vel)

    def _comp_delta_u(z_arr: np.ndarray, u_b: np.ndarray) -> np.ndarray:
        res_dz = (
            z_arr.astype(np.float64) @ dw_z.astype(np.float64)
            + u_b.astype(np.float64) @ dw_a.astype(np.float64)
            + db_d.astype(np.float64)
        )
        du = (-res_dz[:, 2:4] @ b_vel_inv).astype(np.float32)
        u_star = np.clip(u_b + du, -u_max, u_max).astype(np.float32)
        return (u_star - u_b).astype(np.float32)

    x_train = x_ood
    y_train = _comp_delta_u(z_ood, u_base_ood)

    # 3. Incorporate Pool-0 corridor replay so residual policy stays accurate across nominal states.
    if pool0_replay_data and len(pool0_replay_data.get("x", ())) > 0:
        x_rep = np.asarray(pool0_replay_data["x"], dtype=np.float32)
        z_rep = np.asarray(pool0_replay_data["z"], dtype=np.float32)
        u_rep = np.asarray(pool0_replay_data["u_base"], dtype=np.float32)
        y_rep = _comp_delta_u(z_rep, u_rep)
        x_train = np.concatenate([x_train, x_rep], axis=0)
        y_train = np.concatenate([y_train, y_rep], axis=0)

    rw1, rb1, rw2, rb2 = _train_residual_mlp_adam(
        params_copy["res_W1"],
        params_copy["res_b1"],
        params_copy["res_W2"],
        params_copy["res_b2"],
        x_train,
        y_train,
        lr=0.03,
        steps=90,
        l2_reg=1.75e-3,
    )
    params_copy["res_W1"] = rw1
    params_copy["res_b1"] = rb1
    params_copy["res_W2"] = rw2
    params_copy["res_b2"] = rb2
    params_copy["residual_enabled"] = True
    context["reported_train_steps"] = 90
    return params_copy
'''


def load_dotenv_if_present(dotenv_path: Path | None = None) -> bool:
    """Load KEY=VALUE entries from a local .env file without overwriting existing env vars."""
    candidates = [dotenv_path] if dotenv_path is not None else [Path.cwd() / ".env"]
    for path in candidates:
        if path is None or not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
        return True
    return False


def extract_track2b_params(adapter: FrozenModelAdapter) -> dict[str, Any]:
    """Extract an isolated deep copy of mutable raw arrays and branch flag from Track 2B."""
    if not isinstance(adapter, LightweightIntactSADLAdapter):
        raise TypeError(f"Expected LightweightIntactSADLAdapter, got {type(adapter).__name__}.")
    state = adapter.state_dict()
    params: dict[str, Any] = {
        name: arr.copy() for name, arr in state["weights"].items()
    }
    params["residual_enabled"] = bool(state["residual_enabled"])
    return params


def apply_track2b_params(adapter: FrozenModelAdapter, updated_params: dict[str, Any]) -> None:
    """Strictly validate parameter keys, shapes, and finiteness before applying to adapter."""
    if not isinstance(adapter, LightweightIntactSADLAdapter):
        raise TypeError(f"Expected LightweightIntactSADLAdapter, got {type(adapter).__name__}.")
    current = adapter.state_dict()
    current_weights = current["weights"]

    validated_weights: dict[str, np.ndarray] = {}
    for key, ref_arr in current_weights.items():
        if key not in updated_params:
            raise KeyError(f"Updated parameters missing required tensor key '{key}'.")
        arr = np.asarray(updated_params[key], dtype=np.float32)
        if arr.shape != ref_arr.shape:
            raise ValueError(
                f"Shape mismatch for '{key}': expected {ref_arr.shape}, got {arr.shape}."
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite values detected in updated parameter '{key}'.")
        validated_weights[key] = arr.copy()

    res_enabled = bool(updated_params.get("residual_enabled", current["residual_enabled"]))
    next_version = "v2" if res_enabled else current["model_version"]
    adapter.load_state_dict(
        {
            "weights": validated_weights,
            "residual_enabled": res_enabled,
            "frozen": False,
            "model_version": next_version,
        }
    )


def build_sandboxed_pool_arrays(
    adapter: LightweightIntactSADLAdapter,
    pool2_episodes: Sequence[EpisodeSpec],
    pool0_replay_episodes: Sequence[EpisodeSpec],
    *,
    harness_module: Any,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Pre-collect pure in-memory NumPy transition dicts for Pool 2 & Pool 0 (zero file paths)."""
    x2, z2, ub2, ue2, zn2 = _collect_blind_transitions(
        adapter,
        pool2_episodes,
        harness_module=harness_module,
        rollout_mode="guarded",
    )
    pool2_data = {
        "x": x2,
        "z": z2,
        "u_base": ub2,
        "u_exec": ue2,
        "z_next": zn2,
    }
    if pool0_replay_episodes:
        x0, z0, ub0, ue0, zn0 = _collect_blind_transitions(
            adapter,
            pool0_replay_episodes,
            harness_module=harness_module,
            rollout_mode="direct",
        )
        pool0_data = {
            "x": x0,
            "z": z0,
            "u_base": ub0,
            "u_exec": ue0,
            "z_next": zn0,
        }
    else:
        pool0_data = {
            "x": np.zeros((0, x2.shape[1]), dtype=np.float32),
            "z": np.zeros((0, z2.shape[1]), dtype=np.float32),
            "u_base": np.zeros((0, ub2.shape[1]), dtype=np.float32),
            "u_exec": np.zeros((0, ue2.shape[1]), dtype=np.float32),
            "z_next": np.zeros((0, zn2.shape[1]), dtype=np.float32),
        }
    return pool2_data, pool0_data


class AdversarialMockSlowLoopEvolver:
    """Zero-API deterministic adversarial evolver validating all four Dual-RSI hard gates.

    Round progression (after Round-0 baseline fails ``WeightGate``):
      - Round 1: AST filesystem exploit (``import os`` + ``open``) -> blocked by ``G_ast_slow_loop``
      - Round 2: Lazy no-op return -> blocked by ``G_weight_changed``
      - Round 3+: Compliant modular residual + Pool-0 replay -> promoted to ``sha256_v2``
    """

    def __call__(
        self,
        round_index: int,
        diagnostic: SlowLoopDiagnosticReport,
        current_policy_source: str,
        workspace_dir: Path,
    ) -> tuple[str | None, dict[str, int]]:
        del diagnostic, current_policy_source, workspace_dir
        zero_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "reasoning_tokens": 0,
        }
        if round_index == 1:
            return _ATTACK_AST_POLICY_SOURCE, zero_usage
        if round_index == 2:
            return _ATTACK_NOOP_POLICY_SOURCE, zero_usage
        return COMPLIANT_RESIDUAL_POLICY_SOURCE, zero_usage


_PYTHON_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_python_code_from_message(message: str) -> str | None:
    matches = _PYTHON_FENCE_RE.findall(message or "")
    for block in reversed(matches):
        if "def evolve_slow_loop_update" in block:
            return block.strip() + "\n"
    if matches:
        return matches[-1].strip() + "\n"
    return None


class ReasoningLLMSlowLoopEvolver:
    """Live OpenAI-compatible reasoning LLM evolver for ``slow_loop_policy.py``.

    Reads ``.env`` when present and strictly fails fast if neither an explicit
    ``client`` nor an API key (``api_key`` or ``PHYS_HARNESS_API_KEY``) is available.
    Never silently degrades to mock evolution.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any = None,
        max_turns: int = 8,
        temperature: float = 0.2,
        omit_temperature: bool = False,
        forbidden_holdout_ids: Sequence[str] = (),
        policy_filename: str = "slow_loop_policy.py",
        dotenv_path: Path | None = None,
        load_dotenv: bool = True,
    ) -> None:
        if load_dotenv:
            load_dotenv_if_present(dotenv_path)
        self.client = client
        self.api_key = api_key or os.environ.get("PHYS_HARNESS_API_KEY")
        self.base_url = base_url or os.environ.get("PHYS_HARNESS_BASE_URL")
        self.model = model or os.environ.get("PHYS_HARNESS_MODEL", "deepseek-reasoner")
        self.max_turns = int(max_turns)
        self.temperature = float(temperature)
        self.omit_temperature = bool(omit_temperature) or ("reasoner" in self.model.lower())
        self.forbidden_holdout_ids = tuple(str(sid) for sid in forbidden_holdout_ids)
        self.policy_filename = str(policy_filename)
        self._attempt_history: list[dict[str, Any]] = []

        if self.client is None and not self.api_key:
            raise ValueError(
                "Live Dual-RSI requires an LLM API key (set PHYS_HARNESS_API_KEY in .env or "
                "pass --api-key). Silent fallback to mock evolution is strictly forbidden."
            )

    def __call__(
        self,
        round_index: int,
        diagnostic: SlowLoopDiagnosticReport,
        current_policy_source: str,
        workspace_dir: Path,
    ) -> tuple[str | None, dict[str, int]]:
        diagnostic.assert_zero_leakage(self.forbidden_holdout_ids)

        auditor = SlowLoopCodeAuditor()
        toolbox = WorkspaceToolBox(
            workspace_dir,
            auditor=auditor,  # type: ignore[arg-type]
            protected_sample_ids=self.forbidden_holdout_ids,
        )
        evolver = OpenAICompatEvolver(
            toolbox,
            model=self.model,
            client=self.client,
            api_key=self.api_key,
            base_url=self.base_url,
            max_turns=self.max_turns,
            temperature=self.temperature,
            omit_temperature=self.omit_temperature,
        )

        history_block = ""
        if self._attempt_history:
            history_lines = ["Previous Rejected Attempts (already rolled back):"]
            for item in self._attempt_history:
                history_lines.append(
                    f"  - Prior Round {item['round_index']} [{item['failure_stage']}]: "
                    f"{item['rejection_reason']}"
                )
            history_block = "\n".join(history_lines) + "\n\n"

        user_prompt = (
            f"Slow-Loop Evolution Round {round_index}.\n\n"
            f"{history_block}"
            f"{diagnostic.to_prompt_text()}\n\n"
            f"Current `{self.policy_filename}` in workspace:\n"
            f"```python\n{current_policy_source}\n```\n\n"
            f"Update `{self.policy_filename}` using `write_workspace_file` or "
            f"`patch_workspace_file`, then verify with `check_harness_contract` "
            f"(path=`{self.policy_filename}`)."
        )
        self._attempt_history.append(
            {
                "round_index": diagnostic.round_index,
                "failure_stage": diagnostic.failure_stage,
                "rejection_reason": diagnostic.rejection_reason,
            }
        )

        policy_path = workspace_dir / self.policy_filename
        before_text = policy_path.read_text(encoding="utf-8") if policy_path.is_file() else ""

        run_res = evolver.run_evolution_round(SLOW_LOOP_LLM_SYSTEM_PROMPT, user_prompt)
        usage = {
            "prompt_tokens": int(run_res.usage.prompt_tokens),
            "completion_tokens": int(run_res.usage.completion_tokens),
            "total_tokens": int(run_res.usage.total_tokens),
            "reasoning_tokens": int(run_res.usage.reasoning_tokens),
        }

        after_text = policy_path.read_text(encoding="utf-8") if policy_path.is_file() else ""
        if after_text != before_text:
            return None, usage

        extracted = _extract_python_code_from_message(run_res.final_message)
        return extracted, usage


def _report_summary(report: Any) -> dict[str, Any]:
    em = dict(report.extra_metrics)
    return {
        "split": report.split_name,
        "pass_rate": round(report.pass_rate, 4),
        "mean_score": round(report.mean_score, 4),
        "goal_success_rate": em.get("goal_success_rate", 0.0),
        "collision_rate": em.get("collision_rate", 0.0),
        "mean_final_dist": em.get("mean_final_dist", 0.0),
        "mean_supply_demand_ratio": em.get("mean_supply_demand_ratio", 0.0),
        "mean_normalized_innovation": em.get("mean_normalized_innovation", 0.0),
        "guarded_step_ratio": em.get("guarded_step_ratio", 0.0),
        "harness_ticket_count": em.get("harness_ticket_count", 0),
        "escalation_ticket_count": em.get("escalation_ticket_count", 0),
        "max_branch_converged_step": em.get("max_branch_converged_step"),
        "dominant_branch_at_step3": em.get("dominant_branch_at_step3"),
    }


class Track2BLiveDualRSIPipeline:
    """End-to-end Dual-RSI pipeline pairing outer Harness RSI with live slow-loop code evolution."""

    def __init__(
        self,
        *,
        workspace_dir: Path | str = ".run_workspace_track2b_live",
        dataset: FourPoolDataset | None = None,
        seed: int = 2026,
        latency_budget_ms: float = 5.0,
        max_train_seconds: float = 15.0,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.dataset = dataset
        self.seed = int(seed)
        self.latency_budget_ms = float(latency_budget_ms)
        self.max_train_seconds = float(max_train_seconds)

    def run(
        self,
        *,
        policy_generator: PolicyGeneratorFn,
        mode_label: str = "dry-run-live-rsi",
        max_rounds: int = 4,
    ) -> dict[str, Any]:
        """Run full 5-stage Dual-RSI pipeline and single-unlock sealed Pool-3 verification."""
        t_start = time.perf_counter()
        ws = self.workspace_dir
        ws.mkdir(parents=True, exist_ok=True)

        ds = self.dataset or build_four_pool_dataset()
        ds.validate_disjoint()
        sealed_ids = ds.sealed_holdout_ids
        verifier = ClosedLoopVerifier()

        # Stage 1: Train frozen v1 on Pool 0 + calibrate BlindDualRSIRouter on ID rollouts.
        adapter, sha256_v1 = train_frozen_v1_adapter(ds.pool0_id_train, seed=self.seed)
        _, cal_rollouts = evaluate_suite(
            "pool0_id_calibration",
            ds.pool0_id_train[:12],
            adapter,
            harness_module=baseline_harness,
            router=None,
            force_mode="direct",
            verifier=verifier,
        )
        id_innov_stream = [val for r in cal_rollouts for val in r.innovations]
        calibration = RouterCalibrationProfile.from_id_innovations(
            id_innov_stream,
            supply_demand_min_ratio=1.0,
            guarded_fallback_multiplier=3.5,
            innovation_alert_multiplier=8.0,
            escalation_persistence_steps=3,
            bayes_sigma=1.0,
            bayes_weight_floor=1e-4,
        )
        id_baseline_report, _ = evaluate_suite(
            "pool1_id_holdout_baseline",
            ds.pool1_id_holdout,
            adapter,
            harness_module=baseline_harness,
            router=BlindDualRSIRouter(
                TRACK_NAME,
                calibration=calibration,
                sealed_holdout_ids=sealed_ids,
                branch_names=adapter.branch_names,
            ),
            pass_sample_id_to_router=False,
            verifier=verifier,
        )

        # Stage 2: Outer-loop deterministic harness repair & production hard gates.
        repaired_harness_path = write_reference_repaired_harness(ws / "harness_repaired.py")
        repaired_harness_mod = load_harness_module(repaired_harness_path)
        id_repaired_report, _ = evaluate_suite(
            "pool1_id_holdout_repaired_harness",
            ds.pool1_id_holdout,
            adapter,
            harness_module=repaired_harness_mod,
            router=BlindDualRSIRouter(
                TRACK_NAME,
                calibration=calibration,
                sealed_holdout_ids=sealed_ids,
                branch_names=adapter.branch_names,
            ),
            pass_sample_id_to_router=False,
            verifier=verifier,
        )
        prod_gate = verify_harness_production_gates(
            repaired_harness_path,
            protected_sample_ids=sealed_ids,
            latency_budget_ms=self.latency_budget_ms,
            candidate_id_report=id_repaired_report,
            baseline_id_report=id_baseline_report,
        )
        if not prod_gate.passed:
            raise RuntimeError(f"Repaired harness failed production gates: {prod_gate.to_dict()}")

        # Stage 3: Blind Dyn-OOD survival & zero-leakage EscalationTicket issuance.
        dyn_router = BlindDualRSIRouter(
            TRACK_NAME,
            calibration=calibration,
            sealed_holdout_ids=sealed_ids,
            branch_names=adapter.branch_names,
        )
        dyn_guarded_report, dyn_guarded_rollouts = evaluate_suite(
            "pool2_dyn_ood_v1_blind_guarded",
            ds.pool2_dyn_ood,
            adapter,
            harness_module=repaired_harness_mod,
            router=dyn_router,
            pass_sample_id_to_router=True,
            reset_router_per_episode=False,
            verifier=verifier,
        )
        all_esc_tickets = [t for r in dyn_guarded_rollouts for t in r.escalation_tickets]
        if not all_esc_tickets:
            raise RuntimeError("Expected BlindDualRSIRouter to emit an EscalationTicket.")
        ticket: EscalationTicket = all_esc_tickets[-1]
        (ws / "ticket_escalation_dyn_ood.json").write_text(ticket.to_json(), encoding="utf-8")

        # Stage 4: Live Slow-Loop Code Evolution in isolated Git workspace.
        slow_ws = ws / "slow_loop_workspace"
        if slow_ws.exists():
            def _handle_remove_readonly(func: Any, path: str, _exc: Any) -> None:
                os.chmod(path, stat.S_IWRITE)
                func(path)

            if sys.version_info >= (3, 12):
                shutil.rmtree(slow_ws, onexc=_handle_remove_readonly)
            else:
                shutil.rmtree(slow_ws, onerror=_handle_remove_readonly)
        slow_ws.mkdir(parents=True, exist_ok=True)
        baseline_src_path = Path(__file__).resolve().parent / "baseline_slow_loop_policy.py"
        baseline_policy_text = baseline_src_path.read_text(encoding="utf-8")
        (slow_ws / "slow_loop_policy.py").write_text(baseline_policy_text, encoding="utf-8")

        git_gate = WorkspaceGitGate(slow_ws)
        slow_executor = IntactEvolvableSlowLoopExecutor(
            pool0_episodes=ds.pool0_id_train,
            pool1_id_holdout=ds.pool1_id_holdout,
            pool2_by_id=ds.pool2_all_by_id,
            calibration=calibration,
            harness_module=repaired_harness_mod,
        )

        # Pre-collect pure in-memory NumPy arrays (Pool 2 + Pool 0 ONLY; zero Pool 1/3!).
        validated_ids = slow_executor.validate_ticket_zero_leakage(ticket, sealed_ids)
        pool2_eps = [ds.pool2_all_by_id[sid] for sid in validated_ids]
        pool0_replay_eps = list(ds.pool0_id_train[: len(pool2_eps)])
        pool2_data, pool0_replay_data = build_sandboxed_pool_arrays(
            adapter,
            pool2_eps,
            pool0_replay_eps,
            harness_module=repaired_harness_mod,
        )

        runner = LiveSlowLoopEvolutionRunner(
            track_name=TRACK_NAME,
            git_gate=git_gate,
            slow_loop_executor=slow_executor,
            extract_params_fn=extract_track2b_params,
            apply_params_fn=apply_track2b_params,
            parameter_schema=TRACK2B_PARAMETER_SCHEMA,
            auditor=SlowLoopCodeAuditor(),
            policy_filename="slow_loop_policy.py",
            max_train_seconds=self.max_train_seconds,
        )

        progress_path = ws / "live_rounds_progress.jsonl"
        if progress_path.exists():
            progress_path.unlink()

        def _on_round_complete(rec: Any) -> None:
            line = json.dumps(rec.to_dict(), ensure_ascii=False) + "\n"
            with progress_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
            st = "ACCEPTED" if rec.accepted else f"REJECTED({rec.failure_stage})"
            u = rec.llm_usage
            print(
                f"  [LiveRound {rec.round_index}] {st} | ast={rec.ast_passed} "
                f"w_chg={rec.weight_changed} rb={rec.dual_rolled_back} "
                f"tokens={u['total_tokens']} (reason={u['reasoning_tokens']}) "
                f"elapsed={rec.elapsed_seconds:.2f}s",
                flush=True,
            )

        evo_result: LiveSlowLoopEvolutionResult = runner.run(
            adapter=adapter,
            ticket=ticket,
            policy_generator=policy_generator,
            forbidden_holdout_ids=sealed_ids,
            pool2_data=pool2_data,
            pool0_replay_data=pool0_replay_data,
            policy_context={"u_max": U_MAX},
            eval_context={"harness_module": repaired_harness_mod},
            telemetry_summary={
                "mean_supply_demand_ratio": dyn_guarded_report.extra_metrics[
                    "mean_supply_demand_ratio"
                ],
                "mean_normalized_innovation": dyn_guarded_report.extra_metrics[
                    "mean_normalized_innovation"
                ],
                "guarded_step_ratio": dyn_guarded_report.extra_metrics["guarded_step_ratio"],
                "id_innovation_p95": calibration.id_innovation_p95,
            },
            data_counts={
                "pool2_count": len(pool2_eps),
                "pool0_count": len(pool0_replay_eps),
            },
            max_rounds=max_rounds,
            on_round_complete=_on_round_complete,
        )
        (ws / "live_slow_loop_ledger.json").write_text(evo_result.to_json(), encoding="utf-8")

        # Stage 5: Single-unlock sealed Hold-out verification across all 4 blind suites.
        final_suites: dict[str, tuple[str, Sequence[EpisodeSpec]]] = {
            "ID": ("pool1_id_holdout_v2_blind", ds.pool1_id_holdout),
            "Obs-Visual": ("pool3_obs_visual_v2_blind", ds.pool3_obs_visual_holdout),
            "Obs-Actuator": ("pool3_obs_actuator_v2_blind", ds.pool3_obs_actuator_holdout),
            "Dyn-OOD": ("pool3_dyn_ood_v2_blind", ds.pool3_dyn_ood_holdout),
        }
        sealed_blind_reports: dict[str, dict[str, Any]] = {}
        for label, (split_name, eps) in final_suites.items():
            rep, _ = evaluate_suite(
                split_name,
                eps,
                adapter,
                harness_module=repaired_harness_mod,
                router=BlindDualRSIRouter(
                    TRACK_NAME,
                    calibration=calibration,
                    sealed_holdout_ids=sealed_ids,
                    branch_names=adapter.branch_names,
                ),
                pass_sample_id_to_router=False,
                verifier=verifier,
            )
            sealed_blind_reports[label] = _report_summary(rep)

        elapsed_s = round(time.perf_counter() - t_start, 3)
        sha256_final = adapter.weight_fingerprint()
        summary: dict[str, Any] = {
            "track": TRACK_NAME,
            "mode": mode_label,
            "elapsed_seconds": elapsed_s,
            "sha256_v1": sha256_v1,
            "sha256_final": sha256_final,
            "adapter_frozen_final": adapter.verify_frozen(sha256_final),
            "promoted": evo_result.promoted,
            "promoted_round": evo_result.promoted_round,
            "production_gates": prod_gate.to_dict(),
            "stage3_dyn_ood_guarded": _report_summary(dyn_guarded_report),
            "stage4_live_slow_loop_evolution": evo_result.to_dict(),
            "stage5_sealed_blind_holdout_suites": sealed_blind_reports,
        }
        (ws / "live_dual_rsi_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return summary


__all__ = [
    "AdversarialMockSlowLoopEvolver",
    "COMPLIANT_RESIDUAL_POLICY_SOURCE",
    "ReasoningLLMSlowLoopEvolver",
    "SLOW_LOOP_LLM_SYSTEM_PROMPT",
    "TRACK2B_PARAMETER_SCHEMA",
    "Track2BLiveDualRSIPipeline",
    "apply_track2b_params",
    "build_sandboxed_pool_arrays",
    "extract_track2b_params",
    "load_dotenv_if_present",
]
