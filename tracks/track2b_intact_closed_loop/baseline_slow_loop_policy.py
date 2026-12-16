# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Round-0 baseline slow-loop policy for Track 2B Live Dual-RSI.

Deliberately implements a naive no-replay full-overwrite strategy strictly on
``pool2_data`` (ignoring ``pool0_replay_data`` and keeping ``residual_enabled=False``).
On Round 0 this provokes genuine closed-loop forgetting on sealed ``Pool 1`` ID
Hold-out, demonstrating that the host ``WeightGate`` catches ID regression and
triggers lock-step atomic rollback before code evolution begins.
"""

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


def _adam_update_mlp(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    x_data: np.ndarray,
    y_target: np.ndarray,
    u_max: float,
    lr: float = 0.09,
    steps: int = 110,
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
        t_out = np.tanh(h @ pw2 + pb2)
        pred = u_max * t_out
        d_raw = (2.0 * inv_n) * (pred - y64) * u_max * (1.0 - t_out ** 2)
        g_w2 = h.T @ d_raw
        g_b2 = np.sum(d_raw, axis=0)
        d_h = (d_raw @ pw2.T) * (1.0 - h ** 2)
        g_w1 = x64.T @ d_h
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
    """Naive Round-0 slow-loop policy: overwrites base weights strictly on Pool-2 OOD."""
    del pool0_replay_data
    x_ood = np.asarray(pool2_data["x"], dtype=np.float32)
    z_ood = np.asarray(pool2_data["z"], dtype=np.float32)
    u_base = np.asarray(pool2_data["u_base"], dtype=np.float32)
    u_exec = np.asarray(pool2_data["u_exec"], dtype=np.float32)
    z_next = np.asarray(pool2_data["z_next"], dtype=np.float32)
    u_max = float(context.get("u_max", 2.2))

    # Residual over current base forward prediction
    z_pred_base = (
        z_ood
        + z_ood @ params_copy["W_dyn_z"]
        + u_exec @ params_copy["W_dyn_a"]
        + params_copy["b_dyn"]
    )
    dw_z, dw_a, db_d = _fit_ridge_dynamics(z_ood, u_exec, z_next - z_pred_base, ridge=1e-3)

    # Naive destructive overwrite of base dynamics + base policy without replay!
    b_vel = params_copy["W_dyn_a"][:, 2:4].astype(np.float64)
    b_vel_inv = np.linalg.pinv(b_vel)
    pred_res_dz = (
        z_ood.astype(np.float64) @ dw_z.astype(np.float64)
        + u_base.astype(np.float64) @ dw_a.astype(np.float64)
        + db_d.astype(np.float64)
    )
    delta_u = (-pred_res_dz[:, 2:4] @ b_vel_inv).astype(np.float32)
    u_target = np.clip(u_base + delta_u, -u_max, u_max).astype(np.float32)

    params_copy["residual_enabled"] = False
    params_copy["W_dyn_z"] = (params_copy["W_dyn_z"] + dw_z).astype(np.float32)
    params_copy["W_dyn_a"] = (params_copy["W_dyn_a"] + dw_a).astype(np.float32)
    params_copy["b_dyn"] = (params_copy["b_dyn"] + db_d).astype(np.float32)

    w1, b1, w2, b2 = _adam_update_mlp(
        params_copy["W1"],
        params_copy["b1"],
        params_copy["W2"],
        params_copy["b2"],
        x_ood,
        u_target,
        u_max=u_max,
        lr=0.09,
        steps=110,
    )
    params_copy["W1"] = w1
    params_copy["b1"] = b1
    params_copy["W2"] = w2
    params_copy["b2"] = b2
    context["reported_train_steps"] = 110
    return params_copy
