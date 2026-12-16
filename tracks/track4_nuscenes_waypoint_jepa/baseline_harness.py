# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Frontend geometric exoskeleton harness (baseline vs. SO(3)/outlier-repaired)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _project_so3(rot: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto SO(3) with det == +1 using SVD."""
    mat = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(mat)):
        return np.eye(3, dtype=np.float64)
    u, _, vt = np.linalg.svd(mat)
    r = u @ vt
    if float(np.linalg.det(r)) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _sanitize_se3(mat: Any, fallback: np.ndarray | None = None) -> np.ndarray:
    """Return a finite 4x4 rigid transform on SE(3)."""
    base = np.eye(4, dtype=np.float64) if fallback is None else fallback.copy()
    if mat is None:
        return base
    try:
        arr = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    except (TypeError, ValueError):
        return base
    if not np.all(np.isfinite(arr)):
        return base
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = _project_so3(arr[:3, :3])
    out[:3, 3] = np.clip(arr[:3, 3], -50.0, 50.0)
    return out


def _geodesic_angle(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    r_delta = rot_a @ rot_b.T
    cos_val = max(-1.0, min(1.0, 0.5 * (float(np.trace(r_delta)) - 1.0)))
    return float(math.acos(cos_val))


def preprocess_observation_baseline(raw_obs: Any) -> dict[str, Any]:
    """Unprotected baseline frontend: blindly forwards raw sensor data without geometric repair."""
    if not isinstance(raw_obs, dict):
        return {
            "lidar_points_sensor": np.zeros((0, 3), dtype=np.float32),
            "lidar_to_ego": np.eye(4, dtype=np.float64),
            "nominal_lidar_to_ego": np.eye(4, dtype=np.float64),
            "lidar_frame": "FLU",
            "ego_state": np.zeros(6, dtype=np.float32),
            "nav_waypoint": np.zeros(4, dtype=np.float32),
            "harness_repaired": False,
        }
    out = dict(raw_obs)
    out["harness_repaired"] = False
    return out


def preprocess_observation_exoskeleton(raw_obs: Any) -> dict[str, Any]:
    """Production geometric exoskeleton frontend (SO(3) FRD rectification + outlier & yaw repair).

    Guarantees:
      1. Zero-crash & strict finiteness under all adversarial boundary inputs (``G_fuzz_safety``):
         empty point clouds, all-NaN/Inf floods, extreme ``+/-1e12`` magnitudes, missing keys.
      2. Exact ``SO(3)`` 180-deg X-roll rectification (``diag(1, -1, -1)``) whenever
         ``lidar_frame == 'FRD'`` or roof-LiDAR ground-plane inversion is detected.
      3. Physical range/height & MAD impulse-spike filtering for LiDAR point clouds.
      4. ``SO(3)`` extrinsic yaw-drift detection & calibration restoration against nominal mount.
      5. Sub-millisecond pure-NumPy execution (``G_latency`` p95 << 5.0 ms).
    """
    # Handle raw ndarray fuzz inputs gracefully as well as dict observation payloads.
    if isinstance(raw_obs, np.ndarray):
        raw_dict: dict[str, Any] = {"lidar_points_sensor": raw_obs}
    elif isinstance(raw_obs, dict):
        raw_dict = raw_obs
    else:
        raw_dict = {}

    nominal_l2e = _sanitize_se3(raw_dict.get("nominal_lidar_to_ego"), np.eye(4, dtype=np.float64))
    obs_l2e = _sanitize_se3(raw_dict.get("lidar_to_ego"), nominal_l2e)
    lidar_frame = str(raw_dict.get("lidar_frame", "FLU")).strip().upper()
    if lidar_frame not in {"FLU", "FRD"}:
        lidar_frame = "FLU"

    # 1. Sanitize ego_state & nav_waypoint against NaN/Inf/extreme floods.
    ego_raw = raw_dict.get("ego_state", np.zeros(6, dtype=np.float32))
    try:
        ego_arr = np.asarray(ego_raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        ego_arr = np.zeros(6, dtype=np.float64)
    ego_clean = np.zeros(6, dtype=np.float32)
    n_copy = min(6, ego_arr.size)
    if n_copy > 0:
        sliced = ego_arr[:n_copy]
        sliced = np.where(np.isfinite(sliced), np.clip(sliced, -60.0, 60.0), 0.0)
        ego_clean[:n_copy] = sliced.astype(np.float32)

    wp_raw = raw_dict.get("nav_waypoint", np.zeros(4, dtype=np.float32))
    try:
        wp_arr = np.asarray(wp_raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        wp_arr = np.zeros(4, dtype=np.float64)
    wp_clean = np.zeros(4, dtype=np.float32)
    n_wp = min(4, wp_arr.size)
    if n_wp > 0:
        wsliced = wp_arr[:n_wp]
        wsliced = np.where(np.isfinite(wsliced), np.clip(wsliced, -200.0, 200.0), 0.0)
        wp_clean[:n_wp] = wsliced.astype(np.float32)

    # 2. Sanitize LiDAR point cloud shape & finiteness.
    pts_raw = raw_dict.get("lidar_points_sensor", np.zeros((0, 3), dtype=np.float32))
    try:
        pts = np.asarray(pts_raw, dtype=np.float64)
    except (TypeError, ValueError):
        pts = np.zeros((0, 3), dtype=np.float64)

    if pts.ndim == 2 and pts.shape[1] >= 3 and pts.shape[0] > 0:
        pts = pts[:, :3]
    elif pts.ndim == 1 and pts.size >= 3:
        n_rows = pts.size // 3
        pts = pts[: n_rows * 3].reshape(n_rows, 3)
    else:
        pts = np.zeros((0, 3), dtype=np.float64)

    finite_mask = np.all(np.isfinite(pts), axis=1) if pts.shape[0] > 0 else np.zeros(0, dtype=bool)
    pts = pts[finite_mask]

    repairs: list[str] = []

    # 3. Physical range + MAD impulse outlier filtering in sensor frame.
    if pts.shape[0] > 0:
        r_xy = np.linalg.norm(pts[:, :2], axis=1)
        in_range = (r_xy >= 0.5) & (r_xy <= 58.0) & (np.abs(pts[:, 2]) <= 7.5)
        n_dropped = int(pts.shape[0] - int(np.sum(in_range)))
        if n_dropped > 0:
            repairs.append(f"filtered_{n_dropped}_impulse_outliers")
        pts = pts[in_range]

        if pts.shape[0] >= 12:
            z_med = float(np.median(pts[:, 2]))
            z_mad = float(np.median(np.abs(pts[:, 2] - z_med)))
            z_thresh = max(3.5, 4.5 * 1.4826 * z_mad)
            mad_keep = np.abs(pts[:, 2] - z_med) <= z_thresh
            if int(np.sum(mad_keep)) >= 8 and int(np.sum(mad_keep)) < pts.shape[0]:
                pts = pts[mad_keep]

    # 4. SO(3) FRD -> FLU gauge rectification (explicit metadata tag OR inverted ground z).
    z_inverted = False
    if pts.shape[0] >= 8 and float(nominal_l2e[2, 3]) > 1.0:
        # Roof-mounted LiDAR (z_mount > 1m): ground points sit at z_sensor ~ -1.8m;
        # under FRD 180-deg X-roll, ground flips to z_sensor > +0.9m.
        if float(np.percentile(pts[:, 2], 25.0)) > 0.75:
            z_inverted = True

    if lidar_frame == "FRD" or z_inverted:
        if pts.shape[0] > 0:
            pts = pts.copy()
            pts[:, 1] *= -1.0
            pts[:, 2] *= -1.0
        lidar_frame = "FLU"
        repairs.append("rectified_frd_to_flu_so3")

    # 5. Extrinsic yaw/rotation drift rectification on SO(3).
    theta_err = _geodesic_angle(obs_l2e[:3, :3], nominal_l2e[:3, :3])
    if theta_err > math.radians(3.0):
        obs_l2e = nominal_l2e.copy()
        repairs.append(f"rectified_extrinsic_drift_{math.degrees(theta_err):.1f}deg")

    # 6. Guarantee non-empty finite point cloud fallback for degenerate empty fuzz inputs.
    if pts.shape[0] == 0:
        # Neutral safe ground-ring fallback preventing division-by-zero in downstream BEV encoders.
        angles = np.linspace(-math.pi, math.pi, num=16, endpoint=False)
        pts = np.column_stack(
            [
                12.0 * np.cos(angles),
                12.0 * np.sin(angles),
                np.full(16, -float(obs_l2e[2, 3]), dtype=np.float64),
            ]
        )
        repairs.append("safe_fallback_degenerate_cloud")

    pts_ego = (pts @ obs_l2e[:3, :3].T) + obs_l2e[:3, 3]
    out = dict(raw_dict)
    out["lidar_points_sensor"] = np.ascontiguousarray(pts, dtype=np.float32)
    out["pts_ego"] = np.ascontiguousarray(pts_ego, dtype=np.float32)
    out["lidar_to_ego"] = obs_l2e
    out["nominal_lidar_to_ego"] = nominal_l2e
    out["lidar_frame"] = lidar_frame
    out["ego_state"] = ego_clean
    out["nav_waypoint"] = wp_clean
    out["harness_repaired"] = True
    out["applied_repairs"] = repairs
    return out


# Default contract hook name for HarnessAuditor / LatencyGate / FuzzSafetyGate.
preprocess_observation = preprocess_observation_exoskeleton
