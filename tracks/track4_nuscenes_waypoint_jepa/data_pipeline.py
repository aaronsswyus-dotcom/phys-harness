# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Real nuScenes-mini ego-waypoint & LiDAR BEV data pipeline with strict zero-leakage splits."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

HISTORY_STEPS: int = 3
FUTURE_HORIZON: int = 4
BEV_NUM_SECTORS: int = 16
BEV_SECTOR_STATS: int = 3
BEV_GLOBAL_STATS: int = 4
BEV_FEATURE_DIM: int = BEV_NUM_SECTORS * BEV_SECTOR_STATS + BEV_GLOBAL_STATS
LIDAR_SUBSAMPLE_POINTS: int = 512

PERTURBATION_CLEAN: str = "clean"
PERTURBATION_GEO_FRD_FLIP: str = "Geo-FRD-Flip"
PERTURBATION_GEO_YAW_DRIFT: str = "Geo-Extrinsic-Yaw-Drift"
PERTURBATION_VEH_DYN_UNDERSTEER: str = "Veh-Dyn-Understeer"

REQUIRED_NUSCENES_TABLES: tuple[str, ...] = (
    "sensor.json",
    "calibrated_sensor.json",
    "scene.json",
    "sample.json",
    "sample_data.json",
    "ego_pose.json",
)


def quat_wxyz_to_rotation_matrix(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Convert scalar-first Hamilton quaternion [w, x, y, z] to a 3x3 SO(3) matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"Invalid quaternion with near-zero or non-finite norm: {quat_wxyz!r}")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotation_matrix_to_quat_wxyz(rot: np.ndarray) -> list[float]:
    """Convert a 3x3 SO(3) matrix to a unit scalar-first quaternion [w, x, y, z]."""
    m = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    q /= float(np.linalg.norm(q))
    if q[0] < 0.0:
        q = -q
    return [float(val) for val in q]


def pose_to_matrix(
    rotation_wxyz: Sequence[float],
    translation_xyz: Sequence[float],
) -> np.ndarray:
    """Build a 4x4 SE(3) homogeneous matrix from [w, x, y, z] rotation and [x, y, z] translation."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quat_wxyz_to_rotation_matrix(rotation_wxyz)
    mat[:3, 3] = np.asarray(translation_xyz, dtype=np.float64).reshape(3)
    return mat


def invert_se3(transform: np.ndarray) -> np.ndarray:
    """Compute exact rigid inverse of a 4x4 SE(3) matrix."""
    mat = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    rot_t = mat[:3, :3].T
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot_t
    inv[:3, 3] = -(rot_t @ mat[:3, 3])
    return inv


def yaw_from_rotation(rot: np.ndarray) -> float:
    """Extract heading yaw angle (rad) around Z axis from a 3x3 rotation matrix."""
    return float(math.atan2(float(rot[1, 0]), float(rot[0, 0])))


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle in radians into [-pi, pi]."""
    return float(math.atan2(math.sin(angle_rad), math.cos(angle_rad)))


def yaw_rotation_matrix(yaw_rad: float) -> np.ndarray:
    """Build a 3x3 Z-axis yaw rotation matrix."""
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def transform_points_se3(points_xyz: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to an (N, 3) point cloud."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    mat = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    return (pts @ mat[:3, :3].T) + mat[:3, 3]


def extract_bev_features(
    pts_ego: np.ndarray,
    *,
    num_sectors: int = BEV_NUM_SECTORS,
    max_range_m: float = 50.0,
) -> np.ndarray:
    """Extract lightweight, deterministic BEV polar-sector geometric features from ego points.

    Returns a float32 vector of length ``num_sectors * 3 + 4``:
      - Per-sector (16 sectors over [-pi, pi]):
          1. normalized minimum horizontal clearance in [0, 1]
          2. normalized log point density in [0, 1]
          3. clipped mean height z / 3.0 in [-1.5, 1.5]
      - 4 global geometric descriptors:
          [front_clearance_norm, left_right_balance, ground_z_median_norm, radial_spread_norm]
    """
    feat = np.zeros(num_sectors * BEV_SECTOR_STATS + BEV_GLOBAL_STATS, dtype=np.float32)
    pts = np.asarray(pts_ego, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        return feat

    finite_mask = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite_mask]
    if pts.shape[0] == 0:
        return feat

    xy = pts[:, :2]
    radii = np.linalg.norm(xy, axis=1)
    angles = np.arctan2(xy[:, 1], xy[:, 0])  # [-pi, pi]
    sector_idx = np.floor((angles + math.pi) / (2.0 * math.pi) * num_sectors).astype(np.int64)
    sector_idx = np.clip(sector_idx, 0, num_sectors - 1)

    total_pts = max(float(pts.shape[0]), 1.0)
    counts = np.bincount(sector_idx, minlength=num_sectors).astype(np.float64)
    z_sums = np.bincount(sector_idx, weights=pts[:, 2], minlength=num_sectors)
    # Fast per-sector minimum clearance using ufunc.at (avoids 16x boolean masks & percentiles).
    min_r = np.full(num_sectors, max_range_m, dtype=np.float64)
    np.minimum.at(min_r, sector_idx, np.clip(radii, 0.0, max_range_m * 1.5))

    non_empty = counts > 0.0
    densities = counts / total_pts
    mean_z = np.where(non_empty, z_sums / np.maximum(counts, 1.0), 0.0)
    clear_norm = np.where(non_empty, np.clip(min_r / max_range_m, 0.0, 1.5), 1.0)
    dens_norm = np.clip(np.log1p(densities * num_sectors) / math.log(5.0), 0.0, 1.5)
    z_norm = np.clip(mean_z / 3.0, -2.0, 2.0)

    sec_view = feat[: num_sectors * BEV_SECTOR_STATS].reshape(num_sectors, BEV_SECTOR_STATS)
    sec_view[:, 0] = clear_norm.astype(np.float32)
    sec_view[:, 1] = dens_norm.astype(np.float32)
    sec_view[:, 2] = z_norm.astype(np.float32)

    front_mask = (np.abs(angles) <= math.radians(30.0)) & (radii >= 1.5)
    left_mask = (angles > 0.0) & (angles <= math.radians(120.0))
    right_mask = (angles < 0.0) & (angles >= -math.radians(120.0))

    front_clear = (
        float(np.mean(radii[front_mask])) / max_range_m
        if np.any(front_mask)
        else 1.0
    )
    left_clear = (
        float(np.mean(radii[left_mask])) / max_range_m if np.any(left_mask) else 0.5
    )
    right_clear = (
        float(np.mean(radii[right_mask])) / max_range_m if np.any(right_mask) else 0.5
    )
    ground_z_med = float(np.median(pts[:, 2])) / 3.0
    radial_spread = float(np.std(np.clip(radii, 0.0, max_range_m * 2.0))) / max_range_m

    g_base = num_sectors * BEV_SECTOR_STATS
    feat[g_base] = float(np.clip(front_clear, 0.0, 1.5))
    feat[g_base + 1] = float(np.clip(left_clear - right_clear, -1.5, 1.5))
    feat[g_base + 2] = float(np.clip(ground_z_med, -2.0, 2.0))
    feat[g_base + 3] = float(np.clip(radial_spread, 0.0, 2.0))
    return feat


@dataclass(slots=True)
class WaypointSample:
    """Single ego-centric waypoint-intent trajectory planning sample."""

    sample_id: str
    scene_token: str
    scene_name: str
    sample_token: str
    step_idx: int
    timestamp_us: int
    dt_sec: float
    lidar_points_sensor: np.ndarray  # (N, 3) float32
    lidar_to_ego: np.ndarray  # (4, 4) float64
    nominal_lidar_to_ego: np.ndarray  # (4, 4) float64
    lidar_frame: str  # "FLU" | "FRD"
    ego_state: np.ndarray  # (6,) float32 [vx, vy, yaw_rate, ax, speed, curvature]
    action_history: tuple[np.ndarray, ...]  # H items of (3,) [dx, dy, dyaw]
    history_indices: tuple[int, ...]
    history_action_ids: tuple[str, ...]
    target_action_id: str
    nav_waypoint: np.ndarray  # (4,) float32 [wp_x, wp_y, wp_heading, target_speed]
    future_trajectory: np.ndarray  # (T_f, 3) float32 [x, y, dyaw] in ego_t frame
    future_controls: np.ndarray  # (T_f, 3) float32 per-step [dx, dy, dyaw]
    next_ego_state: np.ndarray  # (6,) float32 ego state at t+1
    next_lidar_points_sensor: np.ndarray  # (N, 3) float32 at t+1
    lane_half_width_m: float = 1.65
    perturbation: str = PERTURBATION_CLEAN
    points_source: str = "real_pcd_bin"
    raw_pcd_point_count: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_raw_observation(self) -> dict[str, Any]:
        """Build raw front-end observation payload consumed by harness preprocessors."""
        return {
            "sample_id": self.sample_id,
            "lidar_points_sensor": self.lidar_points_sensor.copy(),
            "lidar_to_ego": self.lidar_to_ego.copy(),
            "nominal_lidar_to_ego": self.nominal_lidar_to_ego.copy(),
            "lidar_frame": self.lidar_frame,
            "ego_state": self.ego_state.copy(),
            "nav_waypoint": self.nav_waypoint.copy(),
            "lane_half_width_m": float(self.lane_half_width_m),
            "dt_sec": float(self.dt_sec),
        }

    def to_next_observation(self) -> dict[str, Any]:
        """Build next-step (t+1) observation payload for true one-step latent innovation."""
        return {
            "sample_id": f"{self.sample_id}__next",
            "lidar_points_sensor": self.next_lidar_points_sensor.copy(),
            "lidar_to_ego": self.nominal_lidar_to_ego.copy(),
            "nominal_lidar_to_ego": self.nominal_lidar_to_ego.copy(),
            "lidar_frame": "FLU",
            "ego_state": self.next_ego_state.copy(),
            "nav_waypoint": self.nav_waypoint.copy(),
            "lane_half_width_m": float(self.lane_half_width_m),
            "dt_sec": float(self.dt_sec),
        }

    def causal_meta(self) -> dict[str, Any]:
        """Return causal-history audit metadata required by ``validate_causal_history``."""
        return {
            "step_idx": int(self.step_idx),
            "history_indices": list(self.history_indices),
            "target_index": int(self.step_idx),
            "history_action_ids": list(self.history_action_ids),
            "target_action_id": str(self.target_action_id),
            "dt_sec": float(self.dt_sec),
            "lane_half_width_m": float(self.lane_half_width_m),
        }


@dataclass(slots=True)
class Track4SplitBundle:
    """Four-way scene-disjoint nuScenes waypoint dataset bundle."""

    pool0_train: list[WaypointSample]
    pool1_id_holdout: list[WaypointSample]
    pool2_ood_backflow: list[WaypointSample]
    pool3_ood_holdout: list[WaypointSample]
    pool_scene_tokens: dict[str, tuple[str, ...]]
    data_source: str
    real_pcd_files_loaded: int
    total_scenes: int

    def assert_zero_leakage(self) -> None:
        """Assert all four pools are non-empty and strictly disjoint by scene_token."""
        pools = {
            "pool0_train": self.pool0_train,
            "pool1_id_holdout": self.pool1_id_holdout,
            "pool2_ood_backflow": self.pool2_ood_backflow,
            "pool3_ood_holdout": self.pool3_ood_holdout,
        }
        token_sets: dict[str, set[str]] = {}
        for name, samples in pools.items():
            tokens = {s.scene_token for s in samples}
            if not tokens:
                raise ValueError(f"Zero-leakage split error: '{name}' has no scenes/samples.")
            token_sets[name] = tokens

        names = list(token_sets.keys())
        for i, name_a in enumerate(names):
            for name_b in names[i + 1 :]:
                overlap = token_sets[name_a].intersection(token_sets[name_b])
                if overlap:
                    raise ValueError(
                        f"Zero-leakage violation: '{name_a}' and '{name_b}' share "
                        f"scene_tokens: {sorted(overlap)}"
                    )

    def sealed_holdout_sample_ids(self) -> set[str]:
        """Return all sample IDs belonging to sealed Pool 1 and Pool 3."""
        ids = {s.sample_id for s in self.pool1_id_holdout}
        ids.update(s.sample_id for s in self.pool3_ood_holdout)
        return ids

    def summary(self) -> dict[str, Any]:
        """Return compact JSON-serializable summary without local filesystem paths."""
        return {
            "data_source": self.data_source,
            "total_scenes": int(self.total_scenes),
            "real_pcd_files_loaded": int(self.real_pcd_files_loaded),
            "pool_counts": {
                "pool0_train": len(self.pool0_train),
                "pool1_id_holdout": len(self.pool1_id_holdout),
                "pool2_ood_backflow": len(self.pool2_ood_backflow),
                "pool3_ood_holdout": len(self.pool3_ood_holdout),
            },
            "pool_scene_counts": {k: len(v) for k, v in self.pool_scene_tokens.items()},
        }


def _load_json_table(meta_dir: Path, filename: str) -> list[dict[str, Any]]:
    path = meta_dir / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Required nuScenes table '{filename}' is missing (no silent fallback permitted)."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in nuScenes table '{filename}'.")
    return data


def _read_lidar_pcd_bin(
    pcd_path: Path,
    *,
    max_points: int = LIDAR_SUBSAMPLE_POINTS,
) -> tuple[np.ndarray, int]:
    """Read a real nuScenes LIDAR_TOP .pcd.bin file (5x float32 per point) strictly."""
    if not pcd_path.is_file():
        raise FileNotFoundError(
            f"Required LIDAR_TOP point cloud '{pcd_path.name}' is missing "
            "(real-data hard validation blocks silent fallback)."
        )
    raw = np.fromfile(str(pcd_path), dtype=np.float32)
    if raw.size < 5 or raw.size % 5 != 0:
        raise ValueError(
            f"Corrupt LIDAR_TOP .pcd.bin '{pcd_path.name}': size={raw.size} not divisible by 5."
        )
    pts_all = raw.reshape(-1, 5)[:, :3]
    raw_count = int(pts_all.shape[0])
    finite = np.all(np.isfinite(pts_all), axis=1)
    pts = pts_all[finite]
    if pts.shape[0] == 0:
        raise ValueError(f"LIDAR_TOP file '{pcd_path.name}' contains zero finite 3D points.")

    # Keep physical vehicle-surround ROI points, then deterministically stride-subsample.
    r_xy = np.linalg.norm(pts[:, :2], axis=1)
    roi = (r_xy >= 1.2) & (r_xy <= 55.0) & (pts[:, 2] >= -3.5) & (pts[:, 2] <= 4.5)
    pts_roi = pts[roi] if np.sum(roi) >= 32 else pts
    if pts_roi.shape[0] > max_points:
        idx = np.linspace(0, pts_roi.shape[0] - 1, num=max_points, dtype=np.int64)
        pts_roi = pts_roi[idx]
    return np.ascontiguousarray(pts_roi, dtype=np.float32), raw_count


def _assign_scene_pools(scene_tokens_ordered: Sequence[str]) -> dict[str, str]:
    """Deterministically assign ordered scene tokens into 4 disjoint pools."""
    n_scenes = len(scene_tokens_ordered)
    if n_scenes < 4:
        raise ValueError(
            f"Need at least 4 distinct scenes for 4-way zero-leakage split, got {n_scenes}."
        )
    pool_names = (
        "pool0_train",
        "pool1_id_holdout",
        "pool2_ood_backflow",
        "pool3_ood_holdout",
    )
    # Assign full 4-scene cycles evenly across all four pools; extra scenes go to pool0_train.
    full_cycles = n_scenes // 4
    assigned: dict[str, str] = {}
    for idx, tok in enumerate(scene_tokens_ordered):
        if idx < full_cycles * 4:
            assigned[tok] = pool_names[idx % 4]
        else:
            assigned[tok] = "pool0_train"
    return assigned


def _compute_ego_kinematics(
    poses: Sequence[np.ndarray],
    timestamps_us: Sequence[int],
    idx: int,
) -> np.ndarray:
    """Compute causal ego state [vx, vy, yaw_rate, ax, speed, curvature] at frame idx (<= idx)."""
    if idx <= 0:
        return np.zeros(6, dtype=np.float32)

    dt_prev = max((timestamps_us[idx] - timestamps_us[idx - 1]) / 1e6, 1e-3)
    rel_prev = invert_se3(poses[idx - 1]) @ poses[idx]
    vx = float(rel_prev[0, 3]) / dt_prev
    vy = float(rel_prev[1, 3]) / dt_prev
    dyaw = yaw_from_rotation(rel_prev[:3, :3])
    yaw_rate = dyaw / dt_prev
    speed = math.hypot(vx, vy)

    if idx >= 2:
        dt_prev2 = max((timestamps_us[idx - 1] - timestamps_us[idx - 2]) / 1e6, 1e-3)
        rel_prev2 = invert_se3(poses[idx - 2]) @ poses[idx - 1]
        vx_prev = float(rel_prev2[0, 3]) / dt_prev2
        ax = (vx - vx_prev) / dt_prev
    else:
        ax = 0.0

    curvature = yaw_rate / max(speed, 0.5) if speed > 0.2 else 0.0
    return np.array([vx, vy, yaw_rate, ax, speed, curvature], dtype=np.float32)


def load_nuscenes_waypoint_dataset(
    data_root: Path | str,
    *,
    history_steps: int = HISTORY_STEPS,
    future_horizon: int = FUTURE_HORIZON,
    max_points: int = LIDAR_SUBSAMPLE_POINTS,
    data_source_label: str = "real_nuscenes_mini",
    points_source_label: str = "real_pcd_bin",
) -> Track4SplitBundle:
    """Load official nuScenes v1.0-mini JSON tables + real LIDAR_TOP .pcd.bin point clouds.

    Strictly validates the presence of every required JSON table and every keyframe
    ``.pcd.bin`` point cloud file. Raises ``FileNotFoundError`` or ``ValueError``
    immediately on any missing/corrupt data — never silently falls back to synthetic data.
    """
    root = Path(data_root)
    if (root / "v1.0-mini" / "scene.json").is_file():
        meta_dir = root / "v1.0-mini"
        asset_root = root
    elif (root / "scene.json").is_file():
        meta_dir = root
        asset_root = root.parent
    else:
        raise FileNotFoundError(
            "Could not locate official nuScenes v1.0-mini metadata under the specified "
            "data_root (no silent fallback to synthetic fixture permitted)."
        )

    for required in REQUIRED_NUSCENES_TABLES:
        if not (meta_dir / required).is_file():
            raise FileNotFoundError(
                f"Required nuScenes table '{required}' not found in metadata directory."
            )

    sensors = {row["token"]: row for row in _load_json_table(meta_dir, "sensor.json")}
    calib_sensors = {
        row["token"]: row for row in _load_json_table(meta_dir, "calibrated_sensor.json")
    }
    ego_poses = {row["token"]: row for row in _load_json_table(meta_dir, "ego_pose.json")}
    scenes = _load_json_table(meta_dir, "scene.json")
    samples = {row["token"]: row for row in _load_json_table(meta_dir, "sample.json")}
    sample_data_rows = _load_json_table(meta_dir, "sample_data.json")

    lidar_kf_by_sample: dict[str, dict[str, Any]] = {}
    for sd in sample_data_rows:
        if not sd.get("is_key_frame", False):
            continue
        cs = calib_sensors.get(sd["calibrated_sensor_token"])
        if cs is None:
            continue
        sensor = sensors.get(cs["sensor_token"])
        if sensor is not None and str(sensor["channel"]) == "LIDAR_TOP":
            lidar_kf_by_sample[str(sd["sample_token"])] = sd

    ordered_scenes = sorted(scenes, key=lambda s: (str(s["name"]), str(s["token"])))
    ordered_scene_tokens = [str(s["token"]) for s in ordered_scenes]
    scene_to_pool = _assign_scene_pools(ordered_scene_tokens)

    pool_buckets: dict[str, list[WaypointSample]] = {
        "pool0_train": [],
        "pool1_id_holdout": [],
        "pool2_ood_backflow": [],
        "pool3_ood_holdout": [],
    }
    pool_scenes: dict[str, list[str]] = {k: [] for k in pool_buckets}

    pcd_cache: dict[str, tuple[np.ndarray, int]] = {}
    real_pcd_files_loaded = 0

    for scene in ordered_scenes:
        scene_tok = str(scene["token"])
        scene_name = str(scene["name"])
        pool_name = scene_to_pool[scene_tok]
        pool_scenes[pool_name].append(scene_tok)

        # Traverse official linked list from first_sample_token.
        ordered_sample_tokens: list[str] = []
        tok = str(scene["first_sample_token"])
        visited: set[str] = set()
        while tok:
            if tok in visited:
                raise ValueError(f"Cycle detected in sample linked list for scene '{scene_name}'.")
            visited.add(tok)
            if tok not in samples:
                raise ValueError(
                    f"Missing sample token '{tok}' referenced by scene '{scene_name}'."
                )
            ordered_sample_tokens.append(tok)
            tok = str(samples[tok].get("next") or "")

        if len(ordered_sample_tokens) < history_steps + future_horizon + 2:
            raise ValueError(
                f"Scene '{scene_name}' has only {len(ordered_sample_tokens)} keyframes; "
                f"need at least {history_steps + future_horizon + 2}."
            )

        poses: list[np.ndarray] = []
        lidar_to_egos: list[np.ndarray] = []
        timestamps_us: list[int] = []
        lidar_points_list: list[np.ndarray] = []
        raw_counts: list[int] = []
        pcd_names: list[str] = []

        for sample_tok in ordered_sample_tokens:
            sd = lidar_kf_by_sample.get(sample_tok)
            if sd is None:
                raise ValueError(
                    f"Missing LIDAR_TOP keyframe sample_data for sample '{sample_tok}'."
                )
            ego_row = ego_poses.get(sd["ego_pose_token"])
            if ego_row is None:
                raise ValueError(
                    f"Missing ego_pose token '{sd['ego_pose_token']}' for sample '{sample_tok}'."
                )
            cs_row = calib_sensors.get(sd["calibrated_sensor_token"])
            if cs_row is None:
                raise ValueError(
                    f"Missing calibrated_sensor '{sd['calibrated_sensor_token']}'."
                )

            poses.append(pose_to_matrix(ego_row["rotation"], ego_row["translation"]))
            lidar_to_egos.append(pose_to_matrix(cs_row["rotation"], cs_row["translation"]))
            timestamps_us.append(int(sd["timestamp"]))

            rel_filename = str(sd.get("filename", ""))
            if not rel_filename:
                raise ValueError(f"Empty LIDAR_TOP filename for sample '{sample_tok}'.")
            pcd_path = asset_root / rel_filename
            if rel_filename not in pcd_cache:
                pcd_cache[rel_filename] = _read_lidar_pcd_bin(pcd_path, max_points=max_points)
                real_pcd_files_loaded += 1
            pts_sub, raw_cnt = pcd_cache[rel_filename]
            lidar_points_list.append(pts_sub)
            raw_counts.append(raw_cnt)
            pcd_names.append(pcd_path.name)

        # Precompute causal kinematics and step-by-step ego control deltas for the scene.
        ego_states = [
            _compute_ego_kinematics(poses, timestamps_us, i)
            for i in range(len(ordered_sample_tokens))
        ]
        step_actions: list[np.ndarray] = []
        for i in range(len(ordered_sample_tokens) - 1):
            rel_step = invert_se3(poses[i]) @ poses[i + 1]
            step_actions.append(
                np.array(
                    [
                        float(rel_step[0, 3]),
                        float(rel_step[1, 3]),
                        yaw_from_rotation(rel_step[:3, :3]),
                    ],
                    dtype=np.float32,
                )
            )

        # Build sliding ego-centric waypoint samples with strict causality.
        max_t = len(ordered_sample_tokens) - future_horizon - 1
        for t in range(history_steps, max_t + 1):
            sample_tok = ordered_sample_tokens[t]
            inv_pose_t = invert_se3(poses[t])
            dt_sec = max((timestamps_us[t + 1] - timestamps_us[t]) / 1e6, 1e-3)

            # Future multi-step trajectory in frame t's local ego frame.
            future_traj = np.zeros((future_horizon, 3), dtype=np.float32)
            future_ctrl = np.zeros((future_horizon, 3), dtype=np.float32)
            prev_xy_yaw = np.zeros(3, dtype=np.float64)
            for h_idx in range(future_horizon):
                rel_future = inv_pose_t @ poses[t + 1 + h_idx]
                fx = float(rel_future[0, 3])
                fy = float(rel_future[1, 3])
                fyaw = yaw_from_rotation(rel_future[:3, :3])
                future_traj[h_idx] = np.array([fx, fy, fyaw], dtype=np.float32)
                future_ctrl[h_idx] = np.array(
                    [
                        fx - prev_xy_yaw[0],
                        fy - prev_xy_yaw[1],
                        wrap_angle(fyaw - prev_xy_yaw[2]),
                    ],
                    dtype=np.float32,
                )
                prev_xy_yaw = np.array([fx, fy, fyaw], dtype=np.float64)

            # Lookahead navigation waypoint intent vector [wp_x, wp_y, wp_heading, target_speed].
            wp_end = future_traj[-1]
            total_horizon_dt = max(
                (timestamps_us[t + future_horizon] - timestamps_us[t]) / 1e6,
                1e-3,
            )
            route_dist = float(
                np.sum(np.linalg.norm(future_ctrl[:, :2], axis=1))
            )
            target_speed = route_dist / total_horizon_dt
            nav_waypoint = np.array(
                [float(wp_end[0]), float(wp_end[1]), float(wp_end[2]), float(target_speed)],
                dtype=np.float32,
            )

            # Strictly causal action history indices: [t - H, ..., t - 1] < t.
            hist_indices = tuple(range(t - history_steps, t))
            hist_actions = tuple(step_actions[idx].copy() for idx in hist_indices)
            hist_action_ids = tuple(f"{scene_name}_act_{idx:03d}" for idx in hist_indices)
            target_action_id = f"{scene_name}_act_{t:03d}"

            sample_id = f"{scene_name}_t{t:02d}_{sample_tok[:8]}"
            pool_buckets[pool_name].append(
                WaypointSample(
                    sample_id=sample_id,
                    scene_token=scene_tok,
                    scene_name=scene_name,
                    sample_token=sample_tok,
                    step_idx=t,
                    timestamp_us=timestamps_us[t],
                    dt_sec=float(dt_sec),
                    lidar_points_sensor=lidar_points_list[t].copy(),
                    lidar_to_ego=lidar_to_egos[t].copy(),
                    nominal_lidar_to_ego=lidar_to_egos[t].copy(),
                    lidar_frame="FLU",
                    ego_state=ego_states[t].copy(),
                    action_history=hist_actions,
                    history_indices=hist_indices,
                    history_action_ids=hist_action_ids,
                    target_action_id=target_action_id,
                    nav_waypoint=nav_waypoint,
                    future_trajectory=future_traj,
                    future_controls=future_ctrl,
                    next_ego_state=ego_states[t + 1].copy(),
                    next_lidar_points_sensor=lidar_points_list[t + 1].copy(),
                    lane_half_width_m=1.65,
                    perturbation=PERTURBATION_CLEAN,
                    points_source=points_source_label,
                    raw_pcd_point_count=raw_counts[t],
                    meta={
                        "pool": pool_name,
                        "pcd_name": pcd_names[t],
                    },
                )
            )

    bundle = Track4SplitBundle(
        pool0_train=pool_buckets["pool0_train"],
        pool1_id_holdout=pool_buckets["pool1_id_holdout"],
        pool2_ood_backflow=pool_buckets["pool2_ood_backflow"],
        pool3_ood_holdout=pool_buckets["pool3_ood_holdout"],
        pool_scene_tokens={k: tuple(v) for k, v in pool_scenes.items()},
        data_source=data_source_label,
        real_pcd_files_loaded=real_pcd_files_loaded,
        total_scenes=len(ordered_scenes),
    )
    bundle.assert_zero_leakage()
    return bundle


def apply_geo_frd_flip(samples: Sequence[WaypointSample]) -> list[WaypointSample]:
    """Perturbation 1: Flip LiDAR/front-end sensor frame to FRD (180-deg roll around X)."""
    flipped: list[WaypointSample] = []
    for sample in samples:
        cloned = copy.deepcopy(sample)
        cloned.sample_id = f"{sample.sample_id}__frd"
        # Apply 180-deg X-roll (diag(1, -1, -1)) in ego-projected sensor geometry by
        # flipping sensor Y and Z axes and annotating lidar_frame="FRD".
        pts = cloned.lidar_points_sensor.copy()
        pts[:, 1] *= -1.0
        pts[:, 2] *= -1.0
        cloned.lidar_points_sensor = pts
        cloned.lidar_frame = "FRD"
        cloned.perturbation = PERTURBATION_GEO_FRD_FLIP
        cloned.meta["injected_perturbation"] = PERTURBATION_GEO_FRD_FLIP
        flipped.append(cloned)
    return flipped


def apply_geo_extrinsic_yaw_drift(
    samples: Sequence[WaypointSample],
    *,
    yaw_drift_deg: float = 28.0,
    outlier_fraction: float = 0.14,
    seed: int = 42,
) -> list[WaypointSample]:
    """Perturbation 2: Sensor extrinsic yaw drift + localized impulse LiDAR outliers."""
    rng = np.random.default_rng(seed)
    drifted: list[WaypointSample] = []
    r_drift = yaw_rotation_matrix(math.radians(yaw_drift_deg))

    for sample in samples:
        cloned = copy.deepcopy(sample)
        cloned.sample_id = f"{sample.sample_id}__yawdrift"

        # Rotate reported lidar_to_ego yaw away from nominal calibration.
        mat = cloned.lidar_to_ego.copy()
        mat[:3, :3] = r_drift @ mat[:3, :3]
        cloned.lidar_to_ego = mat

        # Inject localized impulse bad points into the point cloud.
        pts = cloned.lidar_points_sensor.copy()
        n_pts = pts.shape[0]
        n_bad = max(4, int(round(n_pts * outlier_fraction)))
        bad_idx = rng.choice(n_pts, size=min(n_bad, n_pts), replace=False)
        signs = rng.choice([-1.0, 1.0], size=(bad_idx.size, 3))
        pts[bad_idx, :2] = signs[:, :2] * rng.uniform(75.0, 130.0, size=(bad_idx.size, 2))
        pts[bad_idx, 2] = signs[:, 2] * rng.uniform(12.0, 28.0, size=bad_idx.size)
        cloned.lidar_points_sensor = pts.astype(np.float32)

        cloned.perturbation = PERTURBATION_GEO_YAW_DRIFT
        cloned.meta["injected_perturbation"] = PERTURBATION_GEO_YAW_DRIFT
        cloned.meta["injected_yaw_drift_deg"] = float(yaw_drift_deg)
        drifted.append(cloned)
    return drifted


def apply_veh_dyn_understeer(
    samples: Sequence[WaypointSample],
    *,
    yaw_understeer_gain: float = 0.52,
    braking_attenuation: float = 0.24,
    wet_lateral_slip_rate: float = 0.075,
) -> list[WaypointSample]:
    """Perturbation 3: Wet-road vehicle dynamics OOD (clean perception, shifted dynamics).

    Frontend LiDAR point cloud, ``lidar_to_ego``, and ``lidar_frame='FLU'`` remain
    100% clean (``k / q >= 1.0``). Only the realized future trajectory and next ego state
    deviate due to wet-pavement steering understeer, reduced braking deceleration, and
    outward lateral tire slip.
    """
    shifted: list[WaypointSample] = []
    for sample in samples:
        cloned = copy.deepcopy(sample)
        cloned.sample_id = f"{sample.sample_id}__wetdyn"
        cloned.perturbation = PERTURBATION_VEH_DYN_UNDERSTEER
        cloned.meta["injected_perturbation"] = PERTURBATION_VEH_DYN_UNDERSTEER

        speed = float(sample.ego_state[4])
        yaw_rate = float(sample.ego_state[2])
        dt = float(sample.dt_sec)

        # Stationary frames (v < 0.15 m/s) do not experience tire slip.
        if speed < 0.15 and float(np.linalg.norm(sample.future_trajectory[-1, :2])) < 0.25:
            shifted.append(cloned)
            continue

        wet_traj = np.zeros_like(sample.future_trajectory)
        wet_ctrl = np.zeros_like(sample.future_controls)

        # Deterministic outward/wet lateral slip sign governed by turn direction or road crown.
        turn_sign = 1.0 if yaw_rate >= -1e-3 else -1.0
        prev_pose = np.zeros(3, dtype=np.float64)

        for k in range(sample.future_trajectory.shape[0]):
            t_k = (k + 1) * dt
            dry_x = float(sample.future_trajectory[k, 0])
            dry_y = float(sample.future_trajectory[k, 1])
            dry_yaw = float(sample.future_trajectory[k, 2])

            # Wet braking attenuation -> longer longitudinal travel when speed > 0.
            ax_est = float(sample.ego_state[3])
            brake_extra = max(0.0, -ax_est) * braking_attenuation * (t_k ** 2)
            cruise_slip = 0.12 * speed * t_k * braking_attenuation
            wet_x = dry_x + brake_extra + cruise_slip

            # Wet steering understeer: reduced yaw realization + outward lateral drift.
            wet_yaw = yaw_understeer_gain * dry_yaw
            understeer_lat_err = -(1.0 - yaw_understeer_gain) * 0.45 * dry_y
            crown_slip = -turn_sign * wet_lateral_slip_rate * min(speed, 12.0) * (t_k ** 1.25)
            wet_y = yaw_understeer_gain * dry_y + understeer_lat_err + crown_slip

            wet_traj[k] = np.array([wet_x, wet_y, wet_yaw], dtype=np.float32)
            wet_ctrl[k] = np.array(
                [
                    wet_x - prev_pose[0],
                    wet_y - prev_pose[1],
                    wrap_angle(wet_yaw - prev_pose[2]),
                ],
                dtype=np.float32,
            )
            prev_pose = np.array([wet_x, wet_y, wet_yaw], dtype=np.float64)

        cloned.future_trajectory = wet_traj
        cloned.future_controls = wet_ctrl

        # Update next_ego_state consistently with step-1 wet motion so true next latent shifts.
        step0 = wet_ctrl[0]
        next_vx = float(step0[0]) / max(dt, 1e-3)
        next_vy = float(step0[1]) / max(dt, 1e-3)
        next_yaw_rate = float(step0[2]) / max(dt, 1e-3)
        next_speed = math.hypot(next_vx, next_vy)
        next_ax = (next_vx - float(sample.ego_state[0])) / max(dt, 1e-3)
        next_curv = next_yaw_rate / max(next_speed, 0.5) if next_speed > 0.2 else 0.0
        cloned.next_ego_state = np.array(
            [next_vx, next_vy, next_yaw_rate, next_ax, next_speed, next_curv],
            dtype=np.float32,
        )
        shifted.append(cloned)
    return shifted


def _generate_corridor_lidar_pcd(
    *,
    num_points: int,
    road_curvature: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate realistic roof-mounted LIDAR_TOP points (N, 5) in nuScenes sensor frame."""
    # Sensor frame is mounted at z=+1.84m, rotated -90 deg around Z relative to ego FLU.
    # Build points directly in ego FLU first, then map to sensor frame via +90 deg Z rotation.
    n_ground = num_points // 2
    n_walls = num_points - n_ground

    # Ground plane points in ego frame (z ~ 0.05m +/- 0.06m).
    gx = rng.uniform(-22.0, 38.0, size=n_ground)
    gy = rng.uniform(-14.0, 14.0, size=n_ground)
    gz = rng.normal(0.05, 0.06, size=n_ground)

    # Left/right corridor curb & building facades following road curvature.
    wx = rng.uniform(-18.0, 42.0, size=n_walls)
    side = rng.choice([-1.0, 1.0], size=n_walls)
    corridor_half = rng.uniform(5.5, 9.5, size=n_walls)
    wy = 0.5 * road_curvature * (wx ** 2) * 0.25 + side * corridor_half
    wz = rng.uniform(0.3, 3.0, size=n_walls)

    pts_ego = np.vstack(
        [
            np.column_stack([gx, gy, gz]),
            np.column_stack([wx, wy, wz]),
        ]
    )
    # Inverse of nominal lidar_to_ego (yaw=-pi/2, t=[0.94, 0, 1.84]).
    t_l2e = np.eye(4, dtype=np.float64)
    t_l2e[:3, :3] = yaw_rotation_matrix(-math.pi / 2.0)
    t_l2e[:3, 3] = np.array([0.94, 0.0, 1.84], dtype=np.float64)
    pts_lidar = transform_points_se3(pts_ego, invert_se3(t_l2e))

    intensity = rng.uniform(5.0, 120.0, size=(num_points, 1))
    ring = rng.integers(0, 32, size=(num_points, 1)).astype(np.float64)
    return np.hstack([pts_lidar, intensity, ring]).astype(np.float32)


def build_waypoint_schema_fixture(
    tmp_dir: Path | str,
    *,
    num_scenes: int = 8,
    samples_per_scene: int = 12,
    num_points: int = 192,
    seed: int = 123,
) -> Path:
    """Create a schema-identical lightweight offline nuScenes v1.0-mini fixture (with .pcd.bin).

    Dedicated exclusively to fast unit tests (``< 15 s``) and explicit ``--use-fixture``
    dry-runs; strictly isolated from real ``data/nuscenes_mini`` loading.
    """
    if num_scenes < 4:
        raise ValueError("num_scenes must be >= 4 for strict 4-way scene splitting.")
    if samples_per_scene < HISTORY_STEPS + FUTURE_HORIZON + 2:
        raise ValueError(
            f"samples_per_scene must be >= {HISTORY_STEPS + FUTURE_HORIZON + 2}."
        )

    root = Path(tmp_dir)
    meta_dir = root / "v1.0-mini"
    lidar_dir = root / "samples" / "LIDAR_TOP"
    meta_dir.mkdir(parents=True, exist_ok=True)
    lidar_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    lidar_sensor_tok = "fixture_sensor_lidar_top"
    sensor_rows = [
        {
            "token": lidar_sensor_tok,
            "channel": "LIDAR_TOP",
            "modality": "lidar",
        }
    ]

    calibrated_sensor_rows: list[dict[str, Any]] = []
    ego_pose_rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    sample_data_rows: list[dict[str, Any]] = []

    base_ts_us = 1_532_402_927_000_000
    dt_us = 500_000  # 2 Hz official nuScenes keyframe rate

    for s_idx in range(num_scenes):
        scene_tok = f"fixture_scene_tok_{s_idx + 1:04d}"
        scene_name = f"fixture-scene-{s_idx + 1:04d}"

        lidar_rot = yaw_rotation_matrix(-math.pi / 2.0 + float(rng.uniform(-0.015, 0.015)))
        lidar_trans = [0.94, 0.0, 1.84]
        lidar_cs_tok = f"fixture_cs_{s_idx + 1:04d}_lidar"
        calibrated_sensor_rows.append(
            {
                "token": lidar_cs_tok,
                "sensor_token": lidar_sensor_tok,
                "translation": lidar_trans,
                "rotation": rotation_matrix_to_quat_wxyz(lidar_rot),
                "camera_intrinsic": [],
            }
        )

        # Simulate smooth realistic urban ego trajectory (speed 4-10 m/s, turns & cruising).
        x = float(rng.uniform(200.0, 600.0))
        y = float(rng.uniform(800.0, 1200.0))
        yaw = float(rng.uniform(-math.pi, math.pi))
        base_speed = float(rng.uniform(4.5, 9.5))
        base_yaw_rate = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.22))
        accel = float(rng.uniform(-0.5, 0.35))

        scene_sample_tokens: list[str] = []
        for k in range(samples_per_scene):
            sample_tok = f"fixture_sample_{s_idx + 1:04d}_{k:02d}"
            scene_sample_tokens.append(sample_tok)
            ts_us = base_ts_us + s_idx * 30_000_000 + k * dt_us
            dt = dt_us / 1e6

            if k > 0:
                speed_k = float(np.clip(base_speed + accel * k * dt, 2.0, 13.0))
                yaw_rate_k = base_yaw_rate * math.sin(0.35 * k + 0.4 * s_idx)
                yaw = wrap_angle(yaw + yaw_rate_k * dt)
                x += speed_k * math.cos(yaw) * dt
                y += speed_k * math.sin(yaw) * dt
                curv_k = yaw_rate_k / max(speed_k, 0.5)
            else:
                curv_k = base_yaw_rate / max(base_speed, 0.5)

            ego_tok = f"fixture_ego_{sample_tok}"
            ego_rot = yaw_rotation_matrix(yaw)
            ego_pose_rows.append(
                {
                    "token": ego_tok,
                    "timestamp": ts_us,
                    "rotation": rotation_matrix_to_quat_wxyz(ego_rot),
                    "translation": [float(x), float(y), 0.0],
                }
            )

            rel_pcd = f"samples/LIDAR_TOP/{sample_tok}.pcd.bin"
            pcd_arr = _generate_corridor_lidar_pcd(
                num_points=num_points,
                road_curvature=curv_k,
                rng=rng,
            )
            pcd_arr.tofile(str(root / rel_pcd))

            sample_rows.append(
                {
                    "token": sample_tok,
                    "timestamp": ts_us,
                    "scene_token": scene_tok,
                    "prev": scene_sample_tokens[k - 1] if k > 0 else "",
                    "next": "",
                }
            )
            if k > 0:
                sample_rows[-2]["next"] = sample_tok

            sample_data_rows.append(
                {
                    "token": f"fixture_sd_{sample_tok}_lidar",
                    "sample_token": sample_tok,
                    "ego_pose_token": ego_tok,
                    "calibrated_sensor_token": lidar_cs_tok,
                    "timestamp": ts_us,
                    "fileformat": "pcd",
                    "is_key_frame": True,
                    "height": 0,
                    "width": 0,
                    "filename": rel_pcd,
                    "prev": "",
                    "next": "",
                }
            )

        scene_rows.append(
            {
                "token": scene_tok,
                "log_token": f"fixture_log_{s_idx + 1:04d}",
                "nbr_samples": samples_per_scene,
                "first_sample_token": scene_sample_tokens[0],
                "last_sample_token": scene_sample_tokens[-1],
                "name": scene_name,
                "description": f"Offline schema-identical waypoint scene {s_idx + 1}",
            }
        )

    tables = {
        "sensor.json": sensor_rows,
        "calibrated_sensor.json": calibrated_sensor_rows,
        "ego_pose.json": ego_pose_rows,
        "scene.json": scene_rows,
        "sample.json": sample_rows,
        "sample_data.json": sample_data_rows,
    }
    for fname, payload in tables.items():
        (meta_dir / fname).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return root


def load_fixture_waypoint_bundle(
    fixture_dir: Path | str,
    *,
    num_scenes: int = 8,
    samples_per_scene: int = 12,
    num_points: int = 192,
    seed: int = 123,
) -> Track4SplitBundle:
    """Explicit offline-fixture loader strictly isolated from real nuScenes loading."""
    root = build_waypoint_schema_fixture(
        fixture_dir,
        num_scenes=num_scenes,
        samples_per_scene=samples_per_scene,
        num_points=num_points,
        seed=seed,
    )
    return load_nuscenes_waypoint_dataset(
        root,
        max_points=num_points,
        data_source_label="offline_fixture",
        points_source_label="fixture_pcd_bin",
    )
