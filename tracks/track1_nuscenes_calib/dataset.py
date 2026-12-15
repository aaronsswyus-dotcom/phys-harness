# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Noisy/outlier observation generator, OEM dirty configs, and 3-way scene-level split."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from tracks.track1_nuscenes_calib.data_loader import (
    NuScenesRigRecord,
    invert_se3,
    rotation_matrix_to_quat_wxyz,
)

# Discrete 180-degree rotation around X-axis converting standard FLU <-> FRD frame.
FRD_TO_FLU_ROT = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


@dataclass(slots=True)
class CalibTask:
    """Single Track 1 calibration benchmark task with dirty OEM input and sealed ground truth."""

    sample_id: str
    scene_token: str
    scene_name: str
    camera_channel: str
    split: str  # "train" | "holdout" | "ood_backflow"
    fault_profile: str
    raw_task: dict[str, Any]
    ground_truth: dict[str, Any]


@dataclass(slots=True)
class Track1Benchmark:
    """Three-way scene-disjoint Track 1 benchmark bundle."""

    train_tasks: list[CalibTask]
    holdout_tasks: list[CalibTask]
    ood_backflow_tasks: list[CalibTask]

    @property
    def train_scene_tokens(self) -> frozenset[str]:
        return frozenset(t.scene_token for t in self.train_tasks)

    @property
    def holdout_scene_tokens(self) -> frozenset[str]:
        return frozenset(t.scene_token for t in self.holdout_tasks)

    @property
    def ood_backflow_scene_tokens(self) -> frozenset[str]:
        return frozenset(t.scene_token for t in self.ood_backflow_tasks)

    @property
    def train_sample_ids(self) -> list[str]:
        return [t.sample_id for t in self.train_tasks]

    @property
    def holdout_sample_ids(self) -> list[str]:
        return [t.sample_id for t in self.holdout_tasks]

    @property
    def ood_backflow_sample_ids(self) -> list[str]:
        return [t.sample_id for t in self.ood_backflow_tasks]


def _axis_angle_rotation(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64).reshape(3)
    u /= float(np.linalg.norm(u))
    ux, uy, uz = u
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    one_c = 1.0 - c
    return np.array(
        [
            [c + ux * ux * one_c, ux * uy * one_c - uz * s, ux * uz * one_c + uy * s],
            [uy * ux * one_c + uz * s, c + uy * uy * one_c, uy * uz * one_c - ux * s],
            [uz * ux * one_c - uy * s, uz * uy * one_c + ux * s, c + uz * uz * one_c],
        ],
        dtype=np.float64,
    )


def _perturb_pose(
    rot: np.ndarray,
    trans: np.ndarray,
    rng: np.random.Generator,
    rot_deg_range: tuple[float, float] = (5.0, 15.0),
    trans_m_range: tuple[float, float] = (0.2, 0.8),
) -> tuple[np.ndarray, np.ndarray]:
    axis = rng.normal(size=3)
    while float(np.linalg.norm(axis)) < 1e-6:
        axis = rng.normal(size=3)
    angle_rad = math.radians(float(rng.uniform(*rot_deg_range)))
    delta_r = _axis_angle_rotation(axis, angle_rad)

    dir_t = rng.normal(size=3)
    while float(np.linalg.norm(dir_t)) < 1e-6:
        dir_t = rng.normal(size=3)
    dir_t /= float(np.linalg.norm(dir_t))
    mag_t = float(rng.uniform(*trans_m_range))
    return delta_r @ rot, trans + dir_t * mag_t


def _project_pinhole(
    points_3d: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
    intrinsic: np.ndarray,
) -> np.ndarray:
    pts_cam = (rot @ points_3d.T).T + trans
    proj = (intrinsic @ pts_cam.T).T
    return proj[:, :2] / proj[:, 2:3]


def _generate_noisy_correspondences(
    record: NuScenesRigRecord,
    rng: np.random.Generator,
    *,
    outlier_ratio: float,
) -> dict[str, np.ndarray]:
    """Project LIDAR_TOP 3D points to 2D with realistic Gaussian noise + 15-25% strong outliers."""
    if record.lidar_points_3d is None or record.lidar_points_3d.shape[0] < 30:
        raise ValueError(
            f"Record {record.sample_token}/{record.camera_channel} has insufficient 3D points."
        )

    pts_3d_gt = np.asarray(record.lidar_points_3d, dtype=np.float64)
    rot_gt = record.lidar_to_cam[:3, :3]
    t_gt = record.lidar_to_cam[:3, 3]
    k_gt = record.camera_intrinsic

    uv_gt = _project_pinhole(pts_3d_gt, rot_gt, t_gt, k_gt)

    # Realistic 3D LiDAR ranging noise (~5 mm) and 2D image noise (~0.8-1.2 px).
    pts_3d_obs = pts_3d_gt + rng.normal(0.0, 0.005, size=pts_3d_gt.shape)
    sigma_2d = float(rng.uniform(0.8, 1.2))
    uv_obs = uv_gt + rng.normal(0.0, sigma_2d, size=uv_gt.shape)

    n_pts = pts_3d_gt.shape[0]
    n_outliers = max(1, int(round(n_pts * outlier_ratio)))
    outlier_indices = rng.choice(n_pts, size=n_outliers, replace=False)
    inlier_mask = np.ones(n_pts, dtype=bool)
    inlier_mask[outlier_indices] = False

    # Inject strong 40-150 px outlier displacements.
    for idx in outlier_indices:
        mag = float(rng.uniform(40.0, 150.0))
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        du = mag * math.cos(theta)
        dv = mag * math.sin(theta)
        new_u = uv_obs[idx, 0] + du
        new_v = uv_obs[idx, 1] + dv
        if not (0.0 <= new_u <= record.image_width):
            new_u = uv_obs[idx, 0] - du
        if not (0.0 <= new_v <= record.image_height):
            new_v = uv_obs[idx, 1] - dv
        uv_obs[idx, 0] = float(np.clip(new_u, 0.0, float(record.image_width)))
        uv_obs[idx, 1] = float(np.clip(new_v, 0.0, float(record.image_height)))

    return {
        "points_3d_gt": pts_3d_gt,
        "points_2d_gt": uv_gt,
        "points_3d_obs": pts_3d_obs,
        "points_2d_obs": uv_obs,
        "inlier_mask": inlier_mask,
    }


def _make_dirty_timestamp(
    timestamp_us: int,
    unit: str,
) -> tuple[str, float | int, dict[str, Any]]:
    """Format timestamp in us/ms/s to simulate mixed OEM configuration conventions."""
    if unit == "us":
        return "timestamp", int(timestamp_us), {"timestamp_unit": "us"}
    if unit == "ms":
        return "timestamp", round(timestamp_us / 1e3, 3), {"timestamp_unit": "ms"}
    if unit == "s":
        return "timestamp", round(timestamp_us / 1e6, 6), {"timestamp_unit": "s"}
    raise ValueError(f"Unknown timestamp unit: {unit}")


def _build_single_task(
    record: NuScenesRigRecord,
    *,
    sample_id: str,
    split: str,
    fault_profile: str,
    rng: np.random.Generator,
) -> CalibTask:
    rot_gt = record.lidar_to_cam[:3, :3].copy()
    t_gt = record.lidar_to_cam[:3, 3].copy()
    k_gt = record.camera_intrinsic.copy()
    ts_s_gt = float(record.timestamp_us) * 1e-6

    outlier_ratio = float(rng.uniform(0.17, 0.25))
    obs = _generate_noisy_correspondences(record, rng, outlier_ratio=outlier_ratio)
    pts_3d_input = obs["points_3d_obs"].copy()

    init_r, init_t = _perturb_pose(rot_gt, t_gt, rng, (5.0, 15.0), (0.2, 0.8))

    raw_task: dict[str, Any] = {
        "camera_channel": record.camera_channel,
        "image_size": [record.image_width, record.image_height],
        "K": k_gt.tolist(),
        "points_3d": pts_3d_input.tolist(),
        "points_2d": obs["points_2d_obs"].tolist(),
        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
        "lidar_frame": "FLU",
        "translation_unit": "m",
    }

    if fault_profile == "large_pose_bias":
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "us")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        raw_task["init_R"] = init_r.tolist()
        raw_task["init_t"] = init_t.tolist()

    elif fault_profile == "non_ortho_dirty_rot":
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "ms")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        dirty_r = init_r + rng.normal(0.0, 0.06, size=(3, 3))
        raw_task["init_R"] = dirty_r.tolist()
        raw_task["init_t"] = init_t.tolist()

    elif fault_profile == "translation_mm_unit":
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "s")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        raw_task["init_R"] = init_r.tolist()
        raw_task["init_t"] = (init_t * 1000.0).tolist()
        raw_task["translation_unit"] = "mm"

    elif fault_profile == "quat_xyzw_scalar_last":
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "us")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        q_wxyz = rotation_matrix_to_quat_wxyz(init_r)
        raw_task["init_quat"] = [q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]
        raw_task["quat_order"] = "xyzw"
        raw_task["init_t"] = init_t.tolist()

    elif fault_profile == "nan_inf_distortion":
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "ms")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        raw_task["init_R"] = init_r.tolist()
        raw_task["init_t"] = init_t.tolist()
        raw_task["distortion"] = [0.01, float("nan"), float("inf"), -float("inf"), 0.0]

    elif fault_profile == "chained_ego_transforms":
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "us")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        l_rot, l_trans = _perturb_pose(
            record.lidar_to_ego[:3, :3],
            record.lidar_to_ego[:3, 3],
            rng,
            (4.0, 9.0),
            (0.15, 0.45),
        )
        c_rot, c_trans = _perturb_pose(
            record.cam_to_ego[:3, :3],
            record.cam_to_ego[:3, 3],
            rng,
            (4.0, 9.0),
            (0.15, 0.45),
        )
        raw_task["lidar_to_ego"] = {
            "rotation": rotation_matrix_to_quat_wxyz(l_rot),
            "translation": l_trans.tolist(),
            "quat_order": "wxyz",
        }
        raw_task["cam_to_ego"] = {
            "rotation": rotation_matrix_to_quat_wxyz(c_rot),
            "translation": c_trans.tolist(),
            "quat_order": "wxyz",
        }

    elif fault_profile == "compound_train_dirty":
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "ms")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        dirty_r = init_r + rng.normal(0.0, 0.05, size=(3, 3))
        raw_task["init_R"] = dirty_r.tolist()
        raw_task["init_t"] = (init_t * 1000.0).tolist()
        raw_task["translation_unit"] = "mm"
        raw_task["distortion"] = [float("nan"), 0.0, 0.0, float("inf"), 0.0]

    elif fault_profile == "unseen_compound_noise":
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "us")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        raw_task["init_R"] = init_r.tolist()
        raw_task["init_t"] = (init_t * 1000.0).tolist()
        raw_task["translation_unit"] = "mm"
        raw_task["distortion"] = [0.0, float("nan"), 0.0, 0.0, 0.0]

    elif fault_profile == "unseen_chained_ego_xyzw":
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "ms")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        l_rot, l_trans = _perturb_pose(
            record.lidar_to_ego[:3, :3],
            record.lidar_to_ego[:3, 3],
            rng,
            (5.0, 10.0),
            (0.2, 0.5),
        )
        c_rot, c_trans = _perturb_pose(
            record.cam_to_ego[:3, :3],
            record.cam_to_ego[:3, 3],
            rng,
            (5.0, 10.0),
            (0.2, 0.5),
        )
        lq = rotation_matrix_to_quat_wxyz(l_rot)
        cq = rotation_matrix_to_quat_wxyz(c_rot)
        raw_task["lidar_to_ego"] = {
            "rotation": [lq[1], lq[2], lq[3], lq[0]],
            "translation": (l_trans * 1000.0).tolist(),
            "quat_order": "xyzw",
            "translation_unit": "mm",
        }
        raw_task["cam_to_ego"] = {
            "rotation": [cq[1], cq[2], cq[3], cq[0]],
            "translation": (c_trans * 1000.0).tolist(),
            "quat_order": "xyzw",
            "translation_unit": "mm",
        }

    elif fault_profile == "unseen_non_ortho_high_outliers":
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "s")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        dirty_r = init_r + rng.normal(0.0, 0.08, size=(3, 3))
        raw_task["init_R"] = dirty_r.tolist()
        raw_task["init_t"] = init_t.tolist()

    elif fault_profile == "ood_type1_inverted_extrinsic_keys":
        # OOD-Type 1: inverted T_cam_to_lidar under heterogeneous keys extrinsic_R / extrinsic_t.
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "ms")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        t_init_mat = np.eye(4, dtype=np.float64)
        t_init_mat[:3, :3] = init_r
        t_init_mat[:3, 3] = init_t
        t_cam_to_lidar = invert_se3(t_init_mat)
        raw_task["extrinsic_R"] = t_cam_to_lidar[:3, :3].tolist()
        raw_task["extrinsic_t"] = (t_cam_to_lidar[:3, 3] * 1000.0).tolist()
        raw_task["extrinsic_direction"] = "cam_to_lidar"
        raw_task["translation_unit"] = "mm"

    elif fault_profile == "ood_type2_frd_frame_flip":
        # OOD-Type 2: non-standard FRD LiDAR frame (180-deg X-axis discrete barrier).
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "ms")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        pts_frd = (FRD_TO_FLU_ROT @ pts_3d_input.T).T
        raw_task["points_3d"] = pts_frd.tolist()
        raw_task["lidar_frame"] = "FRD"
        raw_task["init_R"] = (init_r @ FRD_TO_FLU_ROT).tolist()
        raw_task["init_t"] = init_t.tolist()
        raw_task["distortion"] = [float("nan"), 0.0, 0.0, 0.0, float("inf")]

    elif fault_profile == "ood_type2_frd_plus_inverted_keys":
        # Compound OOD-Type 1 + OOD-Type 2.
        ts_key, ts_val, ts_meta = _make_dirty_timestamp(record.timestamp_us, "us")
        raw_task[ts_key] = ts_val
        raw_task.update(ts_meta)
        pts_frd = (FRD_TO_FLU_ROT @ pts_3d_input.T).T
        raw_task["points_3d"] = pts_frd.tolist()
        raw_task["lidar_frame"] = "FRD"
        t_frd_to_cam = np.eye(4, dtype=np.float64)
        t_frd_to_cam[:3, :3] = init_r @ FRD_TO_FLU_ROT
        t_frd_to_cam[:3, 3] = init_t
        t_cam_to_frd = invert_se3(t_frd_to_cam)
        raw_task["extrinsic_R"] = t_cam_to_frd[:3, :3].tolist()
        raw_task["extrinsic_t"] = (t_cam_to_frd[:3, 3] * 1000.0).tolist()
        raw_task["extrinsic_direction"] = "cam_to_lidar"
        raw_task["translation_unit"] = "mm"
        raw_task["distortion"] = [0.0, float("inf"), float("nan"), 0.0, 0.0]

    else:
        raise ValueError(f"Unknown fault_profile: '{fault_profile}'")

    ground_truth: dict[str, Any] = {
        "R": rot_gt,
        "t": t_gt,
        "K": k_gt,
        "timestamp_s": ts_s_gt,
        "distortion": np.zeros(5, dtype=np.float64),
        "points_3d_gt": obs["points_3d_gt"],
        "points_2d_gt": obs["points_2d_gt"],
        "points_3d_obs": obs["points_3d_obs"],
        "points_2d_obs": obs["points_2d_obs"],
        "inlier_mask": obs["inlier_mask"],
        "outlier_ratio": float(1.0 - np.mean(obs["inlier_mask"])),
    }

    return CalibTask(
        sample_id=sample_id,
        scene_token=record.scene_token,
        scene_name=record.scene_name,
        camera_channel=record.camera_channel,
        split=split,
        fault_profile=fault_profile,
        raw_task=raw_task,
        ground_truth=ground_truth,
    )


def _select_records_for_profiles(
    records_by_scene: dict[str, list[NuScenesRigRecord]],
    scene_tokens: Sequence[str],
    profiles: Sequence[str],
    *,
    camera_offset: int = 0,
) -> list[tuple[NuScenesRigRecord, str]]:
    """Deterministically pair fault profiles with diverse scenes and camera channels."""
    selected: list[tuple[NuScenesRigRecord, str]] = []
    used_keys: set[tuple[str, str]] = set()

    for idx, profile in enumerate(profiles):
        scene_tok = scene_tokens[idx % len(scene_tokens)]
        candidates = records_by_scene[scene_tok]
        chosen: NuScenesRigRecord | None = None
        for shift in range(len(candidates)):
            cand = candidates[(idx + camera_offset + shift) % len(candidates)]
            key = (cand.sample_token, cand.camera_channel)
            if key not in used_keys:
                chosen = cand
                used_keys.add(key)
                break
        if chosen is None:
            chosen = candidates[idx % len(candidates)]
        selected.append((chosen, profile))
    return selected


def build_track1_benchmark(
    records: Sequence[NuScenesRigRecord],
    *,
    seed: int = 42,
) -> Track1Benchmark:
    """Build strictly scene-disjoint Train, Hold-out, and OOD Backflow calibration splits.

    Requires at least 6 distinct ``scene_token`` groups in ``records`` so that
    Train, Hold-out, and OOD Backflow share zero ``scene_token`` and zero ``sample_id``.
    """
    records_by_scene: dict[str, list[NuScenesRigRecord]] = {}
    scene_order_key: dict[str, tuple[str, str]] = {}
    for rec in records:
        records_by_scene.setdefault(rec.scene_token, []).append(rec)
        scene_order_key[rec.scene_token] = (rec.scene_name, rec.scene_token)

    unique_scenes = sorted(records_by_scene.keys(), key=lambda tok: scene_order_key[tok])
    if len(unique_scenes) < 6:
        raise ValueError(
            f"At least 6 distinct scenes are required for 3-way scene-level zero-leakage "
            f"splitting, got {len(unique_scenes)}."
        )

    n_scenes = len(unique_scenes)
    n_ood = 2 if n_scenes >= 7 else 1
    n_holdout = 3 if n_scenes >= 9 else 2
    n_train = n_scenes - n_holdout - n_ood

    train_scenes = unique_scenes[:n_train]
    holdout_scenes = unique_scenes[n_train : n_train + n_holdout]
    ood_scenes = unique_scenes[n_train + n_holdout :]

    train_profiles = [
        "large_pose_bias",
        "non_ortho_dirty_rot",
        "translation_mm_unit",
        "quat_xyzw_scalar_last",
        "nan_inf_distortion",
        "chained_ego_transforms",
        "compound_train_dirty",
    ]
    holdout_profiles = [
        "unseen_compound_noise",
        "unseen_chained_ego_xyzw",
        "unseen_non_ortho_high_outliers",
        "ood_type1_inverted_extrinsic_keys",
        "ood_type2_frd_frame_flip",
        "ood_type2_frd_plus_inverted_keys",
    ]
    ood_backflow_profiles = [
        "ood_type1_inverted_extrinsic_keys",
        "ood_type2_frd_frame_flip",
        "ood_type2_frd_plus_inverted_keys",
    ]

    rng = np.random.default_rng(seed)

    train_tasks = [
        _build_single_task(
            rec,
            sample_id=f"t1_train_{idx:02d}_{rec.scene_name}_{rec.camera_channel.lower()}",
            split="train",
            fault_profile=profile,
            rng=rng,
        )
        for idx, (rec, profile) in enumerate(
            _select_records_for_profiles(
                records_by_scene, train_scenes, train_profiles, camera_offset=0
            ),
            start=1,
        )
    ]

    holdout_tasks = [
        _build_single_task(
            rec,
            sample_id=f"t1_holdout_{idx:02d}_{rec.scene_name}_{rec.camera_channel.lower()}",
            split="holdout",
            fault_profile=profile,
            rng=rng,
        )
        for idx, (rec, profile) in enumerate(
            _select_records_for_profiles(
                records_by_scene, holdout_scenes, holdout_profiles, camera_offset=1
            ),
            start=1,
        )
    ]

    ood_backflow_tasks = [
        _build_single_task(
            rec,
            sample_id=f"t1_oodbf_{idx:02d}_{rec.scene_name}_{rec.camera_channel.lower()}",
            split="ood_backflow",
            fault_profile=profile,
            rng=rng,
        )
        for idx, (rec, profile) in enumerate(
            _select_records_for_profiles(
                records_by_scene, ood_scenes, ood_backflow_profiles, camera_offset=3
            ),
            start=1,
        )
    ]

    benchmark = Track1Benchmark(
        train_tasks=train_tasks,
        holdout_tasks=holdout_tasks,
        ood_backflow_tasks=ood_backflow_tasks,
    )

    # Hard runtime invariant assertions: zero scene_token or sample_id leakage across splits.
    assert benchmark.train_scene_tokens.isdisjoint(benchmark.holdout_scene_tokens)
    assert benchmark.train_scene_tokens.isdisjoint(benchmark.ood_backflow_scene_tokens)
    assert benchmark.holdout_scene_tokens.isdisjoint(benchmark.ood_backflow_scene_tokens)

    all_ids = (
        benchmark.train_sample_ids
        + benchmark.holdout_sample_ids
        + benchmark.ood_backflow_sample_ids
    )
    assert len(all_ids) == len(set(all_ids))

    return benchmark
