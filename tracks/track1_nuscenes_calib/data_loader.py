# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Official nuScenes v1.0-mini JSON schema loader and schema-identical offline fixture."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

NUSCENES_CAMERAS: tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)


@dataclass(slots=True)
class NuScenesRigRecord:
    """Standardized multi-sensor calibration record for a (sample, camera) pair."""

    scene_token: str
    scene_name: str
    sample_token: str
    timestamp_us: int
    camera_channel: str
    camera_intrinsic: np.ndarray  # (3, 3) float64
    lidar_to_ego: np.ndarray  # (4, 4) float64
    cam_to_ego: np.ndarray  # (4, 4) float64
    lidar_to_cam: np.ndarray  # (4, 4) float64
    image_width: int = 1600
    image_height: int = 900
    lidar_points_3d: np.ndarray | None = None  # (N, 3) float64 in LIDAR_TOP frame
    points_source: str = "frustum_sampled"  # "real_pcd_bin" | "frustum_sampled"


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


def compute_lidar_to_cam(lidar_to_ego: np.ndarray, cam_to_ego: np.ndarray) -> np.ndarray:
    """Compute rigid transform T_lidar_to_cam = inv(T_cam_to_ego) @ T_lidar_to_ego."""
    return invert_se3(cam_to_ego) @ np.asarray(lidar_to_ego, dtype=np.float64)


def _sample_frustum_lidar_points(
    lidar_to_cam: np.ndarray,
    camera_intrinsic: np.ndarray,
    image_width: int,
    image_height: int,
    num_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample well-conditioned 3D points in camera forward frustum, expressed in LIDAR_TOP frame."""
    margin_x = max(60.0, 0.08 * image_width)
    margin_y = max(45.0, 0.08 * image_height)
    u = rng.uniform(margin_x, image_width - margin_x, size=num_points)
    v = rng.uniform(margin_y, image_height - margin_y, size=num_points)
    depth = rng.uniform(4.5, 38.0, size=num_points)

    k_inv = np.linalg.inv(camera_intrinsic)
    pixels_h = np.stack([u, v, np.ones_like(u)], axis=1)  # (N, 3)
    rays_cam = (k_inv @ pixels_h.T).T
    pts_cam = rays_cam * depth[:, None]

    cam_to_lidar = invert_se3(lidar_to_cam)
    pts_lidar = (cam_to_lidar[:3, :3] @ pts_cam.T).T + cam_to_lidar[:3, 3]
    return pts_lidar.astype(np.float64)


def _extract_real_lidar_points_in_frustum(
    pcd_path: Path,
    lidar_to_cam: np.ndarray,
    camera_intrinsic: np.ndarray,
    image_width: int,
    image_height: int,
    num_points: int,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Extract real nuScenes .pcd.bin 3D points lying inside the camera forward frustum."""
    if not pcd_path.is_file():
        return None
    raw = np.fromfile(str(pcd_path), dtype=np.float32)
    if raw.size < 5 or raw.size % 5 != 0:
        return None
    pts_lidar = raw.reshape(-1, 5)[:, :3].astype(np.float64)
    finite_mask = np.all(np.isfinite(pts_lidar), axis=1)
    pts_lidar = pts_lidar[finite_mask]
    if pts_lidar.shape[0] == 0:
        return None

    pts_cam = (lidar_to_cam[:3, :3] @ pts_lidar.T).T + lidar_to_cam[:3, 3]
    depth = pts_cam[:, 2]
    valid = (depth > 2.5) & (depth < 55.0)
    if not np.any(valid):
        return None

    pts_lidar_v = pts_lidar[valid]
    pts_cam_v = pts_cam[valid]
    proj = (camera_intrinsic @ pts_cam_v.T).T
    uv = proj[:, :2] / proj[:, 2:3]
    in_img = (
        (uv[:, 0] >= 40.0)
        & (uv[:, 0] <= image_width - 40.0)
        & (uv[:, 1] >= 40.0)
        & (uv[:, 1] <= image_height - 40.0)
    )
    pts_in = pts_lidar_v[in_img]
    if pts_in.shape[0] < max(24, num_points // 2):
        return None
    if pts_in.shape[0] > num_points:
        indices = rng.choice(pts_in.shape[0], size=num_points, replace=False)
        pts_in = pts_in[indices]
    return pts_in.astype(np.float64)


def _load_json_table(meta_dir: Path, filename: str) -> list[dict[str, Any]]:
    path = meta_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required nuScenes table not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {path}")
    return data


def load_nuscenes_mini(
    data_root: Path | str,
    *,
    max_samples_per_scene: int = 2,
    num_points: int = 84,
    seed: int = 42,
) -> list[NuScenesRigRecord]:
    """Parse official nuScenes v1.0-mini JSON tables into standardized NuScenesRigRecord items.

    Supports either:
      - ``data_root`` containing a ``v1.0-mini/`` metadata directory (and optional ``samples/``), or
      - ``data_root`` pointing directly to ``v1.0-mini/``.
    """
    root = Path(data_root)
    if (root / "v1.0-mini" / "sensor.json").is_file():
        meta_dir = root / "v1.0-mini"
        asset_root = root
    elif (root / "sensor.json").is_file():
        meta_dir = root
        asset_root = root.parent
    else:
        raise FileNotFoundError(
            f"Could not find nuScenes v1.0-mini JSON metadata under '{root}'."
        )

    sensors = {row["token"]: row for row in _load_json_table(meta_dir, "sensor.json")}
    calib_sensors = {
        row["token"]: row for row in _load_json_table(meta_dir, "calibrated_sensor.json")
    }
    scenes = {row["token"]: row for row in _load_json_table(meta_dir, "scene.json")}
    samples = {row["token"]: row for row in _load_json_table(meta_dir, "sample.json")}
    sample_data_rows = _load_json_table(meta_dir, "sample_data.json")

    # Group keyframe sample_data by (sample_token, channel).
    keyframe_by_sample: dict[str, dict[str, dict[str, Any]]] = {}
    for sd in sample_data_rows:
        if not sd.get("is_key_frame", False):
            continue
        cs = calib_sensors.get(sd["calibrated_sensor_token"])
        if cs is None:
            continue
        sensor = sensors.get(cs["sensor_token"])
        if sensor is None:
            continue
        channel = str(sensor["channel"])
        sample_tok = str(sd["sample_token"])
        keyframe_by_sample.setdefault(sample_tok, {})[channel] = sd

    # Group samples per scene deterministically.
    samples_by_scene: dict[str, list[dict[str, Any]]] = {}
    for sample in samples.values():
        samples_by_scene.setdefault(str(sample["scene_token"]), []).append(sample)

    rng = np.random.default_rng(seed)
    records: list[NuScenesRigRecord] = []

    ordered_scenes = sorted(scenes.values(), key=lambda s: (str(s["name"]), str(s["token"])))
    for scene in ordered_scenes:
        scene_tok = str(scene["token"])
        scene_name = str(scene["name"])
        scene_samples = sorted(
            samples_by_scene.get(scene_tok, []),
            key=lambda s: (int(s["timestamp"]), str(s["token"])),
        )[:max_samples_per_scene]

        for sample in scene_samples:
            sample_tok = str(sample["token"])
            channels = keyframe_by_sample.get(sample_tok, {})
            lidar_sd = channels.get("LIDAR_TOP")
            if lidar_sd is None:
                continue

            lidar_cs = calib_sensors[lidar_sd["calibrated_sensor_token"]]
            t_lidar_to_ego = pose_to_matrix(lidar_cs["rotation"], lidar_cs["translation"])
            lidar_pcd_path = asset_root / str(lidar_sd.get("filename", ""))

            for cam_channel in NUSCENES_CAMERAS:
                cam_sd = channels.get(cam_channel)
                if cam_sd is None:
                    continue
                cam_cs = calib_sensors[cam_sd["calibrated_sensor_token"]]
                t_cam_to_ego = pose_to_matrix(cam_cs["rotation"], cam_cs["translation"])
                t_lidar_to_cam = compute_lidar_to_cam(t_lidar_to_ego, t_cam_to_ego)
                intrinsic = np.asarray(cam_cs["camera_intrinsic"], dtype=np.float64).reshape(3, 3)
                width = int(cam_sd.get("width") or 1600)
                height = int(cam_sd.get("height") or 900)

                pts_3d = _extract_real_lidar_points_in_frustum(
                    lidar_pcd_path,
                    t_lidar_to_cam,
                    intrinsic,
                    width,
                    height,
                    num_points,
                    rng,
                )
                points_source = "real_pcd_bin"
                if pts_3d is None:
                    points_source = "frustum_sampled"
                    pts_3d = _sample_frustum_lidar_points(
                        t_lidar_to_cam,
                        intrinsic,
                        width,
                        height,
                        num_points,
                        rng,
                    )

                records.append(
                    NuScenesRigRecord(
                        scene_token=scene_tok,
                        scene_name=scene_name,
                        sample_token=sample_tok,
                        timestamp_us=int(cam_sd.get("timestamp", sample["timestamp"])),
                        camera_channel=cam_channel,
                        camera_intrinsic=intrinsic,
                        lidar_to_ego=t_lidar_to_ego,
                        cam_to_ego=t_cam_to_ego,
                        lidar_to_cam=t_lidar_to_cam,
                        image_width=width,
                        image_height=height,
                        lidar_points_3d=pts_3d,
                        points_source=points_source,
                    )
                )

    return records


def _euler_xyz_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _camera_nominal_pose_in_ego(channel: str) -> tuple[np.ndarray, np.ndarray]:
    """Realistic passenger-vehicle camera extrinsics (cam->ego) matching nuScenes conventions."""
    # Ego frame: X forward, Y left, Z up. Camera optical frame: X right, Y down, Z forward.
    specs: dict[str, tuple[float, list[float]]] = {
        "CAM_FRONT": (0.0, [1.70, 0.015, 1.51]),
        "CAM_FRONT_LEFT": (math.radians(55.0), [1.52, 0.49, 1.51]),
        "CAM_FRONT_RIGHT": (math.radians(-55.0), [1.55, -0.49, 1.51]),
        "CAM_BACK": (math.radians(180.0), [0.03, 0.01, 1.58]),
        "CAM_BACK_LEFT": (math.radians(110.0), [1.03, 0.49, 1.55]),
        "CAM_BACK_RIGHT": (math.radians(-110.0), [1.01, -0.48, 1.55]),
    }
    yaw, trans = specs[channel]
    z_axis_ego = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
    x_axis_ego = np.array([math.sin(yaw), -math.cos(yaw), 0.0], dtype=np.float64)
    y_axis_ego = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    rot_cam_to_ego = np.column_stack([x_axis_ego, y_axis_ego, z_axis_ego])
    return rot_cam_to_ego, np.array(trans, dtype=np.float64)


def build_schema_fixture(
    tmp_dir: Path | str,
    *,
    num_scenes: int = 8,
    samples_per_scene: int = 2,
    seed: int = 123,
) -> Path:
    """Create a schema-identical offline nuScenes v1.0-mini JSON fixture directory.

    Produces official JSON tables (sensor, calibrated_sensor, scene, sample, sample_data)
    spanning ``num_scenes`` independent scenes (>= 6) and all 6 surround cameras + LIDAR_TOP
    with realistic production vehicle extrinsics and intrinsics.
    """
    if num_scenes < 6:
        raise ValueError("num_scenes must be >= 6 for strict 3-way scene-level splitting.")

    root = Path(tmp_dir)
    meta_dir = root / "v1.0-mini"
    meta_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    sensor_rows: list[dict[str, Any]] = []
    sensor_tokens: dict[str, str] = {}

    lidar_sensor_tok = "sensor_lidar_top_0001"
    sensor_tokens["LIDAR_TOP"] = lidar_sensor_tok
    sensor_rows.append(
        {
            "token": lidar_sensor_tok,
            "channel": "LIDAR_TOP",
            "modality": "lidar",
        }
    )

    for idx, ch in enumerate(NUSCENES_CAMERAS, start=1):
        tok = f"sensor_cam_{idx:04d}_{ch.lower()}"
        sensor_tokens[ch] = tok
        sensor_rows.append(
            {
                "token": tok,
                "channel": ch,
                "modality": "camera",
            }
        )

    calibrated_sensor_rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    sample_data_rows: list[dict[str, Any]] = []

    base_timestamp_us = 1_532_402_927_647_951

    for s_idx in range(num_scenes):
        scene_tok = f"scene_tok_{s_idx + 1:04d}"
        scene_name = f"scene-{s_idx + 1:04d}"

        # Per-scene vehicle mounting calibration (slight real-world fleet differences).
        lidar_rot = _euler_xyz_matrix(
            roll=float(rng.uniform(-0.02, 0.02)),
            pitch=float(rng.uniform(-0.02, 0.02)),
            yaw=float(-math.pi / 2.0 + rng.uniform(-0.03, 0.03)),
        )
        lidar_trans = np.array([0.94, 0.0, 1.84], dtype=np.float64) + rng.uniform(
            -0.03, 0.03, size=3
        )
        lidar_cs_tok = f"cs_{scene_tok}_lidar_top"
        calibrated_sensor_rows.append(
            {
                "token": lidar_cs_tok,
                "sensor_token": lidar_sensor_tok,
                "translation": [float(v) for v in lidar_trans],
                "rotation": rotation_matrix_to_quat_wxyz(lidar_rot),
                "camera_intrinsic": [],
            }
        )

        cam_cs_tokens: dict[str, str] = {}
        for ch in NUSCENES_CAMERAS:
            nom_rot, nom_trans = _camera_nominal_pose_in_ego(ch)
            jitter_rot = _euler_xyz_matrix(
                roll=float(rng.uniform(-0.035, 0.035)),
                pitch=float(rng.uniform(-0.035, 0.035)),
                yaw=float(rng.uniform(-0.045, 0.045)),
            )
            cam_rot = jitter_rot @ nom_rot
            cam_trans = nom_trans + rng.uniform(-0.04, 0.04, size=3)

            fx = float(1266.4 + rng.uniform(-12.0, 12.0))
            fy = float(1266.4 + rng.uniform(-12.0, 12.0))
            cx = float(816.3 + rng.uniform(-15.0, 15.0))
            cy = float(491.5 + rng.uniform(-12.0, 12.0))
            intrinsic = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]

            cs_tok = f"cs_{scene_tok}_{ch.lower()}"
            cam_cs_tokens[ch] = cs_tok
            calibrated_sensor_rows.append(
                {
                    "token": cs_tok,
                    "sensor_token": sensor_tokens[ch],
                    "translation": [float(v) for v in cam_trans],
                    "rotation": rotation_matrix_to_quat_wxyz(cam_rot),
                    "camera_intrinsic": intrinsic,
                }
            )

        sample_tokens_in_scene: list[str] = []
        for k_idx in range(samples_per_scene):
            sample_tok = f"sample_{s_idx + 1:04d}_{k_idx + 1:02d}"
            sample_tokens_in_scene.append(sample_tok)
            ts_us = base_timestamp_us + s_idx * 25_000_000 + k_idx * 500_000

            sample_rows.append(
                {
                    "token": sample_tok,
                    "timestamp": ts_us,
                    "scene_token": scene_tok,
                    "prev": sample_tokens_in_scene[k_idx - 1] if k_idx > 0 else "",
                    "next": "",
                }
            )
            if k_idx > 0:
                sample_rows[-2]["next"] = sample_tok

            # LIDAR_TOP keyframe sample_data
            sample_data_rows.append(
                {
                    "token": f"sd_{sample_tok}_lidar_top",
                    "sample_token": sample_tok,
                    "ego_pose_token": f"ego_{sample_tok}",
                    "calibrated_sensor_token": lidar_cs_tok,
                    "timestamp": ts_us,
                    "fileformat": "pcd",
                    "is_key_frame": True,
                    "height": 0,
                    "width": 0,
                    "filename": f"samples/LIDAR_TOP/{sample_tok}.pcd.bin",
                    "prev": "",
                    "next": "",
                }
            )

            # 6 camera keyframe sample_data
            for c_idx, ch in enumerate(NUSCENES_CAMERAS):
                sample_data_rows.append(
                    {
                        "token": f"sd_{sample_tok}_{ch.lower()}",
                        "sample_token": sample_tok,
                        "ego_pose_token": f"ego_{sample_tok}",
                        "calibrated_sensor_token": cam_cs_tokens[ch],
                        "timestamp": ts_us + c_idx * 100,
                        "fileformat": "jpg",
                        "is_key_frame": True,
                        "height": 900,
                        "width": 1600,
                        "filename": f"samples/{ch}/{sample_tok}.jpg",
                        "prev": "",
                        "next": "",
                    }
                )

        scene_rows.append(
            {
                "token": scene_tok,
                "log_token": f"log_{s_idx + 1:04d}",
                "nbr_samples": samples_per_scene,
                "first_sample_token": sample_tokens_in_scene[0],
                "last_sample_token": sample_tokens_in_scene[-1],
                "name": scene_name,
                "description": f"Offline schema-identical calibration scene {s_idx + 1}",
            }
        )

    tables = {
        "sensor.json": sensor_rows,
        "calibrated_sensor.json": calibrated_sensor_rows,
        "scene.json": scene_rows,
        "sample.json": sample_rows,
        "sample_data.json": sample_data_rows,
    }
    for filename, payload in tables.items():
        (meta_dir / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return root
