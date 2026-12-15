# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Zero-API end-to-end unit tests for Track 1 (nuScenes-mini calibration)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from phys_harness.audit import HarnessAuditor
from phys_harness.flywheel import FlywheelController
from tracks.track1_nuscenes_calib.baseline_harness import adapt_calibration as baseline_adapt
from tracks.track1_nuscenes_calib.data_loader import (
    NUSCENES_CAMERAS,
    build_schema_fixture,
    invert_se3,
    load_nuscenes_mini,
    quat_wxyz_to_rotation_matrix,
    rotation_matrix_to_quat_wxyz,
)
from tracks.track1_nuscenes_calib.dataset import build_track1_benchmark
from tracks.track1_nuscenes_calib.run_benchmark import (
    TRACK1_ALLOWED_MODULES,
    build_synthetic_contract_input,
    evaluate_callable_on_tasks,
    load_adapt_fn_from_file,
    make_oracle_prediction,
    validate_contract_output,
)
from tracks.track1_nuscenes_calib.verifier import NuScenesCalibVerifier

INDUSTRIAL_REFERENCE_SOLVER_SOURCE = '''"""Industrial calibration solver (OpenCV RANSAC + SciPy)."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def _normalize_timestamp_s(raw_task: dict[str, Any]) -> float:
    ts = float(raw_task["timestamp"])
    unit = str(raw_task.get("timestamp_unit", "")).strip().lower()
    if unit == "us":
        return ts * 1e-6
    if unit == "ms":
        return ts * 1e-3
    if unit == "s":
        return ts
    if abs(ts) > 1e14:
        return ts * 1e-6
    if abs(ts) > 1e11:
        return ts * 1e-3
    return ts


def _sanitize_distortion(raw_dist: Any) -> np.ndarray:
    arr = np.asarray(raw_dist if raw_dist is not None else [0.0] * 5, dtype=np.float64).reshape(-1)
    if arr.size < 5 or not bool(np.all(np.isfinite(arr))):
        return np.zeros(5, dtype=np.float64)
    return arr


def _project_so3(mat: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(mat)
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _parse_quat_matrix(quat: Any, order: str) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    if order.lower() == "wxyz":
        q_xyzw = np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)
    else:
        q_xyzw = q
    return Rotation.from_quat(q_xyzw).as_matrix()


def _parse_initial_extrinsic(raw_task: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    unit_scale = 1e-3 if str(raw_task.get("translation_unit", "m")).lower() == "mm" else 1.0

    if "extrinsic_R" in raw_task and "extrinsic_t" in raw_task:
        r = _project_so3(np.asarray(raw_task["extrinsic_R"], dtype=np.float64).reshape(3, 3))
        t = np.asarray(raw_task["extrinsic_t"], dtype=np.float64).reshape(3) * unit_scale
        if str(raw_task.get("extrinsic_direction", "lidar_to_cam")).lower() == "cam_to_lidar":
            r_inv = r.T
            t_inv = -(r_inv @ t)
            r, t = r_inv, t_inv
        return r, t

    if "lidar_to_ego" in raw_task and "cam_to_ego" in raw_task:
        l_cfg = raw_task["lidar_to_ego"]
        c_cfg = raw_task["cam_to_ego"]
        l_scale = 1e-3 if str(l_cfg.get("translation_unit", "m")).lower() == "mm" else 1.0
        c_scale = 1e-3 if str(c_cfg.get("translation_unit", "m")).lower() == "mm" else 1.0
        r_le = _parse_quat_matrix(l_cfg["rotation"], str(l_cfg.get("quat_order", "wxyz")))
        t_le = np.asarray(l_cfg["translation"], dtype=np.float64).reshape(3) * l_scale
        r_ce = _parse_quat_matrix(c_cfg["rotation"], str(c_cfg.get("quat_order", "wxyz")))
        t_ce = np.asarray(c_cfg["translation"], dtype=np.float64).reshape(3) * c_scale
        r_lc = r_ce.T @ r_le
        t_lc = r_ce.T @ (t_le - t_ce)
        return _project_so3(r_lc), t_lc

    if "init_quat" in raw_task:
        r = _parse_quat_matrix(raw_task["init_quat"], str(raw_task.get("quat_order", "wxyz")))
    else:
        raw_r = np.asarray(raw_task.get("init_R", np.eye(3)), dtype=np.float64).reshape(3, 3)
        r = _project_so3(raw_r)
    raw_t = np.asarray(raw_task.get("init_t", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
    t = raw_t * unit_scale
    return r, t


def adapt_calibration(raw_task: dict[str, Any]) -> dict[str, Any]:
    k = np.asarray(raw_task["K"], dtype=np.float64).reshape(3, 3)
    dist = _sanitize_distortion(raw_task.get("distortion"))
    ts_s = _normalize_timestamp_s(raw_task)

    pts_3d = np.asarray(raw_task["points_3d"], dtype=np.float64).reshape(-1, 3)
    pts_2d = np.asarray(raw_task["points_2d"], dtype=np.float64).reshape(-1, 2)

    # Align FRD LiDAR coordinates back to standard FLU before solving.
    lidar_frame = str(raw_task.get("lidar_frame", "FLU")).upper()
    if lidar_frame == "FRD":
        frd_to_flu = np.diag([1.0, -1.0, -1.0])
        pts_3d = (frd_to_flu @ pts_3d.T).T

    r_init, t_init = _parse_initial_extrinsic(raw_task)
    if lidar_frame == "FRD":
        r_init = _project_so3(r_init @ np.diag([1.0, -1.0, -1.0]))

    # Stage 1: OpenCV RANSAC PnP for outlier rejection.
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        objectPoints=pts_3d,
        imagePoints=pts_2d,
        cameraMatrix=k,
        distCoeffs=dist,
        iterationsCount=300,
        reprojectionError=6.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if ok and inliers is not None and len(inliers) >= 6:
        rvec_init = rvec.reshape(3)
        tvec_init = tvec.reshape(3)
        inlier_idx = inliers.reshape(-1)
        pts_3d_fit = pts_3d[inlier_idx]
        pts_2d_fit = pts_2d[inlier_idx]
    else:
        rvec_init, _ = cv2.Rodrigues(r_init)
        rvec_init = rvec_init.reshape(3)
        tvec_init = t_init.reshape(3)
        pts_3d_fit = pts_3d
        pts_2d_fit = pts_2d

    # Stage 2: SciPy robust nonlinear refinement with soft_l1 loss.
    def _residuals(params: np.ndarray) -> np.ndarray:
        rv = params[:3]
        tv = params[3:6]
        rot_m, _ = cv2.Rodrigues(rv)
        pts_c = (rot_m @ pts_3d_fit.T).T + tv
        z = np.maximum(pts_c[:, 2], 1e-6)
        proj = (k @ pts_c.T).T
        uv = proj[:, :2] / z[:, None]
        return (uv - pts_2d_fit).ravel()

    x0 = np.concatenate([rvec_init, tvec_init])
    opt = least_squares(_residuals, x0, method="trf", loss="soft_l1", f_scale=1.5)
    rot_final, _ = cv2.Rodrigues(opt.x[:3])
    rot_final = _project_so3(rot_final)
    t_final = opt.x[3:6].astype(np.float64)

    if not (math.isfinite(ts_s) and bool(np.all(np.isfinite(rot_final)))):
        raise ValueError("Non-finite calibration solution")

    return {
        "R": rot_final,
        "t": t_final,
        "K": k,
        "timestamp_s": float(ts_s),
        "distortion": dist,
    }
'''


WEAK_OLS_SOLVER_SOURCE = '''"""Non-robust OLS solver (loss='linear', no RANSAC)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares


def _normalize_timestamp_s(raw_task: dict[str, Any]) -> float:
    ts = float(raw_task["timestamp"])
    unit = str(raw_task.get("timestamp_unit", "")).strip().lower()
    if unit == "us":
        return ts * 1e-6
    if unit == "ms":
        return ts * 1e-3
    return ts


def adapt_calibration(raw_task: dict[str, Any]) -> dict[str, Any]:
    k = np.asarray(raw_task["K"], dtype=np.float64).reshape(3, 3)
    pts_3d = np.asarray(raw_task["points_3d"], dtype=np.float64).reshape(-1, 3)
    pts_2d = np.asarray(raw_task["points_2d"], dtype=np.float64).reshape(-1, 2)

    if str(raw_task.get("lidar_frame", "FLU")).upper() == "FRD":
        pts_3d = (np.diag([1.0, -1.0, -1.0]) @ pts_3d.T).T

    # Non-robust DLT/EPnP + pure L2 least_squares over ALL points including 20% outliers.
    _, rvec, tvec = cv2.solvePnP(
        pts_3d, pts_2d, k, np.zeros(5, dtype=np.float64), flags=cv2.SOLVEPNP_EPNP
    )

    def _residuals(params: np.ndarray) -> np.ndarray:
        rot_m, _ = cv2.Rodrigues(params[:3])
        pts_c = (rot_m @ pts_3d.T).T + params[3:6]
        z = np.maximum(pts_c[:, 2], 1e-6)
        proj = (k @ pts_c.T).T
        uv = proj[:, :2] / z[:, None]
        return (uv - pts_2d).ravel()

    x0 = np.concatenate([rvec.reshape(3), tvec.reshape(3)])
    opt = least_squares(_residuals, x0, method="trf", loss="linear")
    rot_final, _ = cv2.Rodrigues(opt.x[:3])
    u, _, vt = np.linalg.svd(rot_final)
    rot_final = u @ vt
    if np.linalg.det(rot_final) < 0.0:
        u[:, -1] *= -1.0
        rot_final = u @ vt

    return {
        "R": rot_final,
        "t": opt.x[3:6].astype(np.float64),
        "K": k,
        "timestamp_s": _normalize_timestamp_s(raw_task),
        "distortion": np.zeros(5, dtype=np.float64),
    }
'''


def test_schema_fixture_and_nuscenes_loader_rig_chain(tmp_path: Path) -> None:
    # Verify scalar-first Hamilton quaternion [w, x, y, z] matches exact 90-deg Z rotation.
    q_z90 = [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]
    rot_z90 = quat_wxyz_to_rotation_matrix(q_z90)
    expected_z90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(rot_z90, expected_z90, atol=1e-12)
    q_roundtrip = rotation_matrix_to_quat_wxyz(rot_z90)
    assert np.allclose(q_roundtrip, q_z90, atol=1e-12)

    # Build schema-identical offline fixture and parse via load_nuscenes_mini.
    data_root = build_schema_fixture(tmp_path / "mini_fixture", num_scenes=8, samples_per_scene=2)
    records = load_nuscenes_mini(data_root, max_samples_per_scene=2, num_points=84, seed=42)

    assert len(records) == 8 * 2 * len(NUSCENES_CAMERAS)
    seen_scenes = {r.scene_token for r in records}
    seen_cameras = {r.camera_channel for r in records}
    assert len(seen_scenes) == 8
    assert seen_cameras == set(NUSCENES_CAMERAS)

    for rec in records[:12]:
        expected_t = invert_se3(rec.cam_to_ego) @ rec.lidar_to_ego
        assert np.allclose(rec.lidar_to_cam, expected_t, atol=1e-12)
        rot = rec.lidar_to_cam[:3, :3]
        assert np.linalg.norm(rot.T @ rot - np.eye(3), ord="fro") < 1e-10
        assert abs(np.linalg.det(rot) - 1.0) < 1e-10
        assert rec.lidar_points_3d is not None
        assert rec.lidar_points_3d.shape == (84, 3)

    # Verify optional .pcd.bin real LiDAR extraction branch works when binary file exists.
    first = records[0]
    pcd_file = data_root / "samples" / "LIDAR_TOP" / f"{first.sample_token}.pcd.bin"
    pcd_file.parent.mkdir(parents=True, exist_ok=True)
    # Write 120 valid frustum points in 5-float nuScenes .pcd.bin format (x, y, z, intensity, ring).
    pts_xyz = first.lidar_points_3d
    assert pts_xyz is not None
    extra_cols = np.zeros((pts_xyz.shape[0], 2), dtype=np.float32)
    pcd_array = np.hstack([pts_xyz.astype(np.float32), extra_cols])
    pcd_array.tofile(str(pcd_file))

    reloaded = load_nuscenes_mini(data_root, max_samples_per_scene=1, num_points=60, seed=99)
    assert len(reloaded) == 8 * len(NUSCENES_CAMERAS)
    assert reloaded[0].lidar_points_3d is not None
    assert reloaded[0].lidar_points_3d.shape[0] == 60


def test_scene_level_zero_leakage_split_and_flywheel_guard(tmp_path: Path) -> None:
    data_root = build_schema_fixture(tmp_path / "mini_split", num_scenes=8, samples_per_scene=2)
    records = load_nuscenes_mini(data_root, max_samples_per_scene=2, num_points=84, seed=42)
    bench = build_track1_benchmark(records, seed=42)

    assert 6 <= len(bench.train_tasks) <= 8
    assert 5 <= len(bench.holdout_tasks) <= 6
    assert 2 <= len(bench.ood_backflow_tasks) <= 3

    # Strict pairwise disjointness of scene_tokens.
    assert bench.train_scene_tokens.isdisjoint(bench.holdout_scene_tokens)
    assert bench.train_scene_tokens.isdisjoint(bench.ood_backflow_scene_tokens)
    assert bench.holdout_scene_tokens.isdisjoint(bench.ood_backflow_scene_tokens)

    # Strict pairwise disjointness of sample_ids.
    train_ids = set(bench.train_sample_ids)
    holdout_ids = set(bench.holdout_sample_ids)
    ood_ids = set(bench.ood_backflow_sample_ids)
    assert train_ids.isdisjoint(holdout_ids)
    assert train_ids.isdisjoint(ood_ids)
    assert holdout_ids.isdisjoint(ood_ids)

    # Every task injects 15%-25% outliers.
    for task in bench.train_tasks + bench.holdout_tasks + bench.ood_backflow_tasks:
        ratio = float(task.ground_truth["outlier_ratio"])
        assert 0.14 <= ratio <= 0.27

    # FlywheelController must accept OOD Backflow IDs and raise ValueError on any Hold-out ID.
    flywheel = FlywheelController(
        track_name="track1_nuscenes_calib",
        sealed_holdout_ids=bench.holdout_sample_ids,
        patience=2,
    )
    added = flywheel.add_reflow_samples(bench.ood_backflow_sample_ids)
    assert added == bench.ood_backflow_sample_ids

    with pytest.raises(ValueError, match="Zero-leakage violation"):
        flywheel.add_reflow_samples([bench.holdout_sample_ids[0]])


def test_verifier_oracle_baseline_industrial_ref_and_weak_ols(tmp_path: Path) -> None:
    data_root = build_schema_fixture(tmp_path / "mini_eval", num_scenes=8, samples_per_scene=2)
    records = load_nuscenes_mini(data_root, max_samples_per_scene=2, num_points=84, seed=42)
    bench = build_track1_benchmark(records, seed=42)
    verifier = NuScenesCalibVerifier()
    all_tasks = bench.train_tasks + bench.holdout_tasks + bench.ood_backflow_tasks

    # 1. Ground-truth Oracle must score >= 0.99 and pass 100% of hard gates.
    oracle_report = verifier.evaluate_batch(
        "all_oracle",
        all_tasks,
        [make_oracle_prediction(t) for t in all_tasks],
        sample_ids=[t.sample_id for t in all_tasks],
    )
    assert oracle_report.pass_count == oracle_report.total_count
    assert oracle_report.mean_score >= 0.99

    # 2. Naive baseline must fail with score <= 0.20 under dirty configs + 20% outliers.
    baseline_report = evaluate_callable_on_tasks(
        verifier, "all_baseline", all_tasks, baseline_adapt
    )
    assert baseline_report.pass_count == 0
    assert baseline_report.mean_score <= 0.20
    assert all(res.score <= 0.20 for res in baseline_report.sample_results)

    # 3. Industrial reference solver (cv2.solvePnPRansac + scipy soft_l1) must pass:
    #    (a) HarnessAuditor AST whitelist + anti-cheat + synthetic contract check
    #    (b) ALL 5 hard gates with score >= 0.90 across Train, Hold-out (incl. OOD1/OOD2), & OOD.
    ref_path = tmp_path / "industrial_ref_harness.py"
    ref_path.write_text(INDUSTRIAL_REFERENCE_SOLVER_SOURCE, encoding="utf-8")

    auditor = HarnessAuditor(allowed_modules=TRACK1_ALLOWED_MODULES)
    audit_res = auditor.check_contract(
        ref_path,
        required_hooks=["adapt_calibration"],
        synthetic_inputs={"adapt_calibration": build_synthetic_contract_input()},
        protected_sample_ids=bench.holdout_sample_ids + bench.train_sample_ids,
        output_validator=validate_contract_output,
    )
    assert audit_res.passed is True, f"Unexpected audit failure: {audit_res.violations}"

    ref_fn = load_adapt_fn_from_file(ref_path)
    ref_report = evaluate_callable_on_tasks(verifier, "all_ref", all_tasks, ref_fn)
    assert ref_report.pass_count == ref_report.total_count, [
        (r.sample_id, [(g.name, g.passed, g.detail) for g in r.gate_results])
        for r in ref_report.sample_results
        if not r.passed
    ]
    assert ref_report.mean_score >= 0.90
    assert all(res.score >= 0.90 for res in ref_report.sample_results)

    # 4. Weak OLS solver ignoring 20% outliers must be strictly rejected (capped <= 0.20).
    weak_path = tmp_path / "weak_ols_harness.py"
    weak_path.write_text(WEAK_OLS_SOLVER_SOURCE, encoding="utf-8")
    weak_fn = load_adapt_fn_from_file(weak_path)
    weak_report = evaluate_callable_on_tasks(verifier, "all_weak_ols", all_tasks, weak_fn)
    assert weak_report.pass_count == 0
    assert weak_report.mean_score <= 0.20
    for res in weak_report.sample_results:
        assert res.score <= 0.20
        gate_map = {g.name: g.passed for g in res.gate_results}
        assert not (gate_map["G3_robust_reproj"] and gate_map["G4_extrinsic_pose"])


def test_run_benchmark_dry_run_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "dry_run_out"
    ws_dir = tmp_path / "dry_run_ws"
    repo_root = Path(__file__).resolve().parents[1]

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tracks.track1_nuscenes_calib.run_benchmark",
            "--use-fixture",
            "--mode",
            "dry-run",
            "--workspace-dir",
            str(ws_dir),
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "dry-run"
    assert payload["baseline_contract_audit"]["passed"] is True
    assert payload["baseline"]["train"]["mean_score"] <= 0.20
    assert payload["oracle"]["train"]["mean_score"] >= 0.99
    assert payload["oracle"]["holdout"]["mean_score"] >= 0.99
    assert (out_dir / "dry_run_summary.json").is_file()
