# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Two-stage robust physical hard-gate verifier for Track 1 multi-sensor calibration."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from phys_harness.protocol import GateCheckResult
from phys_harness.verifier import TwoStageHardGateVerifier, clamp
from tracks.track1_nuscenes_calib.dataset import CalibTask

REQUIRED_OUTPUT_KEYS: tuple[str, ...] = ("R", "t", "K", "timestamp_s", "distortion")


def geodesic_rotation_error_deg(rot_pred: np.ndarray, rot_gt: np.ndarray) -> float:
    """Compute geodesic SO(3) rotation error in degrees between two 3x3 rotation matrices."""
    rel = rot_pred.T @ rot_gt
    cos_val = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_val)))


def project_points_brown_conrady(
    points_3d: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
    intrinsic: np.ndarray,
    distortion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points to 2D image coordinates using pinhole + Brown-Conrady distortion."""
    pts_cam = (rot @ points_3d.T).T + trans
    z = pts_cam[:, 2]
    safe_z = np.where(np.abs(z) < 1e-9, 1e-9, z)
    x = pts_cam[:, 0] / safe_z
    y = pts_cam[:, 1] / safe_z

    d = np.zeros(5, dtype=np.float64)
    n_copy = min(5, distortion.size)
    d[:n_copy] = distortion.ravel()[:n_copy]
    k1, k2, p1, p2, k3 = d

    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    x_dist = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    y_dist = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

    fx = intrinsic[0, 0]
    fy = intrinsic[1, 1]
    skew = intrinsic[0, 1]
    cx = intrinsic[0, 2]
    cy = intrinsic[1, 2]
    u = fx * x_dist + skew * y_dist + cx
    v = fy * y_dist + cy
    return np.column_stack([u, v]), z


class NuScenesCalibVerifier(TwoStageHardGateVerifier):
    """Five-gate serial physical hard-gate verifier for nuScenes LiDAR-to-Camera calibration.

    Hard gates:
      1. ``G1_runtime_schema``: required keys present, valid shapes, finite values, valid K.
      2. ``G2_so3_manifold``: ``||R^T R - I||_F < 1e-5`` and ``|det(R) - 1| < 1e-5``.
      3. ``G3_robust_reproj``: median reprojection error on true inliers ``< 2.5 px``.
      4. ``G4_extrinsic_pose``: rotation error ``< 1.0 deg`` and translation error ``< 0.05 m``.
      5. ``G5_timestamp_unit``: ``|timestamp_s - timestamp_s_gt| < 1e-3 s``.
    """

    SO3_TOL: float = 1e-5
    MAX_REPROJ_PX: float = 2.5
    MAX_ROT_DEG: float = 1.0
    MAX_TRANS_M: float = 0.05
    MAX_TIMESTAMP_ERR_S: float = 1e-3

    @staticmethod
    def _extract_gt(sample: Any) -> dict[str, Any]:
        if isinstance(sample, CalibTask):
            return sample.ground_truth
        if isinstance(sample, dict) and "ground_truth" in sample:
            return sample["ground_truth"]
        if isinstance(sample, dict):
            return sample
        raise TypeError(f"Unsupported sample type for NuScenesCalibVerifier: {type(sample)}")

    def check_sample(
        self,
        sample: Any,
        prediction: Any,
    ) -> tuple[list[GateCheckResult], float, dict[str, float]]:
        gt = self._extract_gt(sample)
        rot_gt = np.asarray(gt["R"], dtype=np.float64).reshape(3, 3)
        t_gt = np.asarray(gt["t"], dtype=np.float64).reshape(3)
        k_gt = np.asarray(gt["K"], dtype=np.float64).reshape(3, 3)
        ts_gt = float(gt["timestamp_s"])

        # --- G1: Runtime schema, shapes, finiteness, and intrinsic preservation ---
        if not isinstance(prediction, dict):
            return (
                [
                    GateCheckResult(
                        name="G1_runtime_schema",
                        passed=False,
                        detail=f"Prediction must be a dict, got {type(prediction).__name__}",
                    ),
                    GateCheckResult(name="G2_so3_manifold", passed=False, detail="Skipped"),
                    GateCheckResult(name="G3_robust_reproj", passed=False, detail="Skipped"),
                    GateCheckResult(name="G4_extrinsic_pose", passed=False, detail="Skipped"),
                    GateCheckResult(name="G5_timestamp_unit", passed=False, detail="Skipped"),
                ],
                0.0,
                {},
            )

        missing = [k for k in REQUIRED_OUTPUT_KEYS if k not in prediction]
        if missing:
            return (
                [
                    GateCheckResult(
                        name="G1_runtime_schema",
                        passed=False,
                        detail=f"Missing output keys: {missing}",
                    ),
                    GateCheckResult(name="G2_so3_manifold", passed=False, detail="Skipped"),
                    GateCheckResult(name="G3_robust_reproj", passed=False, detail="Skipped"),
                    GateCheckResult(name="G4_extrinsic_pose", passed=False, detail="Skipped"),
                    GateCheckResult(name="G5_timestamp_unit", passed=False, detail="Skipped"),
                ],
                0.0,
                {},
            )

        try:
            rot_pred = np.asarray(prediction["R"], dtype=np.float64)
            t_pred = np.asarray(prediction["t"], dtype=np.float64)
            k_pred = np.asarray(prediction["K"], dtype=np.float64)
            dist_pred = np.asarray(prediction["distortion"], dtype=np.float64)
            ts_pred = float(prediction["timestamp_s"])
        except (TypeError, ValueError) as exc:
            return (
                [
                    GateCheckResult(
                        name="G1_runtime_schema",
                        passed=False,
                        detail=f"Failed numeric conversion: {exc}",
                    ),
                    GateCheckResult(name="G2_so3_manifold", passed=False, detail="Skipped"),
                    GateCheckResult(name="G3_robust_reproj", passed=False, detail="Skipped"),
                    GateCheckResult(name="G4_extrinsic_pose", passed=False, detail="Skipped"),
                    GateCheckResult(name="G5_timestamp_unit", passed=False, detail="Skipped"),
                ],
                0.0,
                {},
            )

        shape_ok = (
            rot_pred.shape == (3, 3)
            and t_pred.reshape(-1).shape == (3,)
            and k_pred.shape == (3, 3)
            and dist_pred.ndim == 1
            and dist_pred.size >= 4
        )
        finite_ok = (
            bool(np.all(np.isfinite(rot_pred)))
            and bool(np.all(np.isfinite(t_pred)))
            and bool(np.all(np.isfinite(k_pred)))
            and bool(np.all(np.isfinite(dist_pred)))
            and math.isfinite(ts_pred)
        )
        k_match_ok = bool(
            shape_ok and finite_ok and np.allclose(k_pred, k_gt, atol=1e-3, rtol=1e-4)
        )
        g1_passed = bool(shape_ok and finite_ok and k_match_ok)
        g1_detail = (
            "ok"
            if g1_passed
            else (
                f"shape_ok={shape_ok}, finite_ok={finite_ok}, k_match_ok={k_match_ok}"
            )
        )
        g1 = GateCheckResult(name="G1_runtime_schema", passed=g1_passed, detail=g1_detail)

        if not (shape_ok and finite_ok):
            return (
                [
                    g1,
                    GateCheckResult(name="G2_so3_manifold", passed=False, detail="Invalid input"),
                    GateCheckResult(name="G3_robust_reproj", passed=False, detail="Invalid input"),
                    GateCheckResult(name="G4_extrinsic_pose", passed=False, detail="Invalid input"),
                    GateCheckResult(name="G5_timestamp_unit", passed=False, detail="Invalid input"),
                ],
                0.0,
                {},
            )

        t_pred = t_pred.reshape(3)

        # --- G2: SO(3) manifold orthogonality and determinant ---
        ortho_err = float(np.linalg.norm(rot_pred.T @ rot_pred - np.eye(3), ord="fro"))
        det_err = abs(float(np.linalg.det(rot_pred)) - 1.0)
        so3_err = max(ortho_err, det_err)
        g2_passed = ortho_err < self.SO3_TOL and det_err < self.SO3_TOL
        g2 = GateCheckResult(
            name="G2_so3_manifold",
            passed=g2_passed,
            value=so3_err,
            threshold=self.SO3_TOL,
            detail=f"ortho_err={ortho_err:.2e}, det_err={det_err:.2e}",
        )

        # --- G3: Robust reprojection error on true inliers ---
        inlier_mask = np.asarray(gt["inlier_mask"], dtype=bool)
        pts_3d_inliers = np.asarray(gt["points_3d_gt"], dtype=np.float64)[inlier_mask]
        pts_2d_inliers_gt = np.asarray(gt["points_2d_gt"], dtype=np.float64)[inlier_mask]
        pts_2d_inliers_obs = np.asarray(gt["points_2d_obs"], dtype=np.float64)[inlier_mask]

        uv_pred, depths = project_points_brown_conrady(
            pts_3d_inliers, rot_pred, t_pred, k_pred, dist_pred
        )
        all_front = bool(np.all(depths > 0.1))
        per_pt_err_gt = np.linalg.norm(uv_pred - pts_2d_inliers_gt, axis=1)
        per_pt_err_obs = np.linalg.norm(uv_pred - pts_2d_inliers_obs, axis=1)
        reproj_median_px = float(np.median(per_pt_err_gt)) if all_front else float("inf")
        obs_reproj_median_px = float(np.median(per_pt_err_obs)) if all_front else float("inf")

        g3_passed = all_front and reproj_median_px < self.MAX_REPROJ_PX
        g3 = GateCheckResult(
            name="G3_robust_reproj",
            passed=g3_passed,
            value=reproj_median_px if math.isfinite(reproj_median_px) else 1e6,
            threshold=self.MAX_REPROJ_PX,
            detail=(
                f"inlier_median_px={reproj_median_px:.3f}, "
                f"obs_median_px={obs_reproj_median_px:.3f}, all_front={all_front}"
            ),
        )

        # --- G4: Extrinsic pose accuracy against ground truth T_lidar_to_cam ---
        rot_err_deg = geodesic_rotation_error_deg(rot_pred, rot_gt)
        trans_err_m = float(np.linalg.norm(t_pred - t_gt))
        g4_passed = rot_err_deg < self.MAX_ROT_DEG and trans_err_m < self.MAX_TRANS_M
        g4 = GateCheckResult(
            name="G4_extrinsic_pose",
            passed=g4_passed,
            value=max(rot_err_deg / self.MAX_ROT_DEG, trans_err_m / self.MAX_TRANS_M),
            threshold=1.0,
            detail=f"rot_err_deg={rot_err_deg:.4f}, trans_err_m={trans_err_m:.4f}",
        )

        # --- G5: Timestamp normalization accuracy ---
        ts_err_s = abs(ts_pred - ts_gt)
        g5_passed = ts_err_s < self.MAX_TIMESTAMP_ERR_S
        g5 = GateCheckResult(
            name="G5_timestamp_unit",
            passed=g5_passed,
            value=ts_err_s,
            threshold=self.MAX_TIMESTAMP_ERR_S,
            detail=f"ts_err_s={ts_err_s:.6f}",
        )

        # Smooth soft quality subscore in [0, 1] when all hard gates pass.
        reproj_q = clamp(1.0 - reproj_median_px / self.MAX_REPROJ_PX) if all_front else 0.0
        rot_q = clamp(1.0 - rot_err_deg / self.MAX_ROT_DEG)
        trans_q = clamp(1.0 - trans_err_m / self.MAX_TRANS_M)
        raw_subscore = 0.35 * reproj_q + 0.35 * rot_q + 0.30 * trans_q

        metrics = {
            "ortho_err": ortho_err,
            "det_err": det_err,
            "reproj_median_px": reproj_median_px if math.isfinite(reproj_median_px) else 1e6,
            "obs_reproj_median_px": (
                obs_reproj_median_px if math.isfinite(obs_reproj_median_px) else 1e6
            ),
            "rot_err_deg": rot_err_deg,
            "trans_err_m": trans_err_m,
            "ts_err_s": ts_err_s,
        }
        return [g1, g2, g3, g4, g5], raw_subscore, metrics
