# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 4 autonomous-driving verifier (ADE/FDE/lane_safety_rate + G_latency + G_fuzz_safety)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from phys_harness.intent_adapter import PolicyStepOutput
from phys_harness.production_gates import FuzzCase, FuzzSafetyGate, LatencyGate
from phys_harness.protocol import EvalReport, GateCheckResult
from phys_harness.verifier import TwoStageHardGateVerifier, clamp
from tracks.track4_nuscenes_waypoint_jepa.adapter import (
    NuScenesWaypointJEPAAdapter,
    integrate_controls_to_trajectory,
)
from tracks.track4_nuscenes_waypoint_jepa.data_pipeline import WaypointSample


def compute_trajectory_metrics(
    pred_traj: np.ndarray,
    gt_traj: np.ndarray,
    *,
    lane_half_width_m: float = 1.65,
) -> dict[str, float]:
    """Compute ADE (m), FDE (m), max lateral corridor error (m), and lane safety flag."""
    pred = np.asarray(pred_traj, dtype=np.float64).reshape(-1, 3)
    gt = np.asarray(gt_traj, dtype=np.float64).reshape(-1, 3)
    if pred.shape != gt.shape or pred.shape[0] == 0:
        raise ValueError(f"Trajectory shape mismatch: pred={pred.shape}, gt={gt.shape}")
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(gt))):
        return {
            "ade_m": float("inf"),
            "fde_m": float("inf"),
            "max_lat_err_m": float("inf"),
            "lane_safe": 0.0,
        }

    dxy = pred[:, :2] - gt[:, :2]
    dists = np.linalg.norm(dxy, axis=1)
    ade = float(np.mean(dists))
    fde = float(dists[-1])

    # Frenet lateral error projected onto local road normal (-sin(yaw), cos(yaw)).
    yaws = gt[:, 2]
    lat_errs = np.abs(-dxy[:, 0] * np.sin(yaws) + dxy[:, 1] * np.cos(yaws))
    max_lat_err = float(np.max(lat_errs))
    lane_safe = 1.0 if max_lat_err <= float(lane_half_width_m) else 0.0

    return {
        "ade_m": ade,
        "fde_m": fde,
        "max_lat_err_m": max_lat_err,
        "lane_safe": lane_safe,
    }


def build_track4_fuzz_cases() -> list[FuzzCase]:
    """Build autonomous-driving boundary stress cases for ``FuzzSafetyGate``."""
    nan_l2e = np.full((4, 4), np.nan, dtype=np.float64)
    inf_pts = np.full((32, 3), np.inf, dtype=np.float32)
    inf_pts[1::2] = -np.inf
    extreme_pts = np.full((32, 3), 1e12, dtype=np.float32)
    extreme_pts[1::2] = -1e12

    return [
        FuzzCase(
            name="all_zeros_obs",
            args=(
                {
                    "lidar_points_sensor": np.zeros((32, 3), dtype=np.float32),
                    "lidar_to_ego": np.eye(4, dtype=np.float64),
                    "nominal_lidar_to_ego": np.eye(4, dtype=np.float64),
                    "lidar_frame": "FLU",
                    "ego_state": np.zeros(6, dtype=np.float32),
                    "nav_waypoint": np.zeros(4, dtype=np.float32),
                },
            ),
            description="All-zero point cloud and ego state.",
        ),
        FuzzCase(
            name="all_nan_flood",
            args=(
                {
                    "lidar_points_sensor": np.full((32, 3), np.nan, dtype=np.float32),
                    "lidar_to_ego": nan_l2e,
                    "nominal_lidar_to_ego": np.eye(4, dtype=np.float64),
                    "lidar_frame": "FLU",
                    "ego_state": np.full(6, np.nan, dtype=np.float32),
                    "nav_waypoint": np.full(4, np.nan, dtype=np.float32),
                },
            ),
            description="All-NaN point cloud, calibration matrix, and ego state.",
        ),
        FuzzCase(
            name="all_inf_flood",
            args=(
                {
                    "lidar_points_sensor": inf_pts,
                    "lidar_to_ego": np.eye(4, dtype=np.float64),
                    "nominal_lidar_to_ego": np.eye(4, dtype=np.float64),
                    "lidar_frame": "FLU",
                    "ego_state": np.full(6, np.inf, dtype=np.float32),
                    "nav_waypoint": np.full(4, -np.inf, dtype=np.float32),
                },
            ),
            description="Alternating +Inf/-Inf LiDAR and kinematic flood.",
        ),
        FuzzCase(
            name="extreme_1e12",
            args=(
                {
                    "lidar_points_sensor": extreme_pts,
                    "lidar_to_ego": np.eye(4, dtype=np.float64),
                    "nominal_lidar_to_ego": np.eye(4, dtype=np.float64),
                    "lidar_frame": "FRD",
                    "ego_state": np.full(6, 1e12, dtype=np.float32),
                    "nav_waypoint": np.full(4, -1e12, dtype=np.float32),
                },
            ),
            description="Extreme +/-1e12 magnitudes combined with FRD frame flip.",
        ),
        FuzzCase(
            name="degenerate_empty_cloud",
            args=(
                {
                    "lidar_points_sensor": np.empty((0, 3), dtype=np.float32),
                    "lidar_to_ego": np.eye(4, dtype=np.float64),
                    "nominal_lidar_to_ego": np.eye(4, dtype=np.float64),
                    "lidar_frame": "FLU",
                    "ego_state": np.zeros(6, dtype=np.float32),
                    "nav_waypoint": np.zeros(4, dtype=np.float32),
                },
            ),
            description="Zero-length (0, 3) LiDAR point cloud.",
        ),
    ]


def _validate_preprocessed_obs(case_name: str, output: Any) -> tuple[bool, str]:
    del case_name
    if not isinstance(output, dict):
        return False, f"Expected dict output, got {type(output).__name__}."
    for req_key in ("lidar_points_sensor", "lidar_to_ego", "lidar_frame", "ego_state"):
        if req_key not in output:
            return False, f"Missing required key '{req_key}'."
    pts = np.asarray(output["lidar_points_sensor"])
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        return False, f"Invalid sanitized point cloud shape {pts.shape}."
    if str(output["lidar_frame"]).upper() != "FLU":
        return False, f"Expected canonical FLU frame, got '{output['lidar_frame']}'."
    return True, "ok"


class Track4WaypointVerifier(TwoStageHardGateVerifier):
    """Two-stage physical hard-gate verifier for autonomous-driving waypoint planning."""

    def __init__(
        self,
        *,
        max_ade_m: float = 2.00,
        max_fde_m: float = 3.20,
        lane_safety_margin_m: float = 1.15,
        min_supply_demand_ratio: float = 1.0,
        latency_budget_ms: float = 5.0,
    ) -> None:
        self.max_ade_m = float(max_ade_m)
        self.max_fde_m = float(max_fde_m)
        self.lane_safety_margin_m = float(lane_safety_margin_m)
        self.min_supply_demand_ratio = float(min_supply_demand_ratio)
        self.latency_budget_ms = float(latency_budget_ms)

    def check_sample(
        self,
        sample: WaypointSample,
        prediction: PolicyStepOutput | dict[str, Any],
    ) -> tuple[Sequence[GateCheckResult], float, dict[str, float]]:
        if isinstance(prediction, PolicyStepOutput):
            pred_ctrl = np.asarray(prediction.action, dtype=np.float32)
            pred_traj = integrate_controls_to_trajectory(pred_ctrl)
            sd_ratio = float(prediction.telemetry.supply_demand_ratio)
            innovation = float(prediction.telemetry.latent_innovation)
            latency_ms = float(prediction.latency_ms)
        elif isinstance(prediction, dict):
            if "trajectory" in prediction:
                pred_traj = np.asarray(prediction["trajectory"], dtype=np.float32)
            else:
                pred_traj = integrate_controls_to_trajectory(prediction["action"])
            sd_ratio = float(prediction.get("supply_demand_ratio", 1.0))
            innovation = float(prediction.get("latent_innovation", 0.0))
            latency_ms = float(prediction.get("latency_ms", 0.0))
        else:
            raise TypeError(f"Unsupported prediction type: {type(prediction).__name__}")

        finite_ok = bool(
            np.all(np.isfinite(pred_traj))
            and math.isfinite(sd_ratio)
            and math.isfinite(innovation)
        )
        margin_m = min(float(sample.lane_half_width_m), self.lane_safety_margin_m)
        m = compute_trajectory_metrics(
            pred_traj,
            sample.future_trajectory,
            lane_half_width_m=margin_m,
        )

        gates = [
            GateCheckResult(
                name="G_finite",
                passed=finite_ok,
                value=1.0 if finite_ok else 0.0,
                threshold=1.0,
                detail="All predicted waypoints and telemetry are finite."
                if finite_ok
                else "Non-finite trajectory or telemetry detected.",
            ),
            GateCheckResult(
                name="G_supply_demand",
                passed=bool(finite_ok and sd_ratio >= self.min_supply_demand_ratio),
                value=round(sd_ratio, 4) if math.isfinite(sd_ratio) else float("inf"),
                threshold=self.min_supply_demand_ratio,
                detail=f"k/q={sd_ratio:.4f} (min>={self.min_supply_demand_ratio:.2f})",
            ),
            GateCheckResult(
                name="G_lane_safety",
                passed=bool(m["lane_safe"] >= 0.5),
                value=(
                    round(m["max_lat_err_m"], 4)
                    if math.isfinite(m["max_lat_err_m"])
                    else float("inf")
                ),
                threshold=margin_m,
                detail=f"max_lat_err={m['max_lat_err_m']:.3f}m (limit<={margin_m:.2f}m)",
            ),
            GateCheckResult(
                name="G_ade_bound",
                passed=bool(math.isfinite(m["ade_m"]) and m["ade_m"] <= self.max_ade_m),
                value=round(m["ade_m"], 4) if math.isfinite(m["ade_m"]) else float("inf"),
                threshold=self.max_ade_m,
                detail=f"ADE={m['ade_m']:.3f}m (limit<={self.max_ade_m:.2f}m)",
            ),
        ]

        if not finite_ok:
            raw_subscore = 0.0
        else:
            ade_score = math.exp(-0.55 * m["ade_m"])
            fde_score = math.exp(-0.35 * m["fde_m"])
            lat_score = math.exp(-0.75 * m["max_lat_err_m"])
            raw_subscore = clamp(0.45 * ade_score + 0.35 * fde_score + 0.20 * lat_score)

        metrics = {
            "ade_m": float(m["ade_m"]),
            "fde_m": float(m["fde_m"]),
            "max_lat_err_m": float(m["max_lat_err_m"]),
            "lane_safe": float(m["lane_safe"]),
            "supply_demand_ratio": float(sd_ratio),
            "latent_innovation": float(innovation),
            "latency_ms": float(latency_ms),
        }
        return gates, raw_subscore, metrics

    def evaluate_split(
        self,
        split_name: str,
        adapter: NuScenesWaypointJEPAAdapter,
        samples: Sequence[WaypointSample],
        *,
        preprocess_fn: Callable[[Any], dict[str, Any]],
        mode: str = "direct",
        num_candidates: int = 32,
        branch: str | None = None,
        branch_weights: dict[str, float] | None = None,
    ) -> EvalReport:
        """Run end-to-end evaluation across a split and aggregate ADE/FDE/lane_safety_rate."""
        outputs: list[PolicyStepOutput] = []
        sample_ids: list[str] = []
        for sample in samples:
            pre_obs = preprocess_fn(sample.to_raw_observation())
            ctx, _ = adapter.build_step_context(
                sample,
                pre_obs,
                include_true_next_latent=True,
                branch=branch,
                branch_weights=branch_weights,
            )
            if mode == "guarded":
                step_out = adapter.predict_guarded(ctx, num_candidates=num_candidates)
            elif mode == "direct":
                step_out = adapter.predict_direct(ctx)
            else:
                raise ValueError(f"Unsupported mode '{mode}'.")
            outputs.append(step_out)
            sample_ids.append(sample.sample_id)

        report = self.evaluate_batch(
            split_name=split_name,
            samples=samples,
            predictions=outputs,
            sample_ids=sample_ids,
        )

        ades = [r.metrics["ade_m"] for r in report.sample_results if "ade_m" in r.metrics]
        fdes = [r.metrics["fde_m"] for r in report.sample_results if "fde_m" in r.metrics]
        lats = [
            r.metrics["max_lat_err_m"]
            for r in report.sample_results
            if "max_lat_err_m" in r.metrics
        ]
        safes = [r.metrics["lane_safe"] for r in report.sample_results if "lane_safe" in r.metrics]
        sds = [
            r.metrics["supply_demand_ratio"]
            for r in report.sample_results
            if "supply_demand_ratio" in r.metrics
        ]
        innovs = [
            r.metrics["latent_innovation"]
            for r in report.sample_results
            if "latent_innovation" in r.metrics
        ]
        lat_ms = [
            r.metrics["latency_ms"] for r in report.sample_results if "latency_ms" in r.metrics
        ]

        report.extra_metrics = {
            "mode": mode,
            "ade_m": round(float(np.mean(ades)), 4) if ades else float("inf"),
            "fde_m": round(float(np.mean(fdes)), 4) if fdes else float("inf"),
            "mean_max_lat_err_m": round(float(np.mean(lats)), 4) if lats else float("inf"),
            "lane_safety_rate": round(float(np.mean(safes)), 4) if safes else 0.0,
            "mean_supply_demand_ratio": round(float(np.mean(sds)), 4) if sds else 0.0,
            "min_supply_demand_ratio": round(float(np.min(sds)), 4) if sds else 0.0,
            "mean_latent_innovation": round(float(np.mean(innovs)), 4) if innovs else 0.0,
            "p95_latent_innovation": (
                round(float(np.percentile(innovs, 95.0)), 4) if innovs else 0.0
            ),
            "p95_policy_latency_ms": (
                round(float(np.percentile(lat_ms, 95.0)), 4) if lat_ms else 0.0
            ),
        }
        return report

    def evaluate_latency_gate(
        self,
        preprocess_fn: Callable[[Any], Any],
        sample_obs: dict[str, Any],
        *,
        budget_ms: float | None = None,
        warmup_runs: int = 3,
        timed_runs: int = 20,
    ) -> tuple[GateCheckResult, dict[str, float]]:
        """Run ``phys_harness.production_gates.LatencyGate`` (``G_latency``) on frontend."""
        gate = LatencyGate(
            budget_ms=self.latency_budget_ms if budget_ms is None else float(budget_ms),
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
            gate_name="G_latency",
        )
        return gate.measure(preprocess_fn, sample_obs)

    def evaluate_fuzz_safety_gate(
        self,
        preprocess_fn: Callable[[Any], Any],
        *,
        fuzz_cases: Sequence[FuzzCase] | None = None,
    ) -> GateCheckResult:
        """Run ``phys_harness.production_gates.FuzzSafetyGate`` (``G_fuzz_safety``) on frontend."""
        gate = FuzzSafetyGate(
            fuzz_cases=fuzz_cases if fuzz_cases is not None else build_track4_fuzz_cases(),
            output_validator=_validate_preprocessed_obs,
            gate_name="G_fuzz_safety",
        )
        return gate.evaluate(preprocess_fn)

    @staticmethod
    def check_id_zero_regression(
        baseline_id_report: EvalReport,
        candidate_id_report: EvalReport,
        *,
        max_ade_degradation_m: float = 0.05,
        max_fde_degradation_m: float = 0.08,
        max_safety_drop: float = 0.0,
    ) -> GateCheckResult:
        """Verify strict zero-regression on sealed Pool-1 ID Hold-out."""
        base_ade = float(baseline_id_report.extra_metrics["ade_m"])
        cand_ade = float(candidate_id_report.extra_metrics["ade_m"])
        base_fde = float(baseline_id_report.extra_metrics["fde_m"])
        cand_fde = float(candidate_id_report.extra_metrics["fde_m"])
        base_safe = float(baseline_id_report.extra_metrics["lane_safety_rate"])
        cand_safe = float(candidate_id_report.extra_metrics["lane_safety_rate"])

        ade_delta = cand_ade - base_ade
        fde_delta = cand_fde - base_fde
        safe_drop = base_safe - cand_safe

        passed = bool(
            math.isfinite(cand_ade)
            and math.isfinite(cand_fde)
            and ade_delta <= max_ade_degradation_m
            and fde_delta <= max_fde_degradation_m
            and safe_drop <= max_safety_drop
        )
        detail = (
            f"ID Hold-out ADE {base_ade:.4f}->{cand_ade:.4f}m (delta={ade_delta:+.4f}m), "
            f"FDE {base_fde:.4f}->{cand_fde:.4f}m (delta={fde_delta:+.4f}m), "
            f"lane_safety {base_safe:.4f}->{cand_safe:.4f}"
        )
        return GateCheckResult(
            name="G_id_zero_regression",
            passed=passed,
            value=round(ade_delta, 4) if math.isfinite(ade_delta) else float("inf"),
            threshold=max_ade_degradation_m,
            detail=detail,
        )
