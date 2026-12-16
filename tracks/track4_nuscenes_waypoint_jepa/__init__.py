# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 4 (Lane C): nuScenes-mini geometric exoskeleton x waypoint-intent JEPA convergence."""

from tracks.track4_nuscenes_waypoint_jepa.adapter import (
    NuScenesWaypointJEPAAdapter,
    WetDynamicsResidualBranch,
    integrate_controls_to_trajectory,
)
from tracks.track4_nuscenes_waypoint_jepa.baseline_harness import (
    preprocess_observation,
    preprocess_observation_baseline,
    preprocess_observation_exoskeleton,
)
from tracks.track4_nuscenes_waypoint_jepa.data_pipeline import (
    PERTURBATION_CLEAN,
    PERTURBATION_GEO_FRD_FLIP,
    PERTURBATION_GEO_YAW_DRIFT,
    PERTURBATION_VEH_DYN_UNDERSTEER,
    Track4SplitBundle,
    WaypointSample,
    apply_geo_extrinsic_yaw_drift,
    apply_geo_frd_flip,
    apply_veh_dyn_understeer,
    build_waypoint_schema_fixture,
    extract_bev_features,
    load_fixture_waypoint_bundle,
    load_nuscenes_waypoint_dataset,
)
from tracks.track4_nuscenes_waypoint_jepa.slow_loop import (
    STRATEGY_CONTROLLED_RESIDUAL,
    STRATEGY_NAIVE_NO_REPLAY,
    WET_BRANCH_NAME,
    Track4WaypointSlowLoopExecutor,
    build_default_track4_recipes,
)
from tracks.track4_nuscenes_waypoint_jepa.verifier import (
    Track4WaypointVerifier,
    build_track4_fuzz_cases,
    compute_trajectory_metrics,
)

TRACK_ID = "track4_nuscenes_waypoint_jepa"
LANE = "Lane C"
KERNEL_CONTRACTS = (
    "phys_harness.IntentPolicyAdapter",
    "phys_harness.BlindDualRSIRouter",
    "phys_harness.EvolvableSlowLoopExecutor",
    "phys_harness.LatencyGate",
    "phys_harness.FuzzSafetyGate",
)

__all__ = [
    "KERNEL_CONTRACTS",
    "LANE",
    "NuScenesWaypointJEPAAdapter",
    "PERTURBATION_CLEAN",
    "PERTURBATION_GEO_FRD_FLIP",
    "PERTURBATION_GEO_YAW_DRIFT",
    "PERTURBATION_VEH_DYN_UNDERSTEER",
    "STRATEGY_CONTROLLED_RESIDUAL",
    "STRATEGY_NAIVE_NO_REPLAY",
    "TRACK_ID",
    "Track4SplitBundle",
    "Track4WaypointSlowLoopExecutor",
    "Track4WaypointVerifier",
    "WET_BRANCH_NAME",
    "WaypointSample",
    "WetDynamicsResidualBranch",
    "apply_geo_extrinsic_yaw_drift",
    "apply_geo_frd_flip",
    "apply_veh_dyn_understeer",
    "build_default_track4_recipes",
    "build_track4_fuzz_cases",
    "build_waypoint_schema_fixture",
    "compute_trajectory_metrics",
    "extract_bev_features",
    "integrate_controls_to_trajectory",
    "load_fixture_waypoint_bundle",
    "load_nuscenes_waypoint_dataset",
    "preprocess_observation",
    "preprocess_observation_baseline",
    "preprocess_observation_exoskeleton",
]
