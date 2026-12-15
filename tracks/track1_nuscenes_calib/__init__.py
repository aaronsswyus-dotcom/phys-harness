# Copyright 2026 phys-harness contributors
# Licensed under the Apache License, Version 2.0.
"""Track 1: nuScenes-mini multi-sensor calibration benchmark and robust verifier."""

from tracks.track1_nuscenes_calib.data_loader import (
    NUSCENES_CAMERAS,
    NuScenesRigRecord,
    build_schema_fixture,
    compute_lidar_to_cam,
    invert_se3,
    load_nuscenes_mini,
    pose_to_matrix,
    quat_wxyz_to_rotation_matrix,
    rotation_matrix_to_quat_wxyz,
)
from tracks.track1_nuscenes_calib.dataset import (
    FRD_TO_FLU_ROT,
    CalibTask,
    Track1Benchmark,
    build_track1_benchmark,
)
from tracks.track1_nuscenes_calib.verifier import (
    REQUIRED_OUTPUT_KEYS,
    NuScenesCalibVerifier,
    geodesic_rotation_error_deg,
)

__all__ = [
    "CalibTask",
    "FRD_TO_FLU_ROT",
    "NUSCENES_CAMERAS",
    "NuScenesCalibVerifier",
    "NuScenesRigRecord",
    "REQUIRED_OUTPUT_KEYS",
    "Track1Benchmark",
    "build_schema_fixture",
    "build_track1_benchmark",
    "compute_lidar_to_cam",
    "geodesic_rotation_error_deg",
    "invert_se3",
    "load_nuscenes_mini",
    "pose_to_matrix",
    "quat_wxyz_to_rotation_matrix",
    "rotation_matrix_to_quat_wxyz",
]
